"""Export a fine-tuned Transformer news classifier to ONNX and validate inference."""

import logging
import os
from pathlib import Path
from typing import Tuple
import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "bert_news_ft"
FALLBACK_HF_MODEL = os.getenv("HF_MODEL_NAME", "bert-base-uncased")
OUTPUT_ONNX_PATH = PROJECT_ROOT / "models" / "bert_news.onnx"
MAX_SEQ_LENGTH = 128
NUM_LABELS = int(os.getenv("NUM_LABELS", "4"))


class SequenceClassifierWrapper(nn.Module):
    """Wrap a Hugging Face sequence classifier so forward() returns a logits tensor."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        return outputs.logits


def load_model_and_tokenizer(
    model_dir: Path = DEFAULT_MODEL_DIR,
    fallback_model_name: str = FALLBACK_HF_MODEL,
    num_labels: int = NUM_LABELS,
) -> Tuple[nn.Module, AutoTokenizer, str]:
    """Load the fine-tuned local model/tokenizer, or fall back to a pretrained HF checkpoint."""
    if model_dir.exists() and model_dir.is_dir():
        source = str(model_dir)
        logger.info("Loading fine-tuned model and tokenizer from local path: %s", source)
        tokenizer = AutoTokenizer.from_pretrained(source)
        model = AutoModelForSequenceClassification.from_pretrained(source)
    else:
        source = fallback_model_name
        logger.warning(
            "Local fine-tuned directory '%s' not found; falling back to '%s' (%d labels).",
            model_dir,
            source,
            num_labels,
        )
        tokenizer = AutoTokenizer.from_pretrained(source)
        model = AutoModelForSequenceClassification.from_pretrained(
            source,
            num_labels=num_labels,
        )

    model.to("cpu")
    model.eval()
    return model, tokenizer, source


def create_dummy_inputs(
    tokenizer: AutoTokenizer,
    sample_text: str,
    max_length: int = MAX_SEQ_LENGTH,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Tokenize sample text into fixed-length dummy input tensors for ONNX tracing."""
    if max_length <= 0:
        raise ValueError(f"max_length must be positive, got {max_length}.")
    if not sample_text or not sample_text.strip():
        raise ValueError("sample_text must be a non-empty string.")

    encoded = tokenizer(
        sample_text,
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    if "input_ids" not in encoded or "attention_mask" not in encoded:
        raise KeyError("Tokenizer output must contain 'input_ids' and 'attention_mask'.")

    input_ids = encoded["input_ids"].to(device="cpu", dtype=torch.long)
    attention_mask = encoded["attention_mask"].to(device="cpu", dtype=torch.long)
    return input_ids, attention_mask


def export_to_onnx(
    model: nn.Module,
    dummy_inputs: Tuple[torch.Tensor, torch.Tensor],
    output_path: Path = OUTPUT_ONNX_PATH,
    opset_version: int = 14,
) -> Path:
    """Export the PyTorch model to ONNX format using torch.onnx.export."""
    if output_path.suffix.lower() != ".onnx":
        raise ValueError(f"Output path must end with .onnx, got: {output_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    wrapped_model = SequenceClassifierWrapper(model)
    wrapped_model.eval()

    with torch.no_grad():
        torch.onnx.export(
            wrapped_model,
            dummy_inputs,
            str(output_path),
            export_params=True,
            opset_version=opset_version,
            do_constant_folding=True,
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch_size", 1: "sequence_length"},
                "attention_mask": {0: "batch_size", 1: "sequence_length"},
                "logits": {0: "batch_size"},
            },
        )

    logger.info("Exported ONNX model to: %s", output_path)
    return output_path


def validate_onnx_model(
    onnx_path: Path,
    pytorch_model: nn.Module,
    dummy_inputs: Tuple[torch.Tensor, torch.Tensor],
    atol: float = 1e-3,
    rtol: float = 1e-3,
) -> dict:
    """Verify ONNX graph integrity and run a CPU inference pass against PyTorch."""
    if not onnx_path.exists():
        raise FileNotFoundError(f"ONNX file not found: {onnx_path}")

    # Structural check on the saved ONNX graph
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    input_ids, attention_mask = dummy_inputs

    # Reference PyTorch forward pass
    with torch.no_grad():
        pt_logits = (
            pytorch_model(input_ids=input_ids, attention_mask=attention_mask)
            .logits.cpu()
            .numpy()
            .astype(np.float32)
        )

    # ONNX Runtime inference pass
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_inputs = {
        "input_ids": input_ids.cpu().numpy().astype(np.int64),
        "attention_mask": attention_mask.cpu().numpy().astype(np.int64),
    }
    ort_logits = np.asarray(session.run(["logits"], ort_inputs)[0], dtype=np.float32)

    max_abs_diff = float(np.max(np.abs(pt_logits - ort_logits)))
    outputs_match = bool(np.allclose(pt_logits, ort_logits, rtol=rtol, atol=atol))

    # Convert logits to probabilities for inspection
    shifted = ort_logits[0] - float(np.max(ort_logits[0]))
    exp_vals = np.exp(shifted)
    probs = exp_vals / float(np.sum(exp_vals))
    predicted_class = int(np.argmax(probs))

    if not outputs_match:
        logger.warning(
            "ONNX outputs differ slightly from PyTorch (max_abs_diff=%.6f > tol).",
            max_abs_diff,
        )
    else:
        logger.info("ONNX inference validation passed (max_abs_diff=%.6f).", max_abs_diff)

    return {
        "onnx_path": str(onnx_path),
        "output_shape": list(ort_logits.shape),
        "predicted_class": predicted_class,
        "confidence": round(float(probs[predicted_class]), 4),
        "max_abs_diff": round(max_abs_diff, 6),
        "outputs_match": outputs_match,
    }


def run_export_pipeline() -> dict:
    """Load model/tokenizer, export to models/bert_news.onnx, and validate inference."""
    try:
        model_dir = Path(os.getenv("BERT_MODEL_DIR", str(DEFAULT_MODEL_DIR)))
        sample_text = os.getenv(
            "SAMPLE_TEXT",
            "Global technology stocks rallied today after strong quarterly earnings reports.",
        )

        # Step 1: Load the fine-tuned model and tokenizer
        model, tokenizer, source = load_model_and_tokenizer(model_dir=model_dir)

        # Step 2: Create dummy inputs and export with torch.onnx.export
        dummy_inputs = create_dummy_inputs(tokenizer, sample_text, max_length=MAX_SEQ_LENGTH)
        onnx_path = export_to_onnx(model, dummy_inputs, output_path=OUTPUT_ONNX_PATH)

        # Step 3 & 4: Validate the saved models/bert_news.onnx file via inference pass
        report = validate_onnx_model(onnx_path, model, dummy_inputs)
        report["source_model"] = source
    except Exception as exc:
        raise RuntimeError(f"ONNX export pipeline failed: {exc}") from exc

    logger.info("Validation summary: %s", report)
    return report


if __name__ == "__main__":
    run_export_pipeline()
