"""Load a TensorFlow Lite (.tflite) model and run top-3 image classification inference."""

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from PIL import Image

try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    try:
        from tflite_runtime.interpreter import Interpreter
    except ImportError:
        import tensorflow as tf

        Interpreter = tf.lite.Interpreter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "model.tflite"
DEFAULT_IMAGE_PATH = PROJECT_ROOT / "data" / "sample_image.jpg"

DEFAULT_CLASS_NAMES: List[str] = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]


def load_class_names(labels_path: Optional[Path] = None) -> List[str]:
    """Load class labels from a newline-delimited file, or return defaults."""
    if labels_path is None:
        return list(DEFAULT_CLASS_NAMES)
    if not labels_path.exists():
        raise FileNotFoundError(f"Labels file not found: {labels_path}")

    lines = labels_path.read_text(encoding="utf-8").splitlines()
    labels = [line.strip() for line in lines if line.strip()]
    if not labels:
        raise ValueError(f"Labels file is empty: {labels_path}")
    return labels


def preprocess_image(image_path: Path, input_detail: Dict) -> np.ndarray:
    """Read, resize, normalize (or quantize), and batch an RGB image for TFLite input."""
    if not image_path.exists():
        raise FileNotFoundError(f"Sample image not found: {image_path}")

    input_shape = input_detail["shape"]
    if len(input_shape) != 4 or int(input_shape[3]) != 3:
        raise ValueError(f"Expected 4D NHWC RGB input shape, got {input_shape}.")

    height, width = int(input_shape[1]), int(input_shape[2])
    input_dtype = np.dtype(input_detail["dtype"])

    with Image.open(image_path) as img:
        rgb_image = img.convert("RGB").resize((width, height))
        image_array = np.asarray(rgb_image, dtype=np.float32)

    if input_dtype == np.float32:
        tensor = image_array / 255.0
    elif np.issubdtype(input_dtype, np.integer):
        quant = input_detail.get("quantization", (0.0, 0))
        scale, zero_point = float(quant[0]), int(quant[1])
        info = np.iinfo(input_dtype)
        if scale > 0.0:
            normalized = image_array / 255.0
            tensor = np.round(normalized / scale + zero_point)
        elif input_dtype == np.uint8:
            tensor = image_array
        else:
            tensor = image_array - 128.0
        tensor = np.clip(tensor, info.min, info.max).astype(input_dtype)
    else:
        raise TypeError(f"Unsupported TFLite input dtype: {input_dtype}")

    batched = np.expand_dims(tensor, axis=0)
    return np.ascontiguousarray(batched, dtype=input_dtype)


def extract_probabilities(raw_output: np.ndarray, output_detail: Dict) -> np.ndarray:
    """Dequantize output tensor if needed and convert raw logits to probabilities."""
    output_dtype = np.dtype(output_detail["dtype"])
    quant = output_detail.get("quantization", (0.0, 0))
    scale, zero_point = float(quant[0]), int(quant[1])

    if np.issubdtype(output_dtype, np.integer) and scale > 0.0:
        scores = (raw_output.astype(np.float32) - zero_point) * scale
    else:
        scores = raw_output.astype(np.float32)

    if scores.ndim == 2:
        scores = scores[0]
    scores = scores.reshape(-1)

    if scores.size == 0:
        raise ValueError("TFLite model returned an empty output tensor.")

    total = float(np.sum(scores))
    if np.any(scores < 0.0) or not (0.98 <= total <= 1.02):
        shifted = scores - float(np.max(scores))
        exp_vals = np.exp(shifted)
        scores = exp_vals / float(np.sum(exp_vals))

    return scores


def get_top_k_predictions(
    probabilities: np.ndarray,
    class_names: Sequence[str],
    top_k: int = 3,
) -> List[Tuple[int, str, float]]:
    """Return the top-k (class_index, label, probability) predictions sorted descending."""
    if top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    limit = min(top_k, int(probabilities.size))
    top_indices = np.argsort(probabilities)[::-1][:limit]

    predictions: List[Tuple[int, str, float]] = []
    idx = 0
    while idx < len(top_indices):
        class_idx = int(top_indices[idx])
        label = class_names[class_idx] if class_idx < len(class_names) else f"class_{class_idx}"
        predictions.append((class_idx, label, float(probabilities[class_idx])))
        idx += 1

    return predictions


def run_tflite_inference(
    model_path: Path = DEFAULT_MODEL_PATH,
    image_path: Path = DEFAULT_IMAGE_PATH,
    labels_path: Optional[Path] = None,
    top_k: int = 3,
) -> List[Tuple[int, str, float]]:
    """Instantiate TFLite interpreter, run inference on an image, and print top-3 classes."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"TFLite model not found: {model_path}. Run src/convert_to_tflite.py first."
        )
    if model_path.suffix.lower() != ".tflite":
        raise ValueError(f"Expected a .tflite model file, got: {model_path}")

    class_names = load_class_names(labels_path)

    # Step 1: Instantiate the TFLite Interpreter with the .tflite file
    interpreter = Interpreter(model_path=str(model_path))

    # Step 2: Allocate tensors and set the input image data
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    input_data = preprocess_image(image_path, input_details[0])
    interpreter.set_tensor(input_details[0]["index"], input_data)

    # Step 3: Invoke the interpreter and retrieve output probabilities
    interpreter.invoke()
    raw_output = interpreter.get_tensor(output_details[0]["index"])
    probabilities = extract_probabilities(raw_output, output_details[0])

    # Step 4: Print the top-3 predicted classes
    top_predictions = get_top_k_predictions(probabilities, class_names, top_k=top_k)
    print(f"\nModel: {model_path}")
    print(f"Image: {image_path}")
    print(f"Top-{len(top_predictions)} Predicted Classes:")
    rank = 0
    while rank < len(top_predictions):
        class_idx, label, prob = top_predictions[rank]
        print(f"  {rank + 1}. {label} (class {class_idx}): {prob * 100:.2f}% ({prob:.4f})")
        rank += 1

    return top_predictions


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for custom model, image, labels, and top-k values."""
    parser = argparse.ArgumentParser(description="Run image inference with a TFLite model.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="Path to .tflite file.")
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE_PATH, help="Path to sample image.")
    parser.add_argument("--labels", type=Path, default=None, help="Optional labels text file.")
    parser.add_argument("--top-k", type=int, default=3, help="Number of top classes to display.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_tflite_inference(
        model_path=args.model,
        image_path=args.image,
        labels_path=args.labels,
        top_k=args.top_k,
    )
