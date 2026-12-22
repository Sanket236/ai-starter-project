"""Convert models/saved_model/ into a quantized TFLite model for edge deployment."""

from pathlib import Path
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAVED_MODEL_DIR = PROJECT_ROOT / "models" / "saved_model"
TFLITE_OUTPUT_PATH = PROJECT_ROOT / "models" / "model.tflite"


def convert_saved_model_to_tflite(
    saved_model_dir: Path = SAVED_MODEL_DIR,
    output_path: Path = TFLITE_OUTPUT_PATH,
    quantize: bool = True,
) -> Path:
    """Convert a TensorFlow SavedModel directory into a .tflite binary."""
    if not saved_model_dir.exists():
        raise FileNotFoundError(
            f"SavedModel directory not found: {saved_model_dir}. "
            "Run src/transfer_learning_export.py first."
        )

    converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model_dir))
    if quantize:
        converter.optimizations = [tf.lite.Optimize.DEFAULT]

    tflite_model = converter.convert()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(tflite_model)

    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"Saved TFLite model to: {output_path} ({size_mb:.2f} MB)")
    return output_path


if __name__ == "__main__":
    convert_saved_model_to_tflite()
