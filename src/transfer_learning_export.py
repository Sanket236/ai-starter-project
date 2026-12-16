"""Fine-tune a pretrained CNN and export it as a TensorFlow SavedModel for serving."""

from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

SAVED_MODEL_DIR = Path("models/saved_model")
IMAGE_SIZE = (96, 96)
NUM_CLASSES = 10


def build_fine_tuned_model(
    input_shape=(96, 96, 3),
    num_classes: int = NUM_CLASSES,
    unfreeze_from: int = -20,
    learning_rate: float = 1e-5,
) -> keras.Model:
    """Load a pretrained MobileNetV2 backbone, unfreeze top layers, and compile."""
    try:
        base_model = keras.applications.MobileNetV2(
            input_shape=input_shape,
            include_top=False,
            weights="imagenet",
        )
    except Exception:
        base_model = keras.applications.MobileNetV2(
            input_shape=input_shape,
            include_top=False,
            weights=None,
        )

    # Freeze earlier layers first, then set unfrozen top layers to trainable
    base_model.trainable = True
    total_layers = len(base_model.layers)
    cutoff = max(0, total_layers + unfreeze_from)

    idx = 0
    while idx < total_layers:
        if idx < cutoff:
            base_model.layers[idx].trainable = False
        else:
            base_model.layers[idx].trainable = True
        idx += 1

    inputs = keras.Input(shape=input_shape)
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = keras.Model(inputs=inputs, outputs=outputs)

    # Compile with a low learning rate for fine-tuning
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def prepare_sample_images(num_samples: int = 32):
    """Create normalized RGB image tensors and labels for fine-tuning and testing."""
    rng = np.random.default_rng(seed=42)
    x_data = rng.uniform(0.0, 1.0, size=(num_samples, IMAGE_SIZE[0], IMAGE_SIZE[1], 3)).astype(
        "float32"
    )
    y_data = rng.integers(0, NUM_CLASSES, size=(num_samples,), dtype="int32")
    return x_data, y_data


def verify_saved_model(export_dir: Path, test_image: np.ndarray) -> np.ndarray:
    """Load the exported SavedModel and run inference on a single test image."""
    if not export_dir.exists():
        raise FileNotFoundError(f"SavedModel directory not found: {export_dir}")

    loaded_model = tf.saved_model.load(str(export_dir))
    infer_fn = loaded_model.signatures["serving_default"]

    input_keys = list(infer_fn.structured_input_signature[1].keys())
    if not input_keys:
        raise RuntimeError("No input tensor signature found in SavedModel.")

    input_tensor = tf.constant(test_image, dtype=tf.float32)
    outputs = infer_fn(**{input_keys[0]: input_tensor})
    first_output_key = next(iter(outputs))
    predictions = outputs[first_output_key].numpy()
    return predictions


def run_transfer_learning_pipeline(
    epochs: int = 2,
    batch_size: int = 8,
    learning_rate: float = 1e-5,
) -> Path:
    """Fine-tune the model, export with tf.saved_model.save(), and verify inference."""
    if epochs <= 0 or batch_size <= 0:
        raise ValueError("epochs and batch_size must be positive integers.")

    try:
        x_train, y_train = prepare_sample_images(num_samples=32)
        test_image = x_train[:1]

        model = build_fine_tuned_model(
            input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3),
            num_classes=NUM_CLASSES,
            unfreeze_from=-20,
            learning_rate=learning_rate,
        )

        # Train for a few epochs with a low learning rate
        model.fit(
            x_train,
            y_train,
            epochs=epochs,
            batch_size=batch_size,
            verbose=1,
        )

        # Save the fine-tuned model as a TensorFlow SavedModel
        SAVED_MODEL_DIR.mkdir(parents=True, exist_ok=True)
        tf.saved_model.save(model, str(SAVED_MODEL_DIR))

        # Verify the SavedModel by loading and running inference on a test image
        predictions = verify_saved_model(SAVED_MODEL_DIR, test_image)
        predicted_class = int(np.argmax(predictions, axis=-1)[0])
    except Exception as exc:
        raise RuntimeError(f"Transfer learning SavedModel pipeline failed: {exc}") from exc

    print(f"SavedModel exported to: {SAVED_MODEL_DIR}")
    print(f"Test inference output shape: {predictions.shape}")
    print(f"Predicted class for test image: {predicted_class}")
    return SAVED_MODEL_DIR


if __name__ == "__main__":
    run_transfer_learning_pipeline()
