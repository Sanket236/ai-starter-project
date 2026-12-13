"""Train a three-layer CNN on CIFAR-10 with TensorBoard epoch logging."""

from datetime import datetime
from pathlib import Path
from tensorflow import keras
from tensorflow.keras import layers

MODEL_OUTPUT_PATH = Path("models/cnn_cifar10.h5")
BASE_LOG_DIR = Path("logs/fit")


def build_cnn_model(input_shape=(32, 32, 3), num_classes: int = 10) -> keras.Model:
    """Build and compile a three-layer CNN for CIFAR-10 classification."""
    model = keras.Sequential(
        [
            keras.Input(shape=input_shape),
            layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def create_tensorboard_callback(base_dir: Path = BASE_LOG_DIR) -> tuple:
    """Configure a Keras TensorBoard callback with a timestamped log_dir."""
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    log_dir = base_dir / run_id
    log_dir.mkdir(parents=True, exist_ok=True)
    callback = keras.callbacks.TensorBoard(
        log_dir=str(log_dir),
        histogram_freq=1,
        update_freq="epoch",
    )
    return callback, log_dir


def train_and_save(epochs: int = 5, batch_size: int = 64) -> None:
    """Load CIFAR-10, train the CNN with TensorBoard logging, and save the .h5 model."""
    (x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    model = build_cnn_model(input_shape=(32, 32, 3), num_classes=10)
    tensorboard_callback, log_dir = create_tensorboard_callback(BASE_LOG_DIR)

    # Fit the CNN model with TensorBoard callback enabled to log accuracy per epoch
    model.fit(
        x_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(x_test, y_test),
        callbacks=[tensorboard_callback],
    )

    # Save the final trained model in models/cnn_cifar10.h5
    MODEL_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(MODEL_OUTPUT_PATH))

    print(f"Saved model to: {MODEL_OUTPUT_PATH}")
    print(f"Launch TensorBoard with: tensorboard --logdir {log_dir.parent}")


if __name__ == "__main__":
    train_and_save()
