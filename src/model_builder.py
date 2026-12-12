"""Reusable Keras model builder for configurable dense neural networks."""

from typing import Optional, Sequence, Tuple
from tensorflow import keras
from tensorflow.keras import layers


def build_dense_model(
    layer_sizes: Sequence[int],
    activation: str = "relu",
    optimizer: str = "adam",
    loss: str = "sparse_categorical_crossentropy",
    input_shape: Optional[Tuple[int, ...]] = None,
    output_units: Optional[int] = None,
    output_activation: Optional[str] = None,
    metrics: Sequence[str] = ("accuracy",),
) -> keras.Model:
    """Build, compile, and return a Sequential dense neural network.

    Args:
        layer_sizes: Sequence of positive neuron counts for hidden Dense layers.
        activation: Activation function applied to each hidden Dense layer.
        optimizer: Optimizer name or Keras optimizer instance for compilation.
        loss: Loss function name or Keras loss instance for compilation.
        input_shape: Optional feature shape tuple for an explicit Input layer.
        output_units: Optional neuron count for a final output Dense layer.
        output_activation: Optional activation function for the output layer.
        metrics: Evaluation metrics passed to model.compile().

    Returns:
        A compiled keras.Model instance.
    """
    if not layer_sizes:
        raise ValueError("layer_sizes must contain at least one layer size.")

    # Instantiate the Sequential model
    model = keras.Sequential()

    # Attach an explicit Input layer when input_shape is provided
    if input_shape is not None:
        model.add(keras.Input(shape=input_shape))

    # Add hidden Dense layers in a loop using the requested activation
    index = 0
    while index < len(layer_sizes):
        units = layer_sizes[index]
        if units <= 0:
            raise ValueError(f"Layer size must be positive, got {units}.")
        model.add(layers.Dense(units=units, activation=activation))
        index += 1

    # Optionally append a task-specific output layer
    if output_units is not None:
        if output_units <= 0:
            raise ValueError(f"output_units must be positive, got {output_units}.")
        model.add(layers.Dense(units=output_units, activation=output_activation))

    # Compile with the configurable optimizer and loss
    model.compile(
        optimizer=optimizer,
        loss=loss,
        metrics=list(metrics),
    )

    return model


def main() -> None:
    """Build a sample dense network and display its layer summary."""
    sample_model = build_dense_model(
        layer_sizes=[64, 32],
        activation="relu",
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        input_shape=(13,),
        output_units=3,
        output_activation="softmax",
    )
    sample_model.summary()


if __name__ == "__main__":
    main()
