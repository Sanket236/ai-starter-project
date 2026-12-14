"""LSTM time-series forecasting pipeline with CSV export and PNG plotting."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tensorflow import keras
from tensorflow.keras import layers

MODEL_PATH = Path("models/lstm_model.h5")
FORECAST_CSV_PATH = Path("forecasts.csv")
PLOT_PNG_PATH = Path("results/forecast_plot.png")


def generate_series_data(num_points: int = 180) -> pd.DataFrame:
    """Create a reproducible daily time-series DataFrame for forecasting."""
    if num_points <= 30:
        raise ValueError("num_points must be greater than 30.")

    dates = pd.date_range(start="2026-01-01", periods=num_points, freq="D")
    steps = np.arange(num_points, dtype="float32")
    values = 50.0 + 0.15 * steps + 10.0 * np.sin(2.0 * np.pi * steps / 30.0)
    return pd.DataFrame({"date": dates, "value": values})


def build_sequences(
    scaled_values: np.ndarray,
    start_idx: int,
    end_idx: int,
    lookback: int,
) -> tuple:
    """Build sliding input windows and target values across [start_idx, end_idx)."""
    X_list = []
    y_list = []
    idx = start_idx
    while idx < end_idx:
        X_list.append(scaled_values[idx - lookback : idx])
        y_list.append(scaled_values[idx])
        idx += 1

    X_arr = np.array(X_list, dtype="float32").reshape(-1, lookback, 1)
    y_arr = np.array(y_list, dtype="float32")
    return X_arr, y_arr


def ensure_trained_lstm(
    model_path: Path,
    X_train: np.ndarray,
    y_train: np.ndarray,
    lookback: int,
) -> keras.Model:
    """Train and save a baseline LSTM model if missing, then load it from disk."""
    if not model_path.exists():
        model_path.parent.mkdir(parents=True, exist_ok=True)
        model = keras.Sequential(
            [
                keras.Input(shape=(lookback, 1)),
                layers.LSTM(32, activation="tanh"),
                layers.Dense(1),
            ]
        )
        model.compile(optimizer="adam", loss="mse")
        model.fit(X_train, y_train, epochs=10, batch_size=16, verbose=0)
        model.save(str(model_path))

    # Load the trained LSTM model
    return keras.models.load_model(str(model_path), compile=False)


def run_forecast_pipeline(
    lookback: int = 14,
    test_horizon: int = 30,
) -> pd.DataFrame:
    """Load the LSTM model, forecast the test horizon, write CSV, and save PNG plot."""
    if lookback <= 0 or test_horizon <= 0:
        raise ValueError("lookback and test_horizon must be positive integers.")

    try:
        df = generate_series_data(num_points=180)
        values = df["value"].to_numpy(dtype="float32")
        train_size = len(values) - test_horizon

        # Scale using training split bounds only to prevent data leakage
        min_val = float(values[:train_size].min())
        max_val = float(values[:train_size].max())
        denom = max_val - min_val if max_val != min_val else 1.0
        scaled = (values - min_val) / denom

        X_train, y_train = build_sequences(scaled, lookback, train_size, lookback)
        X_test, _ = build_sequences(scaled, train_size, len(values), lookback)

        model = ensure_trained_lstm(MODEL_PATH, X_train, y_train, lookback)

        # Generate predictions for the test horizon
        scaled_preds = model.predict(X_test, verbose=0).reshape(-1)
        predicted_values = scaled_preds * denom + min_val
        actual_values = values[train_size:]
        test_dates = df["date"].iloc[train_size:].dt.strftime("%Y-%m-%d")

        # Write dates and predicted values to forecasts.csv
        forecast_df = pd.DataFrame(
            {
                "date": test_dates.values,
                "predicted": np.round(predicted_values, 4),
            }
        )
        forecast_df.to_csv(FORECAST_CSV_PATH, index=False)

        # Plot actual vs predicted using matplotlib and save as PNG
        PLOT_PNG_PATH.parent.mkdir(parents=True, exist_ok=True)
        plt.figure(figsize=(10, 5))
        plt.plot(df["date"].iloc[train_size:], actual_values, label="Actual", linewidth=2)
        plt.plot(
            df["date"].iloc[train_size:],
            predicted_values,
            label="Predicted",
            linestyle="--",
            linewidth=2,
        )
        plt.title("LSTM Forecast: Actual vs Predicted")
        plt.xlabel("Date")
        plt.ylabel("Value")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(PLOT_PNG_PATH, dpi=150)
        plt.close()
    except Exception as exc:
        raise RuntimeError(f"Forecasting pipeline failed: {exc}") from exc

    print(f"Saved forecast CSV to: {FORECAST_CSV_PATH}")
    print(f"Saved comparison plot to: {PLOT_PNG_PATH}")
    return forecast_df


if __name__ == "__main__":
    run_forecast_pipeline()
