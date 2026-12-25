"""Distributed TensorFlow training with MirroredStrategy and per-replica TensorBoard logs."""

import argparse
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOG_ROOT = PROJECT_ROOT / "logs" / "distributed"


def create_strategy(devices: Optional[List[str]] = None) -> tf.distribute.MirroredStrategy:
    """Create a MirroredStrategy across specified devices or all visible GPUs."""
    gpus = tf.config.list_physical_devices("GPU")
    print(f"Visible GPU devices: {len(gpus)}")
    if devices:
        strategy = tf.distribute.MirroredStrategy(devices=devices)
    else:
        strategy = tf.distribute.MirroredStrategy()

    print(f"Replicas in sync: {strategy.num_replicas_in_sync}")
    return strategy


def build_compiled_model(
    strategy: tf.distribute.MirroredStrategy,
    input_shape: Tuple[int, ...] = (28, 28, 1),
    num_classes: int = 10,
    learning_rate: float = 1e-3,
) -> keras.Model:
    """Wrap model creation and compilation inside strategy.scope()."""
    # Step 1: Create a strategy.scope() block wrapping model creation
    with strategy.scope():
        model = keras.Sequential(
            [
                layers.Input(shape=input_shape),
                layers.Conv2D(16, kernel_size=3, activation="relu"),
                layers.MaxPooling2D(pool_size=2),
                layers.Flatten(),
                layers.Dense(64, activation="relu"),
                layers.Dense(num_classes, activation="softmax"),
            ]
        )
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
    return model


def create_datasets(
    num_replicas: int,
    batch_size_per_replica: int = 32,
    train_batches_per_replica: int = 8,
    val_batches_per_replica: int = 2,
    input_shape: Tuple[int, ...] = (28, 28, 1),
    num_classes: int = 10,
    seed: int = 42,
) -> Tuple[tf.data.Dataset, tf.data.Dataset, int]:
    """Generate synthetic sharded training and validation datasets."""
    rng = np.random.default_rng(seed=seed)
    global_batch_size = batch_size_per_replica * num_replicas
    num_train = global_batch_size * train_batches_per_replica
    num_val = global_batch_size * val_batches_per_replica

    x_train = rng.uniform(0.0, 1.0, size=(num_train, *input_shape)).astype("float32")
    y_train = rng.integers(0, num_classes, size=(num_train,), dtype="int32")
    x_val = rng.uniform(0.0, 1.0, size=(num_val, *input_shape)).astype("float32")
    y_val = rng.integers(0, num_classes, size=(num_val,), dtype="int32")

    options = tf.data.Options()
    options.experimental_distribute.auto_shard_policy = (
        tf.data.experimental.AutoShardPolicy.DATA
    )

    train_ds = (
        tf.data.Dataset.from_tensor_slices((x_train, y_train))
        .shuffle(buffer_size=num_train, seed=seed)
        .batch(global_batch_size, drop_remainder=True)
        .with_options(options)
        .prefetch(tf.data.AUTOTUNE)
    )
    val_ds = (
        tf.data.Dataset.from_tensor_slices((x_val, y_val))
        .batch(global_batch_size, drop_remainder=True)
        .with_options(options)
        .prefetch(tf.data.AUTOTUNE)
    )
    return train_ds, val_ds, global_batch_size


def build_replica_callbacks(
    run_dir: Path,
    num_replicas: int,
) -> Tuple[List[keras.callbacks.TensorBoard], List[Path]]:
    """Configure a separate TensorBoard callback with a unique log_dir per replica."""
    # Step 2: Configure a TensorBoard callback with a unique log_dir per replica
    callbacks: List[keras.callbacks.TensorBoard] = []
    replica_dirs: List[Path] = []

    idx = 0
    while idx < num_replicas:
        replica_dir = run_dir / f"replica_{idx}"
        replica_dir.mkdir(parents=True, exist_ok=True)
        tb_callback = keras.callbacks.TensorBoard(
            log_dir=str(replica_dir),
            histogram_freq=0,
            write_graph=(idx == 0),
            update_freq="epoch",
        )
        callbacks.append(tb_callback)
        replica_dirs.append(replica_dir)
        idx += 1

    return callbacks, replica_dirs


def verify_replica_logs(replica_dirs: List[Path]) -> Dict[str, List[str]]:
    """Verify each replica directory contains non-empty TensorBoard event files."""
    # Step 3: Verify logs exist for each GPU / replica
    results: Dict[str, List[str]] = {}
    missing_dirs: List[str] = []

    idx = 0
    while idx < len(replica_dirs):
        log_dir = replica_dirs[idx]
        event_files = [
            str(path)
            for path in log_dir.rglob("*tfevents*")
            if path.is_file() and path.stat().st_size > 0
        ]
        results[str(log_dir)] = event_files
        status = "OK" if event_files else "MISSING"
        print(f"[{status}] replica_{idx} ({log_dir}): {len(event_files)} event file(s)")
        if not event_files:
            missing_dirs.append(str(log_dir))
        idx += 1

    if missing_dirs:
        raise RuntimeError(f"Missing TensorBoard event files in: {missing_dirs}")

    return results


def run_distributed_training(
    epochs: int = 3,
    batch_size_per_replica: int = 32,
    devices: Optional[List[str]] = None,
    log_root: Path = LOG_ROOT,
) -> Path:
    """Train with MirroredStrategy, log per replica, verify outputs, and print merge command."""
    if epochs <= 0 or batch_size_per_replica <= 0:
        raise ValueError("epochs and batch_size_per_replica must be positive integers.")

    run_id = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    run_dir = log_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    strategy = create_strategy(devices=devices)
    num_replicas = strategy.num_replicas_in_sync

    model = build_compiled_model(strategy)
    train_ds, val_ds, global_batch_size = create_datasets(
        num_replicas=num_replicas,
        batch_size_per_replica=batch_size_per_replica,
    )
    print(f"Global batch size: {global_batch_size}")

    callbacks, replica_dirs = build_replica_callbacks(run_dir, num_replicas)
    model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks, verbose=1)

    verify_replica_logs(replica_dirs)

    # Step 4: Print commands to merge logs in TensorBoard for a consolidated view
    spec_parts = [f"replica_{i}:{path}" for i, path in enumerate(replica_dirs)]
    spec_arg = ",".join(spec_parts)
    print("\nLaunch consolidated TensorBoard view (recommended recursive --logdir):")
    print(f"  tensorboard --logdir {run_dir}")
    print("\nAlternative explicit labeled overlay (--logdir_spec):")
    print(f"  tensorboard --logdir_spec {spec_arg}")
    return run_dir


def parse_args() -> argparse.Namespace:
    """Parse optional CLI flags for epochs, batch size, devices, and log path."""
    parser = argparse.ArgumentParser(
        description="Distributed TensorFlow training with per-replica TensorBoard logs."
    )
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs.")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Per-replica batch size.",
    )
    parser.add_argument(
        "--devices",
        nargs="+",
        default=None,
        help="Optional explicit device list, e.g. GPU:0 GPU:1.",
    )
    parser.add_argument(
        "--log-root",
        type=Path,
        default=LOG_ROOT,
        help="Base directory for distributed TensorBoard logs.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_distributed_training(
        epochs=args.epochs,
        batch_size_per_replica=args.batch_size,
        devices=args.devices,
        log_root=args.log_root,
    )
