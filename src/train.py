"""
Training and validation pipeline for the MNIST digit classifier.

Loads data, builds and compiles the model, trains with ModelCheckpoint /
EarlyStopping / TensorBoard callbacks, and prints final metrics.

Minimal usage example:
    import yaml
    from src.train import train

    with open("config.yaml") as f:
        config = yaml.safe_load(f)

    history = train(config)
    print(history.history["val_accuracy"])
"""

import argparse
import json
import os

import tensorflow as tf
import yaml

from src.data_loader import load_data
from src.model import build_model


_OPTIMIZERS = {
    "adam": tf.keras.optimizers.Adam,
    "sgd": tf.keras.optimizers.SGD,
    "rmsprop": tf.keras.optimizers.RMSprop,
}


class BatchLossLogger(tf.keras.callbacks.Callback):
    """Prints training loss to stdout after every 100 batches."""

    def on_train_batch_end(self, batch, logs=None):
        if (batch + 1) % 100 == 0:
            loss = (logs or {}).get("loss", 0.0)
            print(f"  Batch {batch + 1}: loss = {loss:.4f}")


def train(config: dict) -> tf.keras.callbacks.History:
    """Run the full training and validation pipeline.

    Loads MNIST data, builds and compiles the model from config, trains with
    callbacks, and prints final train/val metrics.

    Args:
        config: parsed config.yaml dict.

    Returns:
        Keras History object containing per-epoch metrics.
    """
    training_cfg = config["training"]

    (x_train, y_train), (x_val, y_val), _ = load_data(config)

    model = build_model(config)

    optimizer_cls = _OPTIMIZERS[training_cfg["optimizer"]]
    model.compile(
        optimizer=optimizer_cls(learning_rate=training_cfg["learning_rate"]),
        loss=training_cfg["loss"],
        metrics=["accuracy"],
    )

    os.makedirs(training_cfg["checkpoint_dir"], exist_ok=True)
    os.makedirs(training_cfg["log_dir"], exist_ok=True)

    checkpoint_path = os.path.join(training_cfg["checkpoint_dir"], "best_model.keras")

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_path,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=training_cfg["early_stopping_patience"],
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.TensorBoard(log_dir=training_cfg["log_dir"]),
        BatchLossLogger(),
    ]

    history = model.fit(
        x_train,
        y_train,
        epochs=training_cfg["epochs"],
        batch_size=training_cfg["batch_size"],
        validation_data=(x_val, y_val),
        callbacks=callbacks,
    )

    final = len(history.history["accuracy"]) - 1
    print(
        f"\nTraining complete."
        f"\n  Train — accuracy: {history.history['accuracy'][final]:.4f}"
        f"  loss: {history.history['loss'][final]:.4f}"
        f"\n  Val   — accuracy: {history.history['val_accuracy'][final]:.4f}"
        f"  loss: {history.history['val_loss'][final]:.4f}"
    )

    history_path = os.path.join(training_cfg["checkpoint_dir"], "history.json")
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump({k: [float(v) for v in vals] for k, vals in history.history.items()}, f, indent=2)
    print(f"  History saved to {history_path}")

    return history


def main(config: dict) -> None:
    train(config)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train MNIST classifier")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    main(cfg)
