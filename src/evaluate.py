"""
Evaluation pipeline for the MNIST digit classifier.

Loads the saved model, runs inference on the full held-out test set (10,000
samples), reports test accuracy and loss, prints a confusion matrix to stdout,
and saves a confusion matrix heatmap PNG to experiment_logs/.

Minimal usage example:
    import yaml
    from src.evaluate import evaluate

    with open("config.yaml") as f:
        config = yaml.safe_load(f)

    results = evaluate(config)
    print(f"Test accuracy: {results['test_accuracy']:.4f}")
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")  # non-interactive backend; avoids Tk dependency in headless environments
import matplotlib.pyplot as plt
import numpy as np
import yaml
from sklearn.metrics import confusion_matrix
import tensorflow as tf

from src.data_loader import load_data


def evaluate(config: dict) -> dict:
    """Evaluate the saved model on the held-out MNIST test set.

    Loads the trained model from inference.model_path, computes test accuracy
    and loss, prints a formatted confusion matrix, and saves a heatmap PNG.

    Args:
        config: parsed config.yaml dict.

    Returns:
        dict with keys 'test_loss' (float), 'test_accuracy' (float), and
        'confusion_matrix' (np.ndarray of shape (10, 10)).
    """
    inference_cfg = config["inference"]

    _, _, (x_test, y_test) = load_data(config)

    model = tf.keras.models.load_model(inference_cfg["model_path"])

    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"\nTest accuracy: {test_acc * 100:.2f}%   Test loss: {test_loss:.4f}")

    y_pred = np.argmax(model.predict(x_test, verbose=0), axis=1)
    cm = confusion_matrix(y_test, y_pred)

    _print_confusion_matrix(cm)
    _save_confusion_matrix(cm, inference_cfg.get("output_dir", "experiment_logs/"))

    return {"test_loss": test_loss, "test_accuracy": test_acc, "confusion_matrix": cm}


def _print_confusion_matrix(cm: np.ndarray) -> None:
    """Print a formatted 10×10 confusion matrix to stdout."""
    header = "        " + "  ".join(f"{i:3d}" for i in range(10))
    print(f"\nConfusion matrix:\n{header}")
    for i, row in enumerate(cm):
        row_str = "  ".join(f"{v:3d}" for v in row)
        print(f"  {i:3d}  [ {row_str} ]")


def _save_confusion_matrix(cm: np.ndarray, output_dir: str) -> None:
    """Save confusion matrix as an annotated heatmap PNG."""
    os.makedirs(output_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.colorbar(im, ax=ax)
    ax.set(
        xticks=range(10),
        yticks=range(10),
        xlabel="Predicted label",
        ylabel="True label",
        title="Confusion Matrix — MNIST Test Set",
    )
    thresh = cm.max() / 2
    for i in range(10):
        for j in range(10):
            ax.text(
                j, i, str(cm[i, j]),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=8,
            )
    plt.tight_layout()
    out_path = os.path.join(output_dir, "confusion_matrix.png")
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"\nConfusion matrix saved to {out_path}")


def main(config: dict) -> None:
    evaluate(config)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate MNIST classifier on test set")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    main(cfg)
