"""
Visualization pipeline for MNIST training results.

Reads training history from models/checkpoints/history.json and loads the
saved model to compute per-class metrics on the test set. Saves three PNGs:

  1. experiment_logs/plots/training_curves.png
       Train/val accuracy and loss over epochs, best epoch marked.
  2. experiment_logs/plots/class_metrics.png
       Per-class precision, recall, and F1-score bar chart.
  3. experiment_logs/plots/confusion_matrix.png
       Annotated, row-normalised confusion matrix heatmap.

Minimal usage example:
    import yaml
    from src.visualize import visualize

    with open("config.yaml") as f:
        config = yaml.safe_load(f)

    visualize(config)
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import yaml
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
import tensorflow as tf

from src.data_loader import load_data


# ── palette ────────────────────────────────────────────────────────────────
_TRAIN_COLOR = "#2196F3"
_VAL_COLOR   = "#FF5722"
_BEST_COLOR  = "#4CAF50"
_DIGITS      = list(range(10))


# ── helpers ─────────────────────────────────────────────────────────────────

def _load_history(checkpoint_dir: str) -> dict:
    path = os.path.join(checkpoint_dir, "history.json")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"history.json not found at {path}. Run training first."
        )
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _best_epoch(history: dict) -> int:
    """Return 1-based index of the epoch with the highest val_accuracy."""
    return int(np.argmax(history["val_accuracy"])) + 1


# ── plot 1: training curves ─────────────────────────────────────────────────

def plot_training_curves(history: dict, out_path: str) -> None:
    """Save train/val accuracy and loss curves to out_path."""
    epochs = list(range(1, len(history["accuracy"]) + 1))
    best   = _best_epoch(history)

    fig, (ax_acc, ax_loss) = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Training & Validation Curves — MNIST Run 001", fontsize=14, fontweight="bold")

    # ── accuracy ──
    ax_acc.plot(epochs, [v * 100 for v in history["accuracy"]],
                color=_TRAIN_COLOR, linewidth=2, marker="o", markersize=4, label="Train accuracy")
    ax_acc.plot(epochs, [v * 100 for v in history["val_accuracy"]],
                color=_VAL_COLOR, linewidth=2, marker="s", markersize=4, label="Val accuracy")
    ax_acc.axvline(best, color=_BEST_COLOR, linestyle="--", linewidth=1.5,
                   label=f"Best epoch ({best})")
    ax_acc.axhline(97, color="gray", linestyle=":", linewidth=1, label="97% target")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy (%)")
    ax_acc.set_title("Accuracy")
    ax_acc.legend(fontsize=9)
    ax_acc.set_ylim(88, 101)
    ax_acc.set_xticks(epochs)
    ax_acc.grid(alpha=0.3)

    # ── loss ──
    ax_loss.plot(epochs, history["loss"],
                 color=_TRAIN_COLOR, linewidth=2, marker="o", markersize=4, label="Train loss")
    ax_loss.plot(epochs, history["val_loss"],
                 color=_VAL_COLOR, linewidth=2, marker="s", markersize=4, label="Val loss")
    ax_loss.axvline(best, color=_BEST_COLOR, linestyle="--", linewidth=1.5,
                    label=f"Best epoch ({best})")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.set_title("Loss")
    ax_loss.legend(fontsize=9)
    ax_loss.set_xticks(epochs)
    ax_loss.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


# ── plot 2: per-class metrics ────────────────────────────────────────────────

def plot_class_metrics(y_true: np.ndarray, y_pred: np.ndarray, out_path: str) -> None:
    """Save grouped bar chart of per-class precision, recall, F1 to out_path."""
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=_DIGITS, zero_division=0
    )

    x      = np.arange(len(_DIGITS))
    width  = 0.26
    fig, ax = plt.subplots(figsize=(13, 6))

    bars_p = ax.bar(x - width,     precision * 100, width, label="Precision", color="#2196F3", alpha=0.85)
    bars_r = ax.bar(x,             recall    * 100, width, label="Recall",    color="#FF5722", alpha=0.85)
    bars_f = ax.bar(x + width,     f1        * 100, width, label="F1-score",  color="#4CAF50", alpha=0.85)

    # annotate bars with values
    for bars in (bars_p, bars_r, bars_f):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.2,
                    f"{h:.1f}", ha="center", va="bottom", fontsize=7)

    ax.set_xlabel("Digit class")
    ax.set_ylabel("Score (%)")
    ax.set_title("Per-Class Classification Metrics — MNIST Test Set", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([str(d) for d in _DIGITS])
    ax.set_ylim(93, 102)
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)

    # summary table below chart
    macro_p = precision.mean() * 100
    macro_r = recall.mean()    * 100
    macro_f = f1.mean()        * 100
    ax.text(0.99, 0.02,
            f"Macro avg — Precision: {macro_p:.2f}%  Recall: {macro_r:.2f}%  F1: {macro_f:.2f}%",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", edgecolor="gray"))

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


# ── plot 3: confusion matrix ─────────────────────────────────────────────────

def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, out_path: str) -> None:
    """Save annotated, row-normalised confusion matrix heatmap to out_path."""
    cm      = confusion_matrix(y_true, y_pred, labels=_DIGITS)
    cm_norm = cm.astype("float") / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(16, 7),
                              gridspec_kw={"width_ratios": [1, 1]})
    fig.suptitle("Confusion Matrix — MNIST Test Set (10,000 samples)",
                 fontsize=13, fontweight="bold")

    for ax, data, title, fmt in zip(
        axes,
        [cm, cm_norm],
        ["Raw counts", "Row-normalised (recall per class)"],
        ["{:d}", "{:.2f}"],
    ):
        im = ax.imshow(data, interpolation="nearest",
                       cmap="Blues", vmin=0,
                       vmax=data.max())
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        thresh = data.max() / 2
        for i in range(10):
            for j in range(10):
                val = data[i, j]
                ax.text(j, i, fmt.format(val), ha="center", va="center",
                        fontsize=7,
                        color="white" if val > thresh else "black")
        ax.set(xticks=_DIGITS, yticks=_DIGITS,
               xticklabels=_DIGITS, yticklabels=_DIGITS,
               xlabel="Predicted label", ylabel="True label",
               title=title)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


# ── main entry ───────────────────────────────────────────────────────────────

def visualize(config: dict) -> None:
    """Generate all three visualisation PNGs for the current experiment.

    Args:
        config: parsed config.yaml dict.
    """
    training_cfg  = config["training"]
    inference_cfg = config["inference"]
    plot_dir      = os.path.join("experiment_logs", "plots")
    os.makedirs(plot_dir, exist_ok=True)

    # ── training curves ──
    history = _load_history(training_cfg["checkpoint_dir"])
    plot_training_curves(
        history,
        os.path.join(plot_dir, "training_curves.png"),
    )

    # ── per-class metrics + confusion matrix ──
    print("Loading model and test data for per-class metrics…")
    model = tf.keras.models.load_model(inference_cfg["model_path"])
    _, _, (x_test, y_true) = load_data(config)
    y_pred = np.argmax(model.predict(x_test, verbose=0), axis=1)

    plot_class_metrics(
        y_true, y_pred,
        os.path.join(plot_dir, "class_metrics.png"),
    )
    plot_confusion_matrix(
        y_true, y_pred,
        os.path.join(plot_dir, "confusion_matrix.png"),
    )

    print(f"\nAll plots saved to {plot_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate MNIST result visualisations")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    visualize(cfg)
