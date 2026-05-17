"""
Hyperparameter tuning pipeline for the MNIST digit classifier.

Runs grid or random search over the search space defined in config['tuning'].
Each trial trains a fresh model capped at max_epochs_per_trial epochs and
records val_accuracy. All results are appended to a CSV file in real time.

Minimal usage example:
    import yaml
    from src.tune import tune

    with open("config.yaml") as f:
        config = yaml.safe_load(f)

    results = tune(config)
    print(f"Best val_accuracy: {results[0]['val_accuracy']:.4f}")
"""

import argparse
import copy
import csv
import itertools
import os
import random

import tensorflow as tf
import yaml

from src.data_loader import load_data
from src.model import build_model


_OPTIMIZERS = {
    "adam": tf.keras.optimizers.Adam,
    "sgd": tf.keras.optimizers.SGD,
    "rmsprop": tf.keras.optimizers.RMSprop,
}

_CSV_FIELDS = [
    "trial_id", "learning_rate", "batch_size",
    "hidden_layers", "dropout_rate", "val_accuracy", "epochs_run",
]


def build_search_space(tuning_cfg: dict) -> list:
    """Return every combination of hyperparameters as a list of dicts.

    Reads config['tuning']['search_space'] which must contain lists for:
      learning_rate, batch_size, hidden_layers, dropout_rate.

    Returns:
        List of dicts, each with the four keys above. Length equals the
        cartesian product of all list lengths.
    """
    space = tuning_cfg["search_space"]
    keys = ["learning_rate", "batch_size", "hidden_layers", "dropout_rate"]
    return [
        dict(zip(keys, combo))
        for combo in itertools.product(*[space[k] for k in keys])
    ]


def _run_trial(trial_config: dict, data: tuple, trial_id: int, max_epochs: int) -> dict:
    """Train one hyperparameter trial and return its metrics.

    Args:
        trial_config: deep-copied config dict with this trial's hyperparams applied.
        data: (train, val, test) split from load_data — test split is ignored.
        trial_id: 1-based integer label for logging.
        max_epochs: maximum epochs to train (overrides training.epochs).

    Returns:
        Dict with CSV_FIELDS keys.
    """
    (x_train, y_train), (x_val, y_val), _ = data
    training_cfg = trial_config["training"]

    model = build_model(trial_config)
    optimizer_cls = _OPTIMIZERS[training_cfg["optimizer"]]
    model.compile(
        optimizer=optimizer_cls(learning_rate=training_cfg["learning_rate"]),
        loss=training_cfg["loss"],
        metrics=["accuracy"],
    )

    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=training_cfg["early_stopping_patience"],
        restore_best_weights=True,
        verbose=0,
    )

    history = model.fit(
        x_train, y_train,
        epochs=max_epochs,
        batch_size=training_cfg["batch_size"],
        validation_data=(x_val, y_val),
        callbacks=[early_stop],
        verbose=0,
    )

    best_val_acc = max(history.history["val_accuracy"])
    epochs_run = len(history.history["val_accuracy"])

    return {
        "trial_id": trial_id,
        "learning_rate": training_cfg["learning_rate"],
        "batch_size": training_cfg["batch_size"],
        "hidden_layers": str(trial_config["model"]["hidden_layers"]),
        "dropout_rate": trial_config["model"]["dropout_rate"],
        "val_accuracy": round(float(best_val_acc), 6),
        "epochs_run": epochs_run,
    }


def tune(config: dict) -> list:
    """Run hyperparameter search and save all trial results to CSV.

    Loads data once and reuses it across all trials. Each trial gets a
    fresh model built from a deep copy of config with the trial's
    hyperparams applied.

    Args:
        config: parsed config.yaml dict.

    Returns:
        List of trial result dicts sorted by val_accuracy descending.
        The CSV at config['tuning']['results_path'] is also written.
    """
    tuning_cfg = config["tuning"]
    max_epochs = tuning_cfg.get("max_epochs_per_trial", 5)
    results_path = tuning_cfg["results_path"]

    data = load_data(config)

    all_combos = build_search_space(tuning_cfg)

    if tuning_cfg["strategy"] == "random":
        rng = random.Random(42)
        n = min(tuning_cfg["num_trials"], len(all_combos))
        combos = rng.sample(all_combos, n)
    else:
        combos = all_combos

    results_dir = os.path.dirname(results_path)
    if results_dir:
        os.makedirs(results_dir, exist_ok=True)

    results = []
    with open(results_path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=_CSV_FIELDS)
        writer.writeheader()

        for trial_id, combo in enumerate(combos, start=1):
            print(
                f"\nTrial {trial_id}/{len(combos)}: "
                f"lr={combo['learning_rate']}  "
                f"batch={combo['batch_size']}  "
                f"layers={combo['hidden_layers']}  "
                f"dropout={combo['dropout_rate']}"
            )

            trial_config = copy.deepcopy(config)
            trial_config["training"]["learning_rate"] = combo["learning_rate"]
            trial_config["training"]["batch_size"] = combo["batch_size"]
            trial_config["model"]["hidden_layers"] = combo["hidden_layers"]
            trial_config["model"]["dropout_rate"] = combo["dropout_rate"]

            result = _run_trial(trial_config, data, trial_id, max_epochs)
            results.append(result)
            writer.writerow(result)
            csv_file.flush()

            print(f"  val_accuracy={result['val_accuracy']:.4f}  epochs_run={result['epochs_run']}")

    results.sort(key=lambda r: r["val_accuracy"], reverse=True)
    best = results[0]
    print(
        f"\nBest trial (#{best['trial_id']}): "
        f"lr={best['learning_rate']}  batch={best['batch_size']}  "
        f"layers={best['hidden_layers']}  dropout={best['dropout_rate']}"
        f"\n  val_accuracy={best['val_accuracy']:.4f}"
    )

    return results


def main(config: dict) -> None:
    tune(config)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hyperparameter tuning for MNIST classifier")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    main(cfg)
