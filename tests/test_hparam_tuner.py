"""Tests for src/tune.py — search space, grid/random strategy, CSV output, best trial."""

import csv
import os

import numpy as np
import pytest

from src.tune import build_search_space, tune


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def base_config(tmp_path):
    return {
        "data": {
            "normalize": True,
            "flatten": True,
            "validation_split": 0.1,
        },
        "model": {
            "hidden_layers": [64],
            "activation": "relu",
            "dropout_rate": 0.1,
            "output_activation": "softmax",
            "num_classes": 10,
        },
        "training": {
            "epochs": 5,
            "batch_size": 32,
            "learning_rate": 0.001,
            "optimizer": "adam",
            "loss": "sparse_categorical_crossentropy",
            "early_stopping_patience": 2,
            "checkpoint_dir": str(tmp_path / "checkpoints"),
            "log_dir": str(tmp_path / "logs"),
        },
        "tuning": {
            "strategy": "grid",
            "num_trials": 4,
            "max_epochs_per_trial": 2,
            "search_space": {
                "learning_rate": [0.01, 0.001],
                "batch_size": [32, 64],
                "hidden_layers": [[32], [64]],
                "dropout_rate": [0.1, 0.2],
            },
            "results_path": str(tmp_path / "tuning_results.csv"),
        },
    }


@pytest.fixture
def fake_data():
    rng = np.random.default_rng(0)
    make = lambda n: (rng.random((n, 784)).astype("float32"), rng.integers(0, 10, n))
    return make(200), make(20), make(50)


# ---------------------------------------------------------------------------
# build_search_space
# ---------------------------------------------------------------------------

def test_grid_size(base_config):
    combos = build_search_space(base_config["tuning"])
    # 2 lr × 2 batch × 2 layers × 2 dropout = 16
    assert len(combos) == 16


def test_combo_has_required_keys(base_config):
    combos = build_search_space(base_config["tuning"])
    required = {"learning_rate", "batch_size", "hidden_layers", "dropout_rate"}
    for combo in combos:
        assert required == set(combo.keys())


def test_all_values_present(base_config):
    combos = build_search_space(base_config["tuning"])
    lrs = {c["learning_rate"] for c in combos}
    assert lrs == {0.01, 0.001}


def test_no_duplicate_combos(base_config):
    combos = build_search_space(base_config["tuning"])
    # Serialise each combo to check uniqueness
    as_tuples = [
        (c["learning_rate"], c["batch_size"], str(c["hidden_layers"]), c["dropout_rate"])
        for c in combos
    ]
    assert len(as_tuples) == len(set(as_tuples))


# ---------------------------------------------------------------------------
# tune — grid search
# ---------------------------------------------------------------------------

def test_grid_csv_written(base_config, fake_data, monkeypatch):
    monkeypatch.setattr("src.tune.load_data", lambda cfg: fake_data)
    tune(base_config)
    assert os.path.exists(base_config["tuning"]["results_path"])


def test_grid_csv_row_count(base_config, fake_data, monkeypatch):
    monkeypatch.setattr("src.tune.load_data", lambda cfg: fake_data)
    tune(base_config)
    with open(base_config["tuning"]["results_path"], encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    # 2 × 2 × 2 × 2 = 16 trials
    assert len(rows) == 16


def test_grid_csv_columns(base_config, fake_data, monkeypatch):
    monkeypatch.setattr("src.tune.load_data", lambda cfg: fake_data)
    tune(base_config)
    with open(base_config["tuning"]["results_path"], encoding="utf-8") as f:
        reader = csv.DictReader(f)
        cols = set(reader.fieldnames)
    expected = {"trial_id", "learning_rate", "batch_size", "hidden_layers",
                "dropout_rate", "val_accuracy", "epochs_run"}
    assert expected == cols


def test_grid_returns_sorted_results(base_config, fake_data, monkeypatch):
    monkeypatch.setattr("src.tune.load_data", lambda cfg: fake_data)
    results = tune(base_config)
    accs = [r["val_accuracy"] for r in results]
    assert accs == sorted(accs, reverse=True)


def test_best_trial_has_highest_accuracy(base_config, fake_data, monkeypatch):
    monkeypatch.setattr("src.tune.load_data", lambda cfg: fake_data)
    results = tune(base_config)
    best_acc = max(r["val_accuracy"] for r in results)
    assert results[0]["val_accuracy"] == best_acc


# ---------------------------------------------------------------------------
# tune — random search
# ---------------------------------------------------------------------------

def test_random_respects_num_trials(base_config, fake_data, monkeypatch):
    base_config["tuning"]["strategy"] = "random"
    base_config["tuning"]["num_trials"] = 3
    monkeypatch.setattr("src.tune.load_data", lambda cfg: fake_data)
    results = tune(base_config)
    assert len(results) == 3


def test_random_does_not_exceed_search_space(base_config, fake_data, monkeypatch):
    """num_trials larger than the space should be capped at the space size."""
    base_config["tuning"]["strategy"] = "random"
    base_config["tuning"]["num_trials"] = 999
    monkeypatch.setattr("src.tune.load_data", lambda cfg: fake_data)
    results = tune(base_config)
    assert len(results) <= 16


# ---------------------------------------------------------------------------
# trial isolation
# ---------------------------------------------------------------------------

def test_each_trial_uses_correct_hyperparams(base_config, fake_data, monkeypatch):
    """Verify CSV rows reflect the trial's actual hyperparams, not the base config."""
    monkeypatch.setattr("src.tune.load_data", lambda cfg: fake_data)
    tune(base_config)
    with open(base_config["tuning"]["results_path"], encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    lrs_in_csv = {float(r["learning_rate"]) for r in rows}
    assert lrs_in_csv == {0.01, 0.001}
