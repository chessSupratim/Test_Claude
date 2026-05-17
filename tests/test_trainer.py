"""Tests for src/train.py — compilation, training loop, checkpoint, callbacks."""

import os

import numpy as np
import pytest

from src.train import train


@pytest.fixture
def config(tmp_path):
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
            "epochs": 2,
            "batch_size": 32,
            "learning_rate": 0.001,
            "optimizer": "adam",
            "loss": "sparse_categorical_crossentropy",
            "early_stopping_patience": 2,
            "checkpoint_dir": str(tmp_path / "checkpoints"),
            "log_dir": str(tmp_path / "logs"),
        },
    }


@pytest.fixture
def fake_data():
    rng = np.random.default_rng(0)
    make = lambda n: (rng.random((n, 784)).astype("float32"), rng.integers(0, 10, n))
    return make(200), make(20), make(50)


def test_training_runs(config, fake_data, monkeypatch):
    monkeypatch.setattr("src.train.load_data", lambda cfg: fake_data)
    history = train(config)
    assert "accuracy" in history.history
    assert "val_accuracy" in history.history


def test_checkpoint_saved(config, fake_data, monkeypatch):
    monkeypatch.setattr("src.train.load_data", lambda cfg: fake_data)
    train(config)
    checkpoint = os.path.join(config["training"]["checkpoint_dir"], "best_model.keras")
    assert os.path.exists(checkpoint)


def test_epochs_not_exceeded(config, fake_data, monkeypatch):
    monkeypatch.setattr("src.train.load_data", lambda cfg: fake_data)
    history = train(config)
    assert len(history.history["accuracy"]) <= config["training"]["epochs"]


def test_all_optimizers(config, fake_data, monkeypatch):
    for opt in ("adam", "sgd", "rmsprop"):
        config["training"]["optimizer"] = opt
        monkeypatch.setattr("src.train.load_data", lambda cfg: fake_data)
        history = train(config)
        assert "accuracy" in history.history


def test_batch_loss_logger_fires(config, fake_data, monkeypatch, capsys):
    """BatchLossLogger should print after batch 100 when dataset has ≥100 batches."""
    rng = np.random.default_rng(1)
    # 150 samples at batch_size=1 → 150 batches → logger fires at batch 100
    large_train = (rng.random((150, 784)).astype("float32"), rng.integers(0, 10, 150))
    large_data = (large_train, fake_data[1], fake_data[2])
    config["training"]["batch_size"] = 1
    config["training"]["epochs"] = 1
    monkeypatch.setattr("src.train.load_data", lambda cfg: large_data)
    train(config)
    captured = capsys.readouterr()
    assert "Batch 100" in captured.out
