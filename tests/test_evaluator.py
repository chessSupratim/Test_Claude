"""Tests for src/evaluate.py — accuracy reporting, confusion matrix shape and output."""

import os

import numpy as np
import pytest
import tensorflow as tf

from src.evaluate import evaluate, _print_confusion_matrix, _save_confusion_matrix


@pytest.fixture
def saved_model(tmp_path):
    """Build, compile, and save a minimal model to tmp_path."""
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(784,)),
        tf.keras.layers.Dense(10, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model_path = str(tmp_path / "best_model.keras")
    model.save(model_path)
    return model_path


@pytest.fixture
def config(tmp_path, saved_model):
    return {
        "data": {
            "normalize": True,
            "flatten": True,
            "validation_split": 0.1,
        },
        "inference": {
            "model_path": saved_model,
            "output_dir": str(tmp_path / "predictions"),
        },
    }


@pytest.fixture
def fake_data():
    rng = np.random.default_rng(0)
    make = lambda n: (rng.random((n, 784)).astype("float32"), rng.integers(0, 10, n))
    return make(200), make(20), make(100)


def test_returns_accuracy_and_loss(config, fake_data, monkeypatch):
    monkeypatch.setattr("src.evaluate.load_data", lambda cfg: fake_data)
    results = evaluate(config)
    assert "test_accuracy" in results
    assert "test_loss" in results
    assert 0.0 <= results["test_accuracy"] <= 1.0
    assert results["test_loss"] >= 0.0


def test_confusion_matrix_shape(config, fake_data, monkeypatch):
    monkeypatch.setattr("src.evaluate.load_data", lambda cfg: fake_data)
    results = evaluate(config)
    assert results["confusion_matrix"].shape == (10, 10)


def test_confusion_matrix_sum_equals_test_size(config, fake_data, monkeypatch):
    monkeypatch.setattr("src.evaluate.load_data", lambda cfg: fake_data)
    results = evaluate(config)
    _, _, (x_test, _) = fake_data
    assert results["confusion_matrix"].sum() == len(x_test)


def test_confusion_matrix_png_saved(config, fake_data, monkeypatch):
    monkeypatch.setattr("src.evaluate.load_data", lambda cfg: fake_data)
    evaluate(config)
    png = os.path.join(config["inference"]["output_dir"], "confusion_matrix.png")
    assert os.path.exists(png)


def test_print_confusion_matrix(capsys):
    cm = np.eye(10, dtype=int) * 99
    _print_confusion_matrix(cm)
    captured = capsys.readouterr()
    assert "Confusion matrix" in captured.out
    assert "99" in captured.out


def test_save_confusion_matrix(tmp_path):
    cm = np.eye(10, dtype=int) * 50
    _save_confusion_matrix(cm, str(tmp_path))
    assert os.path.exists(tmp_path / "confusion_matrix.png")
