"""Tests for src/infer.py — preprocessing, single image, directory, output file."""

import os
import types

import numpy as np
import pytest
from PIL import Image
import tensorflow as tf

from src.infer import preprocess_image, predict_single, infer


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_image(tmp_path, name="digit.png", mode="L", size=(28, 28), color=0):
    """Save a solid-colour PNG and return its path."""
    img = Image.new(mode, size, color=color)
    path = str(tmp_path / name)
    img.save(path)
    return path


def _mock_model(predicted_class: int = 3):
    """Return a mock object whose predict() returns a one-hot-ish softmax array."""
    probs = np.full((1, 10), 0.01, dtype="float32")
    probs[0, predicted_class] = 0.91

    class FakeModel:
        def predict(self, x, verbose=0):
            return probs

    return FakeModel()


@pytest.fixture
def saved_model(tmp_path):
    """Build and save a tiny real Keras model."""
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(784,)),
        tf.keras.layers.Dense(10, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy")
    path = str(tmp_path / "best_model.keras")
    model.save(path)
    return path


@pytest.fixture
def config(tmp_path, saved_model):
    return {
        "inference": {
            "model_path": saved_model,
            "output_dir": str(tmp_path / "predictions"),
        }
    }


# ---------------------------------------------------------------------------
# preprocess_image
# ---------------------------------------------------------------------------

def test_preprocess_output_shape(tmp_path):
    path = _make_image(tmp_path, color=0)
    arr = preprocess_image(path)
    assert arr.shape == (784,)


def test_preprocess_dtype(tmp_path):
    path = _make_image(tmp_path, color=128)
    arr = preprocess_image(path)
    assert arr.dtype == np.float32


def test_preprocess_normalized_range(tmp_path):
    path = _make_image(tmp_path, color=200)
    arr = preprocess_image(path)
    assert arr.min() >= 0.0
    assert arr.max() <= 1.0


def test_preprocess_rgb_image(tmp_path):
    """RGB images should be converted to grayscale without error."""
    path = _make_image(tmp_path, name="color.png", mode="RGB", color=(255, 0, 0))
    arr = preprocess_image(path)
    assert arr.shape == (784,)


def test_preprocess_auto_invert_light_bg(tmp_path):
    """A white image (mean=1.0) should be inverted to near-zero."""
    path = _make_image(tmp_path, color=255)
    arr = preprocess_image(path)
    assert arr.mean() < 0.1


def test_preprocess_no_invert_dark_bg(tmp_path):
    """A black image (mean=0.0) should not be inverted."""
    path = _make_image(tmp_path, color=0)
    arr = preprocess_image(path)
    assert arr.mean() < 0.1


def test_preprocess_resizes_large_image(tmp_path):
    path = _make_image(tmp_path, size=(256, 256), color=50)
    arr = preprocess_image(path)
    assert arr.shape == (784,)


# ---------------------------------------------------------------------------
# predict_single
# ---------------------------------------------------------------------------

def test_predict_single_returns_correct_class(tmp_path):
    path = _make_image(tmp_path, color=0)
    model = _mock_model(predicted_class=7)
    result = predict_single(path, model)
    assert result["predicted"] == 7


def test_predict_single_confidence_range(tmp_path):
    path = _make_image(tmp_path, color=0)
    model = _mock_model(predicted_class=3)
    result = predict_single(path, model)
    assert 0.0 <= result["confidence"] <= 1.0


def test_predict_single_name(tmp_path):
    path = _make_image(tmp_path, name="seven.png", color=0)
    model = _mock_model(predicted_class=7)
    result = predict_single(path, model)
    assert result["name"] == "seven.png"


# ---------------------------------------------------------------------------
# infer — single image
# ---------------------------------------------------------------------------

def test_infer_single_image(config, tmp_path, monkeypatch):
    path = _make_image(tmp_path, name="digit.png", color=0)
    monkeypatch.setattr(
        "src.infer.tf.keras.models.load_model",
        lambda p: _mock_model(predicted_class=5),
    )
    results = infer(config, image_path=path)
    assert len(results) == 1
    assert results[0]["predicted"] == 5


def test_infer_prints_result(config, tmp_path, monkeypatch, capsys):
    path = _make_image(tmp_path, name="digit.png", color=0)
    monkeypatch.setattr(
        "src.infer.tf.keras.models.load_model",
        lambda p: _mock_model(predicted_class=2),
    )
    infer(config, image_path=path)
    out = capsys.readouterr().out
    assert "predicted: 2" in out
    assert "confidence" in out


# ---------------------------------------------------------------------------
# infer — directory
# ---------------------------------------------------------------------------

def test_infer_directory(config, tmp_path, monkeypatch):
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    for name in ("a.png", "b.png", "c.jpg"):
        _make_image(img_dir, name=name, color=0)
    monkeypatch.setattr(
        "src.infer.tf.keras.models.load_model",
        lambda p: _mock_model(predicted_class=1),
    )
    results = infer(config, dir_path=str(img_dir))
    assert len(results) == 3


def test_infer_saves_output_file(config, tmp_path, monkeypatch):
    path = _make_image(tmp_path, name="digit.png", color=0)
    monkeypatch.setattr(
        "src.infer.tf.keras.models.load_model",
        lambda p: _mock_model(predicted_class=4),
    )
    infer(config, image_path=path)
    out_file = os.path.join(config["inference"]["output_dir"], "predictions.txt")
    assert os.path.exists(out_file)


def test_infer_raises_without_args(config):
    with pytest.raises(ValueError):
        infer(config)
