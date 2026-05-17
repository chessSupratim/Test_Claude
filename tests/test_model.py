"""Tests for src/model.py — output shape, forward pass, layer structure."""

import numpy as np
import pytest
import tensorflow as tf
from src.model import build_model


@pytest.fixture
def config():
    return {
        "model": {
            "hidden_layers": [256, 128],
            "activation": "relu",
            "dropout_rate": 0.2,
            "output_activation": "softmax",
            "num_classes": 10,
        }
    }


@pytest.fixture
def model(config):
    return build_model(config)


def test_output_shape(model):
    x = np.random.rand(32, 784).astype("float32")
    out = model(x, training=False)
    assert out.shape == (32, 10)


def test_output_sums_to_one(model):
    x = np.random.rand(16, 784).astype("float32")
    out = model(x, training=False).numpy()
    np.testing.assert_allclose(out.sum(axis=1), np.ones(16), atol=1e-5)


def test_batchnorm_present(model):
    bn_layers = [l for l in model.layers if isinstance(l, tf.keras.layers.BatchNormalization)]
    assert len(bn_layers) == 2  # one per hidden layer


def test_dropout_present(model):
    dropout_layers = [l for l in model.layers if isinstance(l, tf.keras.layers.Dropout)]
    assert len(dropout_layers) == 2


def test_output_layer_units(model):
    assert model.layers[-1].units == 10


def test_hidden_layer_units(model):
    dense_layers = [l for l in model.layers if isinstance(l, tf.keras.layers.Dense)]
    # Last Dense is output; the rest are hidden
    hidden_units = [l.units for l in dense_layers[:-1]]
    assert hidden_units == [256, 128]


def test_configurable_hidden_layers(config):
    config["model"]["hidden_layers"] = [512, 256, 128]
    model = build_model(config)
    dense_layers = [l for l in model.layers if isinstance(l, tf.keras.layers.Dense)]
    assert len(dense_layers) == 4  # 3 hidden + 1 output


def test_uncompiled(model):
    assert not model.compiled
