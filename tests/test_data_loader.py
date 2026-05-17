"""Tests for src/data_loader.py — output shapes, dtypes, value ranges, split sizes."""

import numpy as np
import pytest
from src.data_loader import load_data


@pytest.fixture
def config():
    return {
        "data": {
            "normalize": True,
            "flatten": True,
            "validation_split": 0.1,
        }
    }


@pytest.fixture
def splits(config):
    return load_data(config)


def test_split_count(splits):
    (x_train, _), (x_val, _), (x_test, _) = splits
    assert len(x_train) + len(x_val) == 60_000
    assert len(x_test) == 10_000


def test_val_size(splits, config):
    (x_train, _), (x_val, _), _ = splits
    expected_val = int(60_000 * config["data"]["validation_split"])
    assert len(x_val) == expected_val
    assert len(x_train) == 60_000 - expected_val


def test_flattened_shape(splits):
    (x_train, _), (x_val, _), (x_test, _) = splits
    assert x_train.shape[1] == 784
    assert x_val.shape[1] == 784
    assert x_test.shape[1] == 784


def test_normalized_range(splits):
    (x_train, _), (x_val, _), (x_test, _) = splits
    for arr in (x_train, x_val, x_test):
        assert arr.min() >= 0.0
        assert arr.max() <= 1.0


def test_dtype_float32(splits):
    (x_train, _), (x_val, _), (x_test, _) = splits
    for arr in (x_train, x_val, x_test):
        assert arr.dtype == np.float32


def test_label_range(splits):
    (_, y_train), (_, y_val), (_, y_test) = splits
    for labels in (y_train, y_val, y_test):
        assert labels.min() >= 0
        assert labels.max() <= 9


def test_no_flatten(config):
    config["data"]["flatten"] = False
    (x_train, _), _, _ = load_data(config)
    assert x_train.ndim == 3
    assert x_train.shape[1:] == (28, 28)


def test_no_normalize(config):
    config["data"]["normalize"] = False
    (x_train, _), _, _ = load_data(config)
    assert x_train.max() > 1.0


def test_reproducible(config):
    splits_a = load_data(config)
    splits_b = load_data(config)
    np.testing.assert_array_equal(splits_a[0][0], splits_b[0][0])
