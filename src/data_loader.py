"""
MNIST data loading pipeline.

Loads the MNIST dataset, applies normalization and flattening as specified
in config, then splits the training set into train and validation subsets.

Minimal usage example:
    import yaml
    from src.data_loader import load_data

    with open("config.yaml") as f:
        config = yaml.safe_load(f)

    (x_train, y_train), (x_val, y_val), (x_test, y_test) = load_data(config)
    print(x_train.shape)  # (54000, 784) with default config
"""

import numpy as np
import tensorflow as tf


def load_data(config: dict) -> tuple:
    """Load, preprocess, and split the MNIST dataset.

    Reads preprocessing settings from config['data']:
        - normalize (bool): scale pixel values from [0, 255] to [0.0, 1.0]
        - flatten (bool): reshape (N, 28, 28) images to (N, 784) vectors
        - validation_split (float): fraction of training data reserved for validation

    The training set is shuffled with a fixed random seed before splitting
    so results are reproducible across runs.

    Args:
        config: parsed config.yaml dict.

    Returns:
        Tuple of ((x_train, y_train), (x_val, y_val), (x_test, y_test)) as
        NumPy arrays. Labels are integer class indices (0–9).
    """
    data_cfg = config["data"]

    (x_train_full, y_train_full), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

    if data_cfg["normalize"]:
        x_train_full = x_train_full.astype("float32") / 255.0
        x_test = x_test.astype("float32") / 255.0

    if data_cfg["flatten"]:
        x_train_full = x_train_full.reshape(len(x_train_full), -1)
        x_test = x_test.reshape(len(x_test), -1)

    # Reproducible shuffle before splitting
    rng = np.random.default_rng(seed=42)
    indices = rng.permutation(len(x_train_full))
    x_train_full = x_train_full[indices]
    y_train_full = y_train_full[indices]

    val_size = int(len(x_train_full) * data_cfg["validation_split"])
    x_val, y_val = x_train_full[:val_size], y_train_full[:val_size]
    x_train, y_train = x_train_full[val_size:], y_train_full[val_size:]

    return (x_train, y_train), (x_val, y_val), (x_test, y_test)
