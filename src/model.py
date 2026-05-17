"""
MNIST dense neural network model definition.

Builds a configurable fully-connected network with BatchNormalization and
Dropout after each hidden layer. Returns an uncompiled Keras model.

Minimal usage example:
    import yaml
    from src.model import build_model

    with open("config.yaml") as f:
        config = yaml.safe_load(f)

    model = build_model(config)
    model.summary()
"""

import tensorflow as tf


def build_model(config: dict) -> tf.keras.Model:
    """Build and return an uncompiled Keras Sequential model.

    Architecture per hidden layer (in order):
        Dense(units) → BatchNormalization → Activation → Dropout

    Final layer:
        Dense(num_classes, activation=output_activation)

    Args:
        config: parsed config.yaml dict. Reads keys under config['model']:
            - hidden_layers (list[int]): units per hidden layer, e.g. [256, 128]
            - activation (str): hidden activation, e.g. 'relu'
            - dropout_rate (float): dropout fraction, e.g. 0.2
            - output_activation (str): output activation, e.g. 'softmax'
            - num_classes (int): number of output classes (10 for MNIST)

    Returns:
        Uncompiled tf.keras.Sequential model.
    """
    model_cfg = config["model"]

    layers = [tf.keras.layers.Input(shape=(784,))]

    for units in model_cfg["hidden_layers"]:
        layers += [
            tf.keras.layers.Dense(units),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Activation(model_cfg["activation"]),
            tf.keras.layers.Dropout(model_cfg["dropout_rate"]),
        ]

    layers.append(
        tf.keras.layers.Dense(
            model_cfg["num_classes"],
            activation=model_cfg["output_activation"],
        )
    )

    return tf.keras.Sequential(layers)
