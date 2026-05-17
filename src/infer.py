"""
Inference pipeline for the MNIST digit classifier.

Loads the saved model and predicts on a single image or a directory of images.
Each image is converted to grayscale, resized to 28×28, normalized, and
auto-inverted if needed to match the MNIST convention (light digit, dark bg).

Minimal usage example:
    import yaml
    from src.infer import infer

    with open("config.yaml") as f:
        config = yaml.safe_load(f)

    results = infer(config, image_path="my_digit.png")
    # [{'name': 'my_digit.png', 'predicted': 7, 'confidence': 0.992}]
"""

import argparse
import os

import numpy as np
import yaml
from PIL import Image
import tensorflow as tf


def preprocess_image(image_path: str) -> np.ndarray:
    """Load and preprocess an image to match MNIST training format.

    Steps:
      1. Convert to grayscale (L mode).
      2. Resize to 28×28 with Lanczos resampling.
      3. Normalise pixel values to [0.0, 1.0].
      4. Auto-invert if mean > 0.5 (light background / dark digit → MNIST
         convention is dark background / light digit).
      5. Flatten to a (784,) vector.

    Args:
        image_path: path to any PIL-readable image file.

    Returns:
        float32 NumPy array of shape (784,).
    """
    img = Image.open(image_path).convert("L")
    img = img.resize((28, 28), Image.LANCZOS)
    arr = np.array(img, dtype="float32") / 255.0
    if arr.mean() > 0.5:
        arr = 1.0 - arr
    return arr.flatten()


def predict_single(image_path: str, model: tf.keras.Model) -> dict:
    """Run inference on one image file.

    Args:
        image_path: path to an image.
        model: loaded Keras model.

    Returns:
        dict with keys 'name' (str), 'predicted' (int), 'confidence' (float).
    """
    arr = preprocess_image(image_path)
    probs = model.predict(arr[np.newaxis, :], verbose=0)[0]
    predicted = int(np.argmax(probs))
    confidence = float(probs[predicted])
    return {
        "name": os.path.basename(image_path),
        "predicted": predicted,
        "confidence": confidence,
    }


def infer(config: dict, image_path: str = None, dir_path: str = None) -> list:
    """Run inference on a single image or every image in a directory.

    Loads the model from config['inference']['model_path'], processes each
    image, prints results to stdout, and optionally saves a text summary to
    config['inference']['output_dir'].

    Args:
        config: parsed config.yaml dict.
        image_path: path to a single image file (mutually exclusive with dir_path).
        dir_path: path to a directory of images (mutually exclusive with image_path).

    Returns:
        List of result dicts, each with 'name', 'predicted', 'confidence'.
    """
    if image_path is None and dir_path is None:
        raise ValueError("Provide either image_path or dir_path.")

    model = tf.keras.models.load_model(config["inference"]["model_path"])

    image_paths = []
    if image_path:
        image_paths = [image_path]
    else:
        supported = {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}
        image_paths = [
            os.path.join(dir_path, f)
            for f in sorted(os.listdir(dir_path))
            if os.path.splitext(f)[1].lower() in supported
        ]

    results = []
    for path in image_paths:
        result = predict_single(path, model)
        results.append(result)
        print(
            f"{result['name']} → predicted: {result['predicted']}"
            f"  (confidence: {result['confidence'] * 100:.1f}%)"
        )

    output_dir = config["inference"].get("output_dir")
    if output_dir:
        _save_results(results, output_dir)

    return results


def _save_results(results: list, output_dir: str) -> None:
    """Write inference results to a text file in output_dir."""
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, "predictions.txt")
    with open(out_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(
                f"{r['name']} → predicted: {r['predicted']}"
                f"  (confidence: {r['confidence'] * 100:.1f}%)\n"
            )
    print(f"\nResults saved to {out_path}")


def main(config: dict, image_path: str = None, dir_path: str = None) -> None:
    infer(config, image_path=image_path, dir_path=dir_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run inference on MNIST classifier")
    parser.add_argument("--config", default="config.yaml")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", help="Path to a single image file")
    group.add_argument("--dir", help="Path to a directory of images")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    main(cfg, image_path=args.image, dir_path=args.dir)
