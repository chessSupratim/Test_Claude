"""
Entry point for the MNIST digit recognition project.

Reads config['pipeline'] to select which pipeline to run:
  train    — train and validate the model (src/train.py)
  evaluate — evaluate saved model on test set (src/evaluate.py)
  infer    — run inference on one image or a directory (src/infer.py)
  tune     — hyperparameter search (src/tune.py)

Minimal usage example:
    # Edit config.yaml to set pipeline: train, then run:
    python main.py --config config.yaml

    # Or override pipeline at the command line:
    python main.py --config config.yaml --pipeline evaluate

    # Inference requires --image or --dir as well:
    python main.py --config config.yaml --pipeline infer --image digit.png
"""

import argparse

import yaml

from src.train import main as train_main
from src.evaluate import main as evaluate_main
from src.infer import main as infer_main
from src.tune import main as tune_main
from src.visualize import visualize as visualize_main


_PIPELINES = {
    "train": train_main,
    "evaluate": evaluate_main,
    "tune": tune_main,
    "visualize": visualize_main,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="MNIST digit recognition pipeline runner")
    parser.add_argument("--config", default="config.yaml", help="Path to config YAML file")
    parser.add_argument(
        "--pipeline",
        choices=["train", "evaluate", "infer", "tune", "visualize"],
        help="Override the pipeline key in config.yaml",
    )
    parser.add_argument("--image", help="(infer only) Path to a single image file")
    parser.add_argument("--dir", help="(infer only) Path to a directory of images")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    pipeline = args.pipeline or config.get("pipeline", "train")

    if pipeline == "infer":
        infer_main(config, image_path=args.image, dir_path=args.dir)
    elif pipeline in _PIPELINES:
        _PIPELINES[pipeline](config)
    else:
        raise ValueError(
            f"Unknown pipeline '{pipeline}'. Choose from: train, evaluate, infer, tune."
        )


if __name__ == "__main__":
    main()
