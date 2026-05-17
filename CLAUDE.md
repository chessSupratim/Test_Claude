# MNIST Handwritten Digit Recognition — Project Guide

## Project Overview
Dense neural network classifier for the MNIST dataset (10 classes: digits 0–9).
Built using **Python + TensorFlow**. Development follows a **spec-driven** process: SPEC.md is the source of truth for design decisions before any code is written.

## Development Pipeline
1. Read and understand SPEC.md before making any changes
2. Update SPEC.md when requirements changes; then update code to match it.
3. All pipeline (data loading, training-validation, inference and hyperparameter tuning, testing) & all activities must be controlled from a config file.
4. Document all parts of code. Give me a docstring in each code file with minimal example of how to use it.

## Tech Stack
- Python 3.11+
- TensorFlow 2.x (Keras functional or sequential API)
- NumPy, Matplotlib (visualization)
- PyYAML (config parsing)
- Virtual environment: `my_env/` (gitignored)

## Project Structure (planned)
```
MNIST_claude/
├── CLAUDE.md           # this file
├── SPEC.md             # specification (source of truth)
├── config.yaml         # all runtime hyperparameters and paths
├── src/
│   ├── data_loader.py  # data loading pipeline
│   ├── model.py        # model definition
│   ├── train.py        # training + validation pipeline
│   ├── infer.py        # inference pipeline
│   ├── evaluate.py     # evaluation pipeline (test accuracy + confusion matrix)
│   └── tune.py         # hyperparameter tuning pipeline
├── models/             # Saved model checkpoints
├── experiment_logs/    # Training logs / TensorBoard, tuning results
├── tests/
│   ├── test_data_loader.py
│   ├── test_trainer.py
│   ├── test_predictor.py
│   └── test_hparam_tuner.py
└── main.py             # Entry point — selects pipeline via config
└── notebooks/          # exploratory notebooks (optional)
```

## Configuration
All pipelines are controlled via `config.yaml`. No hardcoded hyperparameters in source files. Config keys are documented in SPEC.md.

## Pipelines
| Pipeline | Entry point | Description |
|---|---|---|
| Data loading | `src/data_loader.py` | Download, preprocess, split MNIST |
| Training/validation | `src/train.py` | Train model, log metrics, save checkpoints |
| Inference | `src/infer.py` | Load saved model, predict on new images |
| Evaluation | `src/evaluate.py` | Test accuracy, loss, and confusion matrix on held-out set |
| Hyperparameter tuning | `src/tune.py` | Grid/random search over config parameters |

## Development Workflow
1. Update SPEC.md first — no code without a spec entry.
2. Implement to match the spec exactly.
3. Validate against acceptance criteria in SPEC.md before marking done.

## Commands
```bash
# Activate environment
source my_env/Scripts/activate

# Run training
python src/train.py --config config.yaml

# Run inference
python src/infer.py --config config.yaml --image path/to/image.png

# Run evaluation on test set
python src/evaluate.py --config config.yaml

# Run hyperparameter tuning
python src/tune.py --config config.yaml
```
> **Version:** 2.0