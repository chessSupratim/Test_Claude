# PLAN.md — MNIST Implementation Plan

> **Status:** Decisions resolved — awaiting final approval to begin coding  
> **Based on:** SPEC.md v2.0, CLAUDE.md v2.0  
> **Date:** 2026-05-17

---

## Implementation Order

Files are built in dependency order: config → data → model → train → evaluate → infer → tune → tests → main.

| Step | File(s) | Depends on |
|---|---|---|
| 1 | Directory scaffold + `config.yaml` | — |
| 2 | `src/data_loader.py` | config.yaml |
| 3 | `src/model.py` | config.yaml |
| 4 | `src/train.py` | data_loader, model |
| 5 | `src/evaluate.py` | data_loader, model |
| 6 | `src/infer.py` | model |
| 7 | `src/tune.py` | data_loader, model, train |
| 8 | `tests/` (all 4 files) | all src/ |
| 9 | `main.py` | all pipelines |

---

## Step-by-Step Plan

### Step 1 — Directory scaffold + `config.yaml`

Create all directories (empty, with `.gitkeep`):
```
src/
models/checkpoints/
experiment_logs/logs/
experiment_logs/predictions/
tests/
notebooks/
```

Write `config.yaml` with every key from SPEC.md Section 3, **plus one new key**:
```yaml
pipeline: train   # train | evaluate | infer | tune
```
This is required for `main.py` to know which pipeline to run (see Risk R5 below).

---

### Step 2 — `src/data_loader.py`

**Module docstring** with minimal usage example (per CLAUDE.md rule 4).

Logic:
1. Call `tf.keras.datasets.mnist.load_data()` → `(x_train, y_train), (x_test, y_test)`
2. If `data.normalize`: divide pixel values by 255.0 (cast to float32)
3. If `data.flatten`: reshape `(N, 28, 28)` → `(N, 784)`
4. Split training set: shuffle with fixed seed, then take last `validation_split` fraction as val
5. Return `(x_train, y_train), (x_val, y_val), (x_test, y_test)`

Public interface:
```python
def load_data(config: dict) -> tuple[tuple, tuple, tuple]
```

---

### Step 3 — `src/model.py`

**Module docstring** with minimal usage example.

Logic — build Keras Sequential model from config:
```
Input(784)
for units in config['model']['hidden_layers']:
    Dense(units)
    BatchNormalization()
    Activation(config['model']['activation'])
    Dropout(config['model']['dropout_rate'])
Dense(config['model']['num_classes'], activation=config['model']['output_activation'])
```

Public interface:
```python
def build_model(config: dict) -> tf.keras.Model  # uncompiled
```

---

### Step 4 — `src/train.py`

**Module docstring** with minimal usage example.

Logic:
1. Load config → load data → build model → compile
2. Compile: optimizer from config, loss from config, metrics=['accuracy']
3. Callbacks:
   - `ModelCheckpoint(checkpoint_dir/best_model.keras, monitor='val_accuracy', save_best_only=True)`
   - `EarlyStopping(monitor='val_loss', patience=early_stopping_patience, restore_best_weights=True)`
   - `TensorBoard(log_dir=log_dir)`
   - **Custom `BatchLossLogger`** — prints training loss every 100 batches (acceptance criterion 2; standard Keras only logs per epoch)
4. Call `model.fit()`
5. Print final train/val accuracy and loss

CLI: `python src/train.py --config config.yaml`

---

### Step 5 — `src/evaluate.py`

**Module docstring** with minimal usage example.

Logic:
1. Load config → load data (only `x_test, y_test` used) → load saved model
2. `model.evaluate(x_test, y_test)` → print test accuracy and loss
3. `model.predict(x_test)` → argmax → compute confusion matrix using numpy
4. Print confusion matrix as formatted table to stdout
5. Save confusion matrix as PNG to `experiment_logs/` using matplotlib

CLI: `python src/evaluate.py --config config.yaml`

---

### Step 6 — `src/infer.py`

**Module docstring** with minimal usage example.

Logic:
1. Load config → load saved model
2. Accept `--image <path>` (single) or `--dir <directory>` (batch)
3. For each image:
   - Load with PIL/matplotlib → convert to grayscale → resize to 28×28
   - Normalize and flatten to match training preprocessing
   - Run `model.predict()` → argmax and max confidence
   - Print: `image.png → predicted: 7  (confidence: 99.2%)`
4. Optionally write results to `inference.output_dir`

CLI:
```
python src/infer.py --config config.yaml --image <path>
python src/infer.py --config config.yaml --dir <directory>
```

---

### Step 7 — `src/tune.py`

**Module docstring** with minimal usage example.

Logic:
1. Load config → load data once (reused across trials)
2. Build search space from `tuning.search_space`
3. **Grid search**: cartesian product of all lists → iterate all combos
4. **Random search**: randomly sample `num_trials` combos from the cartesian product
5. For each trial:
   - Override config dict with trial hyperparams
   - Build fresh model → compile → fit (short run; uses same epochs as training config)
   - Record `val_accuracy` at best epoch
   - Append row to CSV
6. Print best trial config at end

CSV columns: `trial_id, learning_rate, batch_size, hidden_layers, dropout_rate, val_accuracy, epochs_run`

CLI: `python src/tune.py --config config.yaml`

---

### Step 8 — `tests/`

Four test files, each with `pytest` fixtures that load a minimal config dict (no file I/O):

| File | What it tests |
|---|---|
| `tests/test_data_loader.py` | Output shapes, dtype, value range [0,1], split sizes |
| `tests/test_model.py` | Output shape (batch, 10), forward pass, layer count, BatchNorm present |
| `tests/test_trainer.py` | Model compiles without error, fit runs 1 epoch on tiny data |
| `tests/test_hparam_tuner.py` | Grid expansion correct, CSV written, best trial reported |

---

### Step 9 — `main.py`

Reads `config['pipeline']` and dispatches:
```python
{'train': train_main, 'evaluate': evaluate_main,
 'infer': infer_main, 'tune': tune_main}[pipeline](config)
```

Each pipeline module exposes a `main(config)` function in addition to its CLI entry point.

---

## Risks & Ambiguities

### R1 — BatchNorm position (confirmed in spec, but worth noting)
**Spec says:** Dense → BatchNorm → Activation → Dropout.  
**Risk:** Some practitioners place BN *after* activation. The spec is explicit (before activation = original paper order). I will follow the spec exactly. Flag if you prefer after-activation order.

### R2 — "97% accuracy by epoch 5" ✅ RESOLVED
**Decision:** Soft target. The acceptance criterion is treated as a goal, not a hard gate. Training will run for up to `epochs` (default 20) with early stopping; 97% by epoch 5 is aspirational.

### R3 — BatchNorm before activation ✅ RESOLVED
**Decision:** Confirmed. Layer order is Dense → BatchNormalization → Activation → Dropout (original paper order, as written in SPEC.md §5.1).

### R3b — "Print loss every 100 batches" requires a custom callback
Standard Keras `model.fit()` only logs per epoch. A `BatchLossLogger(Callback)` class will be written inside `train.py`.

### R4 — `sklearn` for confusion matrix ✅ RESOLVED
**Decision:** Add `scikit-learn` to `requirements.txt`. Use `sklearn.metrics.confusion_matrix` in `evaluate.py`.

### R5 — `pipeline` config key ✅ RESOLVED
**Decision:** Add `pipeline: train` to `config.yaml` and SPEC.md §3. `main.py` dispatches on this key.

### R6 — `Pillow` for `infer.py` image preprocessing ✅ RESOLVED
**Decision:** Add `Pillow` to `requirements.txt`. Preprocessing: convert to grayscale → resize to 28×28 → normalize → flatten. Auto-invert if mean pixel > 0.5 (white-on-black → black-on-white for MNIST convention).

### R7 — Test file naming mismatch
CLAUDE.md lists `test_trainer.py` and `test_predictor.py`; SPEC.md acceptance criteria mention `tests/test_model.py`. I propose:
```
tests/test_data_loader.py
tests/test_model.py        ← covers model shape + forward pass (matches SPEC)
tests/test_trainer.py      ← covers training loop
tests/test_predictor.py    ← covers inference
tests/test_hparam_tuner.py ← covers tuning
```

### R8 — `max_epochs_per_trial` for tuning ✅ RESOLVED
**Decision:** Add `tuning.max_epochs_per_trial: 5` to `config.yaml` and SPEC.md §3. Each tuning trial is capped at this value regardless of `training.epochs`.

### R9 — `Pillow` added to `requirements.txt` ✅ RESOLVED
See R6.

---

## Required SPEC.md / config.yaml updates before coding ✅ ALL RESOLVED

| # | Change | Status |
|---|---|---|
| 1 | Add `pipeline: train` to config.yaml + SPEC.md §3 | ✅ |
| 2 | Add `tuning.max_epochs_per_trial: 5` to config.yaml + SPEC.md §3, §8 | ✅ |
| 3 | "97% by epoch 5" is a soft target | ✅ |
| 4 | Add `scikit-learn` to requirements.txt | ✅ |
| 5 | Add `Pillow` to requirements.txt | ✅ |

---

## Files to be created (complete list)

```
config.yaml
main.py
src/__init__.py
src/data_loader.py
src/model.py
src/train.py
src/evaluate.py
src/infer.py
src/tune.py
tests/__init__.py
tests/test_data_loader.py
tests/test_model.py
tests/test_trainer.py
tests/test_predictor.py
tests/test_hparam_tuner.py
models/checkpoints/.gitkeep
experiment_logs/logs/.gitkeep
experiment_logs/predictions/.gitkeep
```

---

## What is NOT in this plan (out of scope per SPEC.md §11)

- CNN / convolutional layers
- Data augmentation
- Deployment or serving
- Multi-GPU training
- Keras Tuner integration
- JSON output from inference
