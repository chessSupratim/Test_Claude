# SPEC.md — MNIST Digit Recognition Dense Neural Network

> **Status:** Draft  
> **Last updated:** 2026-05-17
> **Version:** 1.0

---

## 1. Problem Statement

Classify 28×28 grayscale images of handwritten digits into one of 10 classes (0–9) using a dense (fully-connected) neural network. No convolutions.

**Dataset:** MNIST (60,000 train / 10,000 test images), loaded via `tf.keras.datasets.mnist`.

---

## 2. Acceptance Criteria

- [ ] Acceptance Criteria - Test accuracy > 97% by epoch 5
- [ ] Training loss printed every 100 batches
- [ ] pytest tests/test_model.py passes (input/output shapes, forward pass)
- [ ] All hyperparameters configurable via `config.yaml` without code changes
- [ ] Training produces a saved model loadable by the inference pipeline
- [ ] Hyperparameter tuning runs grid or random search and logs results
- [ ] Testing

---

## 3. Config File Specification (`config.yaml`)

```yaml
# --- Data ---
data:
  validation_split: 0.1       # fraction of training data used for validation
  normalize: true             # scale pixel values to [0, 1]
  flatten: true               # flatten 28x28 to 784

# --- Model ---
model:
  hidden_layers: [512, 256]   # list of units per hidden layer
  activation: relu
  dropout_rate: 0.2
  output_activation: softmax
  num_classes: 10

# --- Training ---
training:
  epochs: 20
  batch_size: 128
  learning_rate: 0.001
  optimizer: adam             # adam | sgd | rmsprop
  loss: sparse_categorical_crossentropy
  early_stopping_patience: 5
  checkpoint_dir: experiments/checkpoints/
  log_dir: experiments/logs/

# --- Inference ---
inference:
  model_path: experiments/checkpoints/best_model.keras
  output_dir: experiments/predictions/

# --- Hyperparameter Tuning ---
tuning:
  strategy: grid              # grid | random
  num_trials: 20              # used for random search
  search_space:
    learning_rate: [0.01, 0.001, 0.0001]
    batch_size: [64, 128, 256]
    hidden_layers:
      - [256]
      - [512, 256]
      - [512, 256, 128]
    dropout_rate: [0.1, 0.2, 0.3]
  results_path: experiment_logs/tuning_results.csv
```

---

## 4. Data Loading Pipeline

**File:** `src/data_loader.py`

### 4.1 Responsibilities
- Load MNIST via Keras datasets API
- Normalize pixel values if `data.normalize = true`
- Flatten images if `data.flatten = true`
- Split training set into train/validation using `data.validation_split`
- Return `(x_train, y_train), (x_val, y_val), (x_test, y_test)` as NumPy arrays

### 4.2 Interface
```python
def load_data(config: dict) -> tuple:
    """Returns (x_train, y_train), (x_val, y_val), (x_test, y_test)."""
    ...
```

### 4.3 Constraints
- No data augmentation (dense network, not CNN)
- Labels remain as integers (sparse categorical loss)

---

## 5. Model Definition

**File:** `src/model.py`

### 5.1 Architecture
- Input: flattened 784-dim vector
- Hidden layers: configurable list from `model.hidden_layers`
- Each hidden layer: Dense → BatchNorm (optional) → Activation → Dropout
- Output: Dense(10, activation=softmax)

### 5.2 Interface
```python
def build_model(config: dict) -> tf.keras.Model:
    """Builds and returns an uncompiled Keras model."""
    ...
```

---

## 6. Training & Validation Pipeline

**File:** `src/train.py`

### 6.1 Responsibilities
- Load config, load data, build model
- Compile model with optimizer and loss from config
- Train with callbacks: ModelCheckpoint, EarlyStopping, TensorBoard
- Save best model to `training.checkpoint_dir`
- Print final train/val accuracy and loss

### 6.2 Callbacks
| Callback | Behavior |
|---|---|
| ModelCheckpoint | Save best model by val_accuracy |
| EarlyStopping | Stop if val_loss doesn't improve for `patience` epochs |
| TensorBoard | Write logs to `training.log_dir` |

### 6.3 CLI
```
python src/train.py --config config.yaml
```

---

## 7. Inference Pipeline

**File:** `src/infer.py`

### 7.1 Responsibilities
- Load saved model from `inference.model_path`
- Accept a single image path or a directory of images
- Preprocess each image identically to training (normalize, flatten)
- Output predicted class and confidence score
- Optionally save results to `inference.output_dir`

### 7.2 CLI
```
python src/infer.py --config config.yaml --image <path>
python src/infer.py --config config.yaml --dir <directory>
```

### 7.3 Output Format
```
image.png → predicted: 7  (confidence: 99.2%)
```

---

## 8. Hyperparameter Tuning Pipeline

**File:** `src/tune.py`

### 8.1 Responsibilities
- Read `tuning.search_space` from config
- Run grid or random search over the space
- For each trial: build model, train, record val_accuracy
- Save all trial results to `tuning.results_path` (CSV)
- Report best trial config at end

### 8.2 Trial Isolation
Each trial trains from scratch with a fresh model and fresh data split.

### 8.3 CSV Schema
```
trial_id, learning_rate, batch_size, hidden_layers, dropout_rate, val_accuracy, epochs_run
```

### 8.4 CLI
```
python src/tune.py --config config.yaml
```

---

## 9. Open Questions

- [ ] Add BatchNormalization to hidden layers? (decide before implementing model.py) Yes to do this
- [ ] Support for Keras Tuner as an alternative tuning backend? Not required
- [ ] Export predictions as JSON in addition to stdout? Not required

---

## 10. Out of Scope

- Convolutional layers
- Data augmentation
- Deployment / serving
- Multi-GPU training
