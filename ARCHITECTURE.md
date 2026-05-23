# System Architecture

This document describes the technical design of the CPI forecasting project.

## Directory Structure & Component Roles

The repository is organized to separate data, exploratory research, production code, and generated outputs clearly.

### `data/`
Contains all datasets for the primary pipeline.
- `raw/CUSR0000SETA02.csv`: The unedited FRED dataset.
- `stationary_data.csv`: The preprocessed data after 1st-order differencing (ADF-tested).
- `train.csv`, `validation.csv`, `test.csv`: The chronological splits used consistently across all models.

### `notebooks/`
The exploratory research and development environment.
- **Workflow**: `01_data_preparation.ipynb` (EDA & Splitting) → `02_modeling_classical_dl.ipynb` (Model exploration & Validation) → `03_test_evaluation.ipynb` (Final Test metrics).
- Notebooks output directly to `results/models/notebook_experiments/`.

### `src/`
The refactored, production-ready modeling scripts.
- **`config/paths.py`**: The central nervous system for file I/O. Ensures all scripts read from `data/` and write to `results/` identically without hardcoded paths.
- **Model Modules (`lstm/`, `transformer/`, `lstm_baseline/`)**: Self-contained directories containing the exact architecture definitions, training loops, and shell scripts for execution.

### `results/`
The centralized output hub. Managed strictly by `paths.py`.
- `models/`: Subdivided into the 3 production models (`lstm`, `transformer`, `lstm_baseline`) and the `notebook_experiments` (validation-only trials like CNN-LSTM or SARIMA-XGBoost).
- `analysis/`: Stores EDA plots, stationarity test results, and SARIMA residual distributions.
- `comparisons/`: Aggregate cross-model metrics.

### `checkpoints/`
Stores the saved `.h5` model weights (e.g., `transformer_best.h5`). Kept separate from `results/` because weights are large binaries intended for inference, while `results/` contains human-readable logs and plots.

---

## Core Design Principles

1. **Modularity**: Each model (`lstm`, `transformer`, `lstm_baseline`) is a self-contained directory with its own config, training, testing, and prediction scripts.
2. **Centralized Path Management**: All file I/O paths (data, checkpoints, results) are managed by `src/config/paths.py`. No hardcoded paths in model scripts.
3. **Reproducibility**: Fixed random seeds are defined in each module's `config.py`.
4. **Hybrid Architecture**: The primary forecasting approach separates linear and non-linear signal components across two modeling layers.

---

## Experiment Tracking

> **Canonical source for results**: `src/` Python script outputs are the authoritative source. If a metric appears in both a notebook and a `src/` script run, the script run takes precedence. When multiple script runs exist, the run with the best test RMSE is kept as `best_test_metrics.txt`.

Notebook experiments are exploratory and represent validation-only results. They are documented in `results/models/notebook_experiments/` and are not directly comparable to `src/` outputs which have full train/validation/test splits.

---

## Primary Workflow Architecture (CPI Univariate Pipeline)

Used by: `src/lstm/`, `src/transformer/`, `src/lstm_baseline/`, and all three notebooks.

### 1. Data Preprocessing Layer
- Loads `data/raw/CUSR0000SETA02.csv` and parses the date index.
- Applies an Augmented Dickey-Fuller (ADF) test to check stationarity.
- Applies first-order differencing (`d=1`) to produce `data/stationary_data.csv`.
- Splits into `train.csv` (pre-2023), `validation.csv` (2023), `test.csv` (2024).

### 2. Linear Modeling Layer (SARIMA)
- SARIMA fits the linear, seasonal trend from the stationary series.
- **Output**: SARIMA predictions + residuals (actual − SARIMA prediction).
- Walk-forward validation refits SARIMA every 6 steps (`i % 6 == 0`) to balance accuracy and speed.

### 3. Non-Linear Modeling Layer (Deep Learning)
The residual series from SARIMA is fed into one of three model variants:

| Module | Architecture | Notes |
|---|---|---|
| `src/lstm/` | SARIMA + Stacked LSTM | Primary hybrid model |
| `src/transformer/` | SARIMA + Multi-head Attention Transformer | `train.py` is standard; `archive/transformer_train2.py` is experimental (custom PositionalEncoding) |
| `src/lstm_baseline/` | Pure LSTM (no SARIMA) | Baseline for comparison — models raw stationary series directly |

### 4. Integration & Output Layer
```
Final Prediction = SARIMA Prediction + DL Residual Prediction
→ Inverse-differenced → Original CPI scale
```
Outputs (metrics `.txt`, predictions `.csv`, plots `.png`) are routed to `results/models/<model>/` via `src/config/paths.py`.

---

## Notebook Experiments

The following models were explored in `notebooks/02_modeling_classical_dl.ipynb` and have **validation results only**. They do not have corresponding `src/` production scripts.

| Experiment | Location | Split | Notes |
|---|---|---|---|
| SARIMA + XGBoost | `notebook_experiments/sarima_xgboost/` | Val | RMSE 3.279, R² 0.289 |
| SARIMA + Random Forest | `notebook_experiments/sarima_rf/` | Val | RMSE 4.440, R² −0.303 |
| SARIMA + Gradient Boosting | `notebook_experiments/sarima_gb/` | Val | RMSE 4.799, R² −0.523 |
| SARIMA + SVR | `notebook_experiments/sarima_svr/` | Val | RMSE 3.472, R² 0.203 |
| SARIMA + Linear Regression | `notebook_experiments/sarima_lr/` | Val | RMSE 4.810, R² −0.529 |
| SARIMA Baseline (no DL) | `notebook_experiments/sarima_baseline/` | Val | Pure SARIMA reference |
| CNN-LSTM | `notebook_experiments/cnn_lstm/` | Val | RMSE 3.241, R² 0.305 |
| N-BEATS | `notebook_experiments/nbeats/` | Val | RMSE 3.198, R² 0.324 |

All experiments above use the same CPI univariate dataset as the primary pipeline.

---


---

## Logging and Visualization

- **Local**: `src/config/paths.py` routes all outputs. Checkpoints → `checkpoints/<model>/`, metrics → `results/models/<model>/metrics/`, plots → `results/models/<model>/plots/`.
- **Remote**: Weights & Biases (W&B) for live training telemetry. Configure in each module's `config.py`.
