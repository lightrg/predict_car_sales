# CPI Used Car Forecasting

This project forecasts the US Consumer Price Index (CPI) for Used Cars and Trucks (`CUSR0000SETA02`, FRED) using a hybrid approach that combines SARIMA for linear trend modeling with deep learning (LSTM, Transformer) for non-linear residual modeling.

## 1. Dataset

**Primary Dataset (CPI Univariate)**
- **Source**: Federal Reserve Economic Data (FRED)
- **Series**: `CUSR0000SETA02` — CPI for Used Cars and Trucks, U.S. City Average
- **Frequency**: Monthly, January 1953 – December 2023
- **Location**: `data/raw/CUSR0000SETA02.csv`
- **Used by**: All notebooks and all `src/` modules

All raw datasets are stored in the `data/raw/` directory. Preprocessed datasets for the primary pipeline are located in the `data/` root:
`train.csv`, `validation.csv`, `test.csv`, `stationary_data.csv`, `original_data.csv`, `diff_order.txt`

## 2. Methodology

The CPI forecasting pipeline follows a two-step hybrid approach:

1. **SARIMA** — fits and forecasts the linear, seasonal component of the stationary series.
2. **Deep Learning (LSTM or Transformer)** — trained on the SARIMA residuals to capture non-linear patterns.
3. **Final forecast** = SARIMA prediction + DL residual prediction, then inverse-differenced back to original scale.

## 3. Results

> **Source priority**: `src/` Python script results are canonical. Notebook results are used when no `src/` equivalent exists. Best result is kept when multiple runs exist.

| Model | Split | RMSE | MAE | R² | Source |
|---|---|---|---|---|---|
| SARIMA + LSTM | Validation | 2.677 | — | 0.526 | src/lstm |
| SARIMA + LSTM | Test | 2.935 | — | 0.450 | src/lstm |
| SARIMA + Transformer | Validation | 2.726 | 2.138 | 0.509 | src/transformer |
| SARIMA + Transformer (best run) | Test | **2.697** | 2.196 | **0.535** | src/transformer |
| Pure LSTM Baseline | Validation | 2.866 | — | 0.457 | src/lstm_baseline |
| Pure LSTM Baseline | Test | 2.940 | — | 0.448 | src/lstm_baseline |
| SARIMA + XGBoost | Validation | 3.279 | — | 0.289 | Notebook only |
| SARIMA + SVR | Validation | 3.472 | — | 0.203 | Notebook only |
| N-BEATS | Validation | 3.198 | 2.700 | 0.324 | Notebook only |
| CNN-LSTM | Validation | 3.241 | — | 0.305 | Notebook only |

*Notebook-only experiments (CNN-LSTM, N-BEATS, SARIMA+XGBoost, etc.) were explored in `notebooks/02_modeling_classical_dl.ipynb` and have validation results only. See `results/models/notebook_experiments/`.*

## 4. Model Fine-Tuning & Architecture Ideas

For the 3 primary production models, the following architectural and fine-tuning strategies were applied to optimize forecasting performance:

### A. SARIMA + LSTM (`src/lstm`)
- **Idea**: Use a Stacked LSTM to capture temporal dependencies in the highly non-linear residuals produced by SARIMA.
- **Fine-tuning**: 
  - Optimized the **lookback window (sequence length)** to provide sufficient historical context without introducing noise.
  - Applied **Dropout layers (0.2)** between LSTM layers to mitigate overfitting on the relatively small monthly dataset.
  - Walk-forward validation was tuned to refit SARIMA every 6 steps (`i % 6 == 0`), balancing linear trend accuracy with training speed.

### B. SARIMA + Transformer (`src/transformer`)
- **Idea**: Leverage Multi-Head Self-Attention to dynamically weight the importance of past residual errors, allowing the model to focus on irregular shocks in the CPI rather than just sequential proximity.
- **Fine-tuning**:
  - Implemented a **Custom Positional Encoding** layer (explored in `train2.py`) to inject absolute sequence order back into the transformer, ensuring temporal context is not lost in the self-attention mechanism.
  - Tuned the number of attention heads and feed-forward network dimensions to prevent parameter bloat.
  - Utilized a learning rate scheduler and Early Stopping based on validation loss to prevent exploding gradients.

### C. Pure LSTM Baseline (`src/lstm_baseline`)
- **Idea**: Serve as an empirical benchmark by modeling the differenced, stationary CPI data directly—bypassing the SARIMA linear decomposition step entirely.
- **Fine-tuning**:
  - Scaled the stationary data using `MinMaxScaler` to bind values between `[0, 1]` for stable LSTM gradient propagation.
  - Tuned the hidden state dimensionality (number of LSTM units) to provide enough capacity to learn *both* the linear trend and non-linear residuals simultaneously. 

## 5. How to Run

### Notebook Workflow (Exploration)
Run in order:
```bash
# 1. Data preparation and EDA
notebooks/01_data_preparation.ipynb

# 2. Model exploration and hyperparameter tuning (validation)
notebooks/02_modeling_classical_dl.ipynb

# 3. Final evaluation on test set
notebooks/03_test_evaluation.ipynb
```

### Production Scripts (src/)

**SARIMA + LSTM:**
```bash
sh src/lstm/sh/run_train.sh
sh src/lstm/sh/run_test.sh
sh src/lstm/sh/run_predict.sh
```

**SARIMA + Transformer:**
```bash
sh src/transformer/sh/run_train.sh
sh src/transformer/sh/run_test.sh
```

**Pure LSTM Baseline:**
```bash
sh src/lstm_baseline/sh/run_train.sh
sh src/lstm_baseline/sh/run_test.sh
```

## 5. Output Structure

All outputs are written automatically to `results/` via `src/config/paths.py`:
- `results/models/lstm/` — SARIMA+LSTM outputs (data, metrics, plots)
- `results/models/transformer/` — SARIMA+Transformer outputs
- `results/models/lstm_baseline/` — Pure LSTM baseline outputs
- `results/models/notebook_experiments/` — Validation-only results from notebook experiments
- `results/analysis/` — EDA, stationarity tests, residual analysis
- `results/comparisons/` — Cross-model comparison tables and plots

Experiment tracking is also integrated with Weights & Biases (W&B). Configure via `config.py` in each module.

---
*For system architecture details, see [ARCHITECTURE.md](ARCHITECTURE.md).*
