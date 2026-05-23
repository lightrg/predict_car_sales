# Source Code Directory (`src/`)

The `src/` directory contains the production-ready Python modules refactored from the exploratory Jupyter notebooks. The code here is highly modular, separating Configuration, Training, Evaluation, and Prediction logic into distinct scripts.

## 1. Centralized Path Management (`config/`)

Path-related bugs are common when moving machine learning projects between environments. This is completely resolved by `src/config/paths.py`.
- **Function**: Uses Python's `pathlib` to dynamically resolve the project's root directory.
- It acts as the central hub for routing:
  - Input reading (always points to `data/`)
  - Weight saving (always points to `checkpoints/`)
  - Output logging (always points to `results/`)
- *Every script in the `src/` folder imports `paths.py` instead of relying on hardcoded strings.*

## 2. Model Modules

There are three primary model directories: `lstm/`, `transformer/`, and `lstm_baseline/`. Each follows the exact same internal file structure for consistency.

### Internal File Structure (Inside every model folder)

- **`config.py`**
  - **Function**: The control panel for the model.
  - Defines hyperparameters (learning rate, epochs, batch size, lookback window).
  - Defines fixed random seeds to ensure reproducibility.
  - Registers the specific output directories using `paths.py`.

- **`train.py`**
  - **Function**: Executes the model training pipeline.
  - Instantiates the model class (e.g., `HybridForecaster`).
  - Implements **Walk-forward Validation**, refitting the linear SARIMA component at designated intervals.
  - Trains the Deep Learning component on the residuals, tracking loss curves via Weights & Biases (W&B).
  - Saves the best weights (lowest validation loss) as a `.h5` file to `checkpoints/`.

- **`test.py`**
  - **Function**: Evaluates the model on the unseen test set.
  - Loads the `.h5` weights from `checkpoints/`.
  - Applies the model to `data/test.csv`.
  - Calculates final metrics (RMSE, MAE, R²) and generates performance visualizations.
  - Saves all plots and `.txt` reports into `results/models/<model_name>/`.

- **`predict.py`**
  - **Function**: Generates future forecasts.
  - Takes the fully trained model and projects predictions into the future (e.g., forecasting the next 6 months where no actual data exists).
  - Saves the forecast table to `future_forecast.csv`.

- **`app.py`** *(Included in some models)*
  - **Function**: A lightweight web interface (using Gradio or Streamlit) allowing users to interact with the trained model visually.

- **`sh/` (Shell Scripts)**
  - **Function**: Automation shortcuts.
  - Instead of typing `python src/lstm/train.py`, you simply run `sh src/lstm/sh/run_train.sh`.

## 3. The 3 Forecasting Architectures

1. **`lstm/` (Hybrid SARIMA + Stacked LSTM)**: 
   - The primary hybrid model. SARIMA models the linear trend, and a Stacked LSTM with Dropout models the remaining non-linear residuals.
2. **`transformer/` (Hybrid SARIMA + Transformer)**: 
   - An advanced hybrid replacing the LSTM with a Multi-Head Self-Attention Transformer. It focuses on identifying irregular shocks in the CPI residuals.
3. **`lstm_baseline/` (Pure LSTM)**: 
   - The empirical benchmark. It completely bypasses SARIMA and models the differenced stationary CPI data directly. Used to prove the performance gain of the hybrid approach.
