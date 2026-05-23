# Notebooks & Experiments

This directory serves as the "Laboratory" of the project. All data analysis, exploratory research, and model experimentation (including models that were ultimately not used in production) are conducted and recorded here. 

This exploratory work provides the scientific foundation for the robust production code found in the `src/` directory. The data flows sequentially through notebooks 01 to 03.

## Execution Order & Purpose

### Step 1: Data Preparation (`01_data_preparation.ipynb`)
- **Input**: `data/raw/CUSR0000SETA02.csv` (Original CPI data from FRED).
- **Purpose**:
  1. **Data Cleaning**: Handle date formats and missing values.
  2. **Exploratory Data Analysis (EDA)**: Visualize long-term trends, seasonality, and noise.
  3. **Stationarity Testing**: Run the Augmented Dickey-Fuller (ADF) test to prove the initial CPI series is non-stationary. Apply 1st-order differencing and prove the resulting series is stationary.
  4. **Data Splitting**: Split the chronological timeline into three non-overlapping sets: Train (pre-2023), Validation (2023), and Test (2024).
- **Output**: Exports the cleaned and stationary `.csv` files into the `data/` directory so subsequent notebooks and `src/` modules can reuse them without recalculating.

### Step 2: Broad Experimentation (`02_modeling_classical_dl.ipynb`)
- **Input**: The `.csv` splits (train/validation) generated in Step 1.
- **Purpose**:
  - Evaluate a wide variety of algorithms to select the optimal architectures.
  - Apply additional preprocessing techniques (like `MinMaxScaler` and `RobustScaler`) to the differenced data.
  - **Models Explored**: 
    - *Classical ML*: Random Forest, XGBoost, SVR, Gradient Boosting, Linear Regression (applied to SARIMA residuals).
    - *Deep Learning*: N-BEATS, CNN-LSTM, Stacked LSTM, Transformer.
  - *Note*: All evaluations in this notebook are calculated strictly on the **Validation set**. The Test set remains untouched.
- **Output**: Validation metrics are extracted and saved to `results/models/notebook_experiments/`. This notebook concludes that the SARIMA+LSTM and SARIMA+Transformer hybrids are the superior models.

### Step 3: Final Evaluation (`03_test_evaluation.ipynb`)
- **Input**: The best-performing models from Step 2 and the unseen `test.csv` dataset.
- **Purpose**:
  - Conduct the Final Evaluation.
  - Compare the generalization capabilities of the top models on future, unseen data.
  - Apply inverse transformations (Inverse Scaling & Inverse Differencing) to convert the predictions from the scaled difference space back to the actual CPI value space.
- **Output**: Final Test set metrics (RMSE, R², MAE) which are reported in the project's main `README.md`.

---

> [!NOTE] 
> **Transition to Production**
> After completing this notebook workflow, the successful model architectures (LSTM, Transformer) were refactored into Object-Oriented Python classes and moved to the `src/` directory for automated execution, centralized configuration, and professional logging.
