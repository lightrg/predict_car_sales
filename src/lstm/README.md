# LSTM-SARIMA Hybrid Model

## Main Idea
This folder contains the implementation of the Hybrid SARIMA + LSTM model. 
The core idea is to combine the linear forecasting capabilities of the statistical SARIMA model with the non-linear pattern recognition strengths of Long Short-Term Memory (LSTM) neural networks. 
SARIMA is first fitted to the stationary time series data to extract the linear trends and seasonalities. The residuals (errors) from the SARIMA model are then used to train the LSTM network. The final prediction is the sum of the SARIMA prediction and the LSTM residual prediction, which is then inversely transformed back to the original scale.

## Files
- `config.py`: Contains hyperparameters for SARIMA, LSTM, file paths, and W&B settings.
- `train.py`: Data loading, walk-forward validation, training the hybrid model, and logging metrics.
- `test.py`: Evaluates the best trained model on the unseen test dataset.
- `predict.py`: Generates future forecasts for a specified number of months.
- `app.py`, `app1.py`, `app2.py`, `app3.py`: Streamlit web applications to visualize and interact with the model forecasting in real-time.
- `sh/`: Shell scripts to easily execute the Python scripts.

## How to Run
Navigate to this directory or use the provided shell scripts in the `sh/` folder:
- **Train:** `bash sh/run_train.sh`
- **Test:** `bash sh/run_test.sh`
- **Predict:** `bash sh/run_predict.sh`
- **Run Web App:** `streamlit run app1.py`
