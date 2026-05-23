# Pure LSTM Baseline Module

This module implements a **Pure LSTM** architecture without the SARIMA hybrid component. 

## Purpose
The `lstm_baseline` module serves as the primary deep learning baseline for the univariate CPI forecasting task. By running this module, you can compare its performance against the Hybrid `lstm` and `transformer` modules to empirically measure the performance gain achieved by combining SARIMA with deep learning.

## Usage
```bash
sh sh/run_train.sh
sh sh/run_test.sh
sh sh/run_predict.sh
```
