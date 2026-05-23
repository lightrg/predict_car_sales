# test.py
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from tensorflow.keras.losses import MeanSquaredError
import seaborn as sns
import math
import wandb
from config import Config, set_seed
from train import LSTMForecaster

# Thiết lập seed
set_seed()

# --------------------------
# 1. ĐỌC DỮ LIỆU ĐÃ XỬ LÝ
# --------------------------

def load_processed_data():
    """Đọc dữ liệu đã được xử lý"""
    train = pd.read_csv(f'{Config.DATA_DIR}/train.csv', index_col='observation_date', parse_dates=True)
    valid = pd.read_csv(f'{Config.DATA_DIR}/validation.csv', index_col='observation_date', parse_dates=True)
    test = pd.read_csv(f'{Config.DATA_DIR}/test.csv', index_col='observation_date', parse_dates=True)
    
    # Đọc bậc sai phân
    with open(f'{Config.DATA_DIR}/diff_order.txt', 'r') as f:
        diff_order = int(f.read())
    
    return train, valid, test, diff_order

# --------------------------
# 2. TEST PIPELINE
# --------------------------

def test_pipeline():
    """Chạy toàn bộ quy trình kiểm tra trên tập test"""
    print("="*50)
    print("BẮT ĐẦU QUY TRÌNH KIỂM TRA TRÊN TẬP TEST")
    print("="*50)
    
    # Tạo thư mục kết quả
    
    # Khởi tạo W&B
    wandb.init(project=Config.WANDB_PROJECT_TEST, entity=Config.WANDB_ENTITY, job_type="test")
    
    # Đọc dữ liệu
    train, valid, test, diff_order = load_processed_data()
    
    # Nạp mô hình
    model_path = f'{Config.CHECKPOINT_DIR}/lstm_best_model.h5'
    model = load_model(model_path, custom_objects={'mse': MeanSquaredError()})
    
    # Tạo forecaster
    forecaster = LSTMForecaster()
    forecaster.model = model
    forecaster.diff_order = diff_order
    
    # Nạp scaler từ tập train
    train_stationary = train['stationary'].values.reshape(-1, 1)
    forecaster.scaler = MinMaxScaler(feature_range=(0, 1))
    forecaster.scaler.fit(train_stationary)
    
    # Dự báo trên test set
    test_predictions = []
    history = pd.concat([train, valid])
    results = []
    
    for i in range(len(test)):
        # Dự báo
        stationary_pred = forecaster.forecast(history)
        last_obs = history['original'].iloc[-diff_order:].values if diff_order > 0 else []
        final_pred = forecaster.inverse_difference(last_obs, stationary_pred)
        actual_value = test['original'].iloc[i]
        error = actual_value - final_pred
        
        test_predictions.append(final_pred)
        results.append({
            'date': test.index[i],
            'actual': actual_value,
            'predicted': final_pred,
            'error': error,
            'abs_error': abs(error)
        })
        
        # Log từng bước dự báo
        wandb.log({
            "test_step": i + 1,
            "test_actual": actual_value,
            "test_predicted": final_pred,
            "test_error": error
        })
        
        # Cập nhật lịch sử
        new_row = test.iloc[[i]]
        history = pd.concat([history, new_row])
    
    # Chuyển kết quả thành DataFrame
    test_results_df = pd.DataFrame(results)
    test_results_df.set_index('date', inplace=True)
    test_results_df.to_csv(Config.DIRS['data'] / 'test_predictions_details.csv')
    
    # Tính toán metrics
    actual_values = test_results_df['actual']
    predicted_values = test_results_df['predicted']
    
    test_metrics = {
        'test_mse': mean_squared_error(actual_values, predicted_values),
        'test_mae': mean_absolute_error(actual_values, predicted_values),
        'test_rmse': np.sqrt(mean_squared_error(actual_values, predicted_values)),
        'test_r2': r2_score(actual_values, predicted_values),
        'test_mean_abs_error': test_results_df['abs_error'].mean()
    }
    
    wandb.log(test_metrics)
    
    # Trực quan hóa kết quả
    plt.figure(figsize=(14, 8))
    plt.plot(history.index[:-len(test)], history['original'][:-len(test)], 'b-', label='Train + Validation')
    plt.plot(test.index, test['original'], 'g-', label='Test Actual')
    plt.plot(test.index, test_predictions, 'r--', label='Test Predicted')
    plt.title('Dự báo vs Thực tế trên Tập Test')
    plt.xlabel('Thời gian')
    plt.ylabel('Giá trị')
    plt.legend()
    plt.grid(True)
    wandb.log({"test_forecast": wandb.Image(plt)})
    plt.close()
    
    # Kết thúc W&B
    wandb.finish()
    
    print("HOÀN THÀNH KIỂM TRA TRÊN TẬP TEST!")
    return test_metrics

# Chạy test pipeline
if __name__ == "__main__":
    test_metrics = test_pipeline()
    
    # In kết quả metrics
    print("\nKẾT QUẢ ĐÁNH GIÁ TRÊN TẬP TEST:")
    for metric, value in test_metrics.items():
        print(f"{metric.upper()}: {value:.4f}")