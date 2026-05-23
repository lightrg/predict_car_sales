# test.py
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from statsmodels.tsa.statespace.sarimax import SARIMAX
import seaborn as sns
import math
import wandb
from config import Config
from train import HybridForecaster, TransformerBlock, load_processed_data

# Import PositionalEncoding from train2 if it exists (for research models)
try:
    from train2 import PositionalEncoding
except ImportError:
    PositionalEncoding = None

# Thiết lập seed
set_seed()

# --------------------------
# 1. ĐỌC DỮ LIỆU ĐÃ XỬ LÝ
# --------------------------

def load_processed_data():
    """Đọc dữ liệu đã được xử lý và chia tập"""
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
    
    # Tạo thư mục kết quả nếu chưa tồn tại
    
    # Khởi tạo W&B
    wandb.init(project=Config.WANDB_PROJECT_TEST, entity=Config.WANDB_ENTITY, job_type="test")
    
    # Đọc dữ liệu
    train, valid, test, diff_order = load_processed_data()
    
    # Tạo forecaster và nạp mô hình
    forecaster = HybridForecaster()
    
    # Prepare custom objects
    custom_objs = {'TransformerBlock': TransformerBlock}
    if PositionalEncoding is not None:
        custom_objs['PositionalEncoding'] = PositionalEncoding
        
    forecaster.transformer_model = load_model(
        f'{Config.CHECKPOINT_DIR}/transformer_best.h5', 
        custom_objects=custom_objs
    )
    
    # Nạp SARIMA parameters từ tập train+validation
    full_train = pd.concat([train, valid])
    forecaster.sarima_model = SARIMAX(
        full_train['stationary'],
        order=Config.SARIMA_ORDER,
        seasonal_order=Config.SARIMA_SEASONAL_ORDER,
        enforce_stationarity=False
    )
    forecaster.sarima_results = forecaster.sarima_model.fit(disp=False)
    forecaster.diff_order = diff_order
    
    # Tính toán phần dư để huấn luyện scaler
    sarima_forecast = forecaster.sarima_results.predict(start=0, end=len(full_train)-1)
    residuals = full_train['stationary'] - sarima_forecast
    forecaster.scaler_residual = RobustScaler()
    forecaster.scaler_residual.fit(residuals.values.reshape(-1, 1))
    
    # Dự báo trên test set
    test_predictions = []
    history = full_train.copy()
    results = []
    
    for i in range(len(test)):
        # Cập nhật SARIMA định kỳ
        forecaster.sarima_model = SARIMAX(
            history['stationary'],
            order=Config.SARIMA_ORDER,
            seasonal_order=Config.SARIMA_SEASONAL_ORDER,
            enforce_stationarity=False
        )
        forecaster.sarima_results = forecaster.sarima_model.fit(disp=False)
        
        # Dự báo
        stationary_pred = forecaster.forecast(history)
        last_obs = history['original'].iloc[-diff_order:].values if diff_order > 0 else []
        final_pred = forecaster.inverse_difference(last_obs, stationary_pred)
        actual_value = test['original'].iloc[i]
        error = actual_value - final_pred
        
        # Lưu kết quả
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
        'test_mean_abs_error': test_results_df['abs_error'].mean(),
        'test_mape': np.mean(np.abs(test_results_df['error'] / test_results_df['actual']) * 100)
    }
    
    # Log test metrics
    wandb.log(test_metrics)
    
    # --------------------------
    # 3. TRỰC QUAN HÓA KẾT QUẢ
    # --------------------------
    
    # Tạo figure lớn
    plt.figure(figsize=(18, 12))
    
    # Biểu đồ 1: So sánh dự báo và thực tế
    plt.subplot(2, 2, 1)
    plt.plot(full_train.index, full_train['original'], 'b-', label='Train')
    plt.plot(test.index, test['original'], 'g-', label='Test Actual')
    plt.plot(test.index, test_predictions, 'r--', label='Test Predicted')
    plt.title('Dự báo vs Thực tế trên Tập Test')
    plt.xlabel('Thời gian')
    plt.ylabel('Giá trị')
    plt.legend()
    plt.grid(True)
    
    # Biểu đồ 2: Sai số theo thời gian
    plt.subplot(2, 2, 2)
    plt.bar(test_results_df.index, test_results_df['abs_error'], color='orange', alpha=0.7)
    plt.axhline(y=test_metrics['test_mean_abs_error'], color='r', linestyle='--', label='Sai số trung bình')
    plt.title('Sai số Tuyệt đối trên Tập Test')
    plt.xlabel('Thời gian')
    plt.ylabel('Sai số tuyệt đối')
    plt.legend()
    plt.grid(True)
    
    # Biểu đồ 3: Phân phối sai số
    plt.subplot(2, 2, 3)
    sns.histplot(test_results_df['error'], kde=True, color='purple')
    plt.axvline(x=0, color='r', linestyle='--')
    plt.title('Phân phối Sai số Test')
    plt.xlabel('Sai số')
    plt.ylabel('Tần suất')
    
    # Biểu đồ 4: So sánh giá trị thực tế vs dự báo
    plt.subplot(2, 2, 4)
    plt.scatter(test_results_df['actual'], test_results_df['predicted'], alpha=0.6)
    plt.plot([min(test_results_df['actual']), max(test_results_df['actual'])], 
             [min(test_results_df['actual']), max(test_results_df['actual'])], 
             'r--')
    plt.title('Thực tế vs Dự báo')
    plt.xlabel('Giá trị thực tế')
    plt.ylabel('Giá trị dự báo')
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(Config.DIRS['plots'] / 'test_analysis.png', dpi=300)
    plt.close()
    
    # Log hình ảnh lên W&B
    wandb.log({"test_analysis": wandb.Image(str(Config.DIRS['plots'] / 'test_analysis.png'))})
    
    # Tạo biểu đồ chi tiết sai số
    plt.figure(figsize=(12, 6))
    sns.boxplot(x=test_results_df['error'], color='lightgreen')
    plt.title('Boxplot Sai số Test')
    plt.xlabel('Sai số')
    plt.grid(True)
    plt.savefig(Config.DIRS['plots'] / 'test_error_boxplot.png', dpi=200)
    plt.close()
    wandb.log({"test_error_boxplot": wandb.Image(str(Config.DIRS['plots'] / 'test_error_boxplot.png'))})
    
    # Lưu kết quả và kết thúc
    wandb.save(f'{Config.DIRS['base']}/*')
    wandb.finish()
    
    print("HOÀN THÀNH KIỂM TRA TRÊN TẬP TEST!")
    return test_metrics, test_results_df

# Chạy test pipeline
if __name__ == "__main__":
    test_metrics, test_results_df = test_pipeline()
    
    # In kết quả metrics
    print("\nKẾT QUẢ ĐÁNH GIÁ TRÊN TẬP TEST:")
    for metric, value in test_metrics.items():
        print(f"{metric.upper()}: {value:.4f}")