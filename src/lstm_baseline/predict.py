# predict.py
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
import argparse
from datetime import datetime, timedelta
from config import Config, set_seed
from train import LSTMForecaster
from tensorflow.keras.losses import MeanSquaredError
# Thiết lập seed
set_seed()

# --------------------------
# 1. ĐỌC DỮ LIỆU ĐÃ XỬ LÝ
# --------------------------

def load_full_data():
    """Đọc toàn bộ dữ liệu đã được xử lý"""
    data = pd.read_csv(f'{Config.DATA_DIR}/stationary_data.csv', index_col='observation_date', parse_dates=True)
    
    # Đọc bậc sai phân
    with open(f'{Config.DATA_DIR}/diff_order.txt', 'r') as f:
        diff_order = int(f.read())
    
    return data, diff_order

# --------------------------
# 2. PREDICTION PIPELINE
# --------------------------

def predict_future(n_months):
    """Dự báo n tháng tiếp theo"""
    print("="*50)
    print(f"BẮT ĐẦU DỰ BÁO {n_months} THÁNG TIẾP THEO")
    print("="*50)
    
    # Tạo thư mục kết quả
    
    # Đọc dữ liệu
    data, diff_order = load_full_data()
    
    # Nạp mô hình
    model_path = f'{Config.CHECKPOINT_DIR}/lstm_best_model.h5'
    model = load_model(model_path, custom_objects={'mse': MeanSquaredError()})
    
    # Tạo forecaster
    forecaster = LSTMForecaster()
    forecaster.model = model
    forecaster.diff_order = diff_order
    forecaster.n_steps = Config.N_STEPS
    
    # Nạp scaler
    stationary_data = data['stationary'].values.reshape(-1, 1)
    forecaster.scaler = MinMaxScaler(feature_range=(0, 1))
    forecaster.scaler.fit(stationary_data)
    
    # Dự báo tương lai
    future_predictions = []
    future_dates = []
    history = data.copy()
    
    for i in range(n_months):
        # Dự báo 1 tháng tiếp theo
        stationary_pred = forecaster.forecast(history)
        last_obs = history['original'].iloc[-diff_order:].values if diff_order > 0 else []
        final_pred = forecaster.inverse_difference(last_obs, stationary_pred)
        
        # Tạo ngày cho tháng tiếp theo
        last_date = history.index[-1]
        next_date = last_date + timedelta(days=30)
        
        # Lưu kết quả
        future_predictions.append(final_pred)
        future_dates.append(next_date)
        
        print(f"Tháng {i+1} ({next_date.strftime('%Y-%m')}): {final_pred:.2f}")
        
        # Tạo dòng dữ liệu mới
        new_row = pd.DataFrame({
            'original': [final_pred],
            'stationary': [stationary_pred]
        }, index=[next_date])
        
        # Cập nhật lịch sử
        history = pd.concat([history, new_row])
    
    # Tạo DataFrame kết quả
    forecast_df = pd.DataFrame({
        'date': future_dates,
        'forecast': future_predictions
    })
    forecast_df.set_index('date', inplace=True)
    forecast_df.to_csv(Config.DIRS['data'] / 'future_forecast.csv')
    
    # Trực quan hóa kết quả
    plt.figure(figsize=(14, 8))
    plt.plot(data.index, data['original'], 'b-', label='Historical Data')
    plt.plot(forecast_df.index, forecast_df['forecast'], 'ro-', label='Future Forecast')
    plt.title(f'Dự báo {n_months} tháng tiếp theo')
    plt.xlabel('Thời gian')
    plt.ylabel('Giá trị')
    plt.legend()
    plt.grid(True)
    plt.savefig(Config.DIRS['plots'] / 'future_forecast_plot.png', dpi=300)
    plt.close()
    
    print("HOÀN THÀNH DỰ BÁO!")
    return forecast_df

# --------------------------
# 3. GIAO DIỆN DÒNG LỆNH
# --------------------------

if __name__ == "__main__":
    # Thiết lập parser
    parser = argparse.ArgumentParser(description='Dự báo giá trị tương lai')
    parser.add_argument('--months', type=int, default=6, 
                       help='Số tháng muốn dự báo (mặc định: 6)')
    
    args = parser.parse_args()
    
    # Thực hiện dự báo
    forecast_df = predict_future(args.months)
    
    # In kết quả
    print("\nKẾT QUẢ DỰ BÁO:")
    print(forecast_df)
    
    # Lưu kết quả ra file text
    with open(Config.DIRS['metrics'] / 'forecast_summary.txt', 'w') as f:
        f.write("KẾT QUẢ DỰ BÁO TƯƠNG LAI\n")
        f.write("=" * 30 + "\n")
        for i, (date, row) in enumerate(forecast_df.iterrows()):
            f.write(f"Tháng {i+1} ({date.strftime('%Y-%m')}): {row['forecast']:.2f}\n")
        f.write("\n")
        f.write(f"Tổng số tháng dự báo: {len(forecast_df)}\n")
        f.write(f"Giá trị trung bình: {forecast_df['forecast'].mean():.2f}\n")
        f.write(f"Giá trị cao nhất: {forecast_df['forecast'].max():.2f}\n")
        f.write(f"Giá trị thấp nhất: {forecast_df['forecast'].min():.2f}\n")
    
    print(f"\nKết quả đã được lưu tại: {Config.DIRS['base']}")