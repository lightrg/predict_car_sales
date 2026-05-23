# predict.py
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from sklearn.preprocessing import RobustScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX
import math
import argparse
from config import Config, set_seed
from datetime import datetime, timedelta

# Thiết lập seed
set_seed()

# --------------------------
# 1. ĐỌC DỮ LIỆU ĐÃ XỬ LÝ
# --------------------------

def load_stationary_data():
    """Đọc dữ liệu đã được xử lý"""
    data = pd.read_csv(f'{Config.DATA_DIR}/stationary_data.csv', index_col='observation_date', parse_dates=True)
    
    # Đọc bậc sai phân  
    with open(f'{Config.DATA_DIR}/diff_order.txt', 'r') as f:
        diff_order = int(f.read())
    
    return data, diff_order

# --------------------------
# 2. PREDICTION PIPELINE (SARIMA + LSTM)
# --------------------------

class HybridForecaster:
    def __init__(self, sarima_order=Config.SARIMA_ORDER, 
                 sarima_seasonal_order=Config.SARIMA_SEASONAL_ORDER, 
                 lstm_units=100, dropout_rate=0.2, n_steps=12):
        self.sarima_order = sarima_order
        self.sarima_seasonal_order = sarima_seasonal_order
        self.lstm_units = lstm_units
        self.dropout_rate = dropout_rate
        self.n_steps = n_steps
        self.scaler_residual = RobustScaler()
        self.diff_order = 0
    
    def forecast(self, history):
        """Dự báo 1 bước tiếp theo sử dụng SARIMA + LSTM"""
        # Dự báo SARIMA
        sarima_forecast = self.sarima_results.forecast(steps=1)[0]
        
        # Tính phần dư gần đây nhất
        sarima_hist = self.sarima_results.predict(start=0, end=len(history)-1)
        residuals = history['stationary'] - sarima_hist
        
        # Chuẩn bị dữ liệu cho LSTM
        residuals_scaled = self.scaler_residual.transform(residuals.values.reshape(-1, 1))
        last_residuals = residuals_scaled[-self.n_steps:].reshape(1, self.n_steps, 1)
        
        # Dự báo phần dư bằng LSTM
        residual_forecast_scaled = self.lstm_model.predict(last_residuals, verbose=0)
        residual_forecast = self.scaler_residual.inverse_transform(residual_forecast_scaled)[0][0]
        
        # Kết hợp kết quả
        return sarima_forecast + residual_forecast
    
    def inverse_difference(self, last_obs, forecast):
        """Đảo ngược sai phân"""
        if self.diff_order == 0:
            return forecast
        if len(last_obs) < self.diff_order:
            raise ValueError(f"last_obs cần ít nhất {self.diff_order} phần tử")
        result = forecast
        for i in range(1, self.diff_order+1):
            coeff = math.comb(self.diff_order, i)
            sign = 1 if (i % 2 == 1) else -1
            result += sign * coeff * last_obs[-i]
        return result

def predict_future(n_months):
    """Dự báo n tháng tiếp theo"""
    print("="*50)
    print(f"BẮT ĐẦU DỰ BÁO {n_months} THÁNG TIẾP THEO")
    print("="*50)
    
    # Tạo thư mục kết quả nếu chưa tồn tại
    
    # Đọc dữ liệu
    data, diff_order = load_stationary_data()
    
    # Tạo forecaster và nạp mô hình LSTM
    forecaster = HybridForecaster()
    forecaster.lstm_model = load_model(f'{Config.CHECKPOINT_DIR}/lstm_best.h5')
    forecaster.diff_order = diff_order
    
    # Huấn luyện SARIMA trên toàn bộ dữ liệu
    forecaster.sarima_model = SARIMAX(
        data['stationary'],
        order=Config.SARIMA_ORDER,
        seasonal_order=Config.SARIMA_SEASONAL_ORDER,
        enforce_stationarity=False
    )
    forecaster.sarima_results = forecaster.sarima_model.fit(disp=False)
    
    # Tính toán phần dư để huấn luyện scaler
    sarima_forecast = forecaster.sarima_results.predict(start=0, end=len(data)-1)
    residuals = data['stationary'] - sarima_forecast
    forecaster.scaler_residual = RobustScaler()
    forecaster.scaler_residual.fit(residuals.values.reshape(-1, 1))
    
    # Dự báo tương lai
    future_predictions = []
    future_dates = []
    history = data.copy()
    
    for i in range(n_months):
        # Cập nhật SARIMA với dữ liệu mới nhất
        forecaster.sarima_model = SARIMAX(
            history['stationary'],
            order=Config.SARIMA_ORDER,
            seasonal_order=Config.SARIMA_SEASONAL_ORDER,
            enforce_stationarity=False
        )
        forecaster.sarima_results = forecaster.sarima_model.fit(disp=False)
        
        # Dự báo 1 tháng tiếp theo
        stationary_pred = forecaster.forecast(history)
        last_obs = history['original'].iloc[-diff_order:].values if diff_order > 0 else []
        final_pred = forecaster.inverse_difference(last_obs, stationary_pred)
        
        # Tạo ngày cho tháng tiếp theo
        last_date = history.index[-1]
        if isinstance(last_date, pd.Timestamp):
            next_date = last_date + pd.DateOffset(months=1)
        else:
            next_date = datetime.strptime(str(last_date), "%Y-%m-%d") + timedelta(days=30)
        
        # Lưu kết quả
        future_predictions.append(final_pred)
        future_dates.append(next_date)
        
        # In thông tin dự báo
        print(f"Tháng {i+1} ({next_date.strftime('%Y-%m')}): {final_pred:.2f}")
        
        # Tạo dòng dữ liệu mới
        new_row = pd.DataFrame({
            'original': [final_pred],
            'stationary': [stationary_pred]
        }, index=[next_date])
        
        # Thêm vào lịch sử để dự báo tháng tiếp theo
        history = pd.concat([history, new_row])
    
    # Tạo DataFrame kết quả
    forecast_df = pd.DataFrame({
        'date': future_dates,
        'forecast': future_predictions
    })
    forecast_df.set_index('date', inplace=True)
    forecast_df.to_csv(Config.DIRS['data'] / 'future_forecast.csv')
    
    # --------------------------
    # 3. TRỰC QUAN HÓA KẾT QUẢ
    # --------------------------
    
    # Tạo figure lớn
    plt.figure(figsize=(14, 10))
    
    # Biểu đồ 1: Dữ liệu lịch sử và dự báo
    plt.subplot(2, 1, 1)
    plt.plot(data.index, data['original'], 'b-', label='Dữ liệu lịch sử')
    plt.plot(forecast_df.index, forecast_df['forecast'], 'ro-', label='Dự báo tương lai')
    plt.title(f'Dự báo {n_months} tháng tiếp theo')
    plt.xlabel('Thời gian')
    plt.ylabel('Giá trị')
    plt.legend()
    plt.grid(True)
    
    # Biểu đồ 2: Chi tiết dự báo
    plt.subplot(2, 1, 2)
    plt.bar(forecast_df.index, forecast_df['forecast'], color='orange', alpha=0.7)
    plt.title('Chi tiết giá trị dự báo')
    plt.xlabel('Thời gian')
    plt.ylabel('Giá trị dự báo')
    plt.grid(True)
    plt.xticks(rotation=45)
    
    plt.tight_layout()
    plt.savefig(Config.DIRS['plots'] / 'future_forecast_plot.png', dpi=300)
    plt.close()
    
    # Tạo bảng dự báo
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.axis('off')
    table_data = []
    for i, (date, row) in enumerate(forecast_df.iterrows()):
        table_data.append([f"Tháng {i+1}", date.strftime("%Y-%m"), f"{row['forecast']:.2f}"])
    
    table = ax.table(
        cellText=table_data,
        colLabels=['STT', 'Thời gian', 'Giá trị dự báo'],
        loc='center',
        cellLoc='center'
    )
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1.2, 1.5)
    plt.title('Bảng dự báo chi tiết', y=0.8)
    plt.savefig(Config.DIRS['plots'] / 'forecast_table.png', bbox_inches='tight', dpi=200)
    plt.close()
    
    print("HOÀN THÀNH DỰ BÁO!")
    return forecast_df

# --------------------------
# 4. GIAO DIỆN DÒNG LỆNH
# --------------------------

if __name__ == "__main__":
    # Thiết lập parser cho command line
    parser = argparse.ArgumentParser(description='Dự báo giá trị tương lai')
    parser.add_argument('--months', type=int, default=Config.MONTH_PREDICT)
    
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