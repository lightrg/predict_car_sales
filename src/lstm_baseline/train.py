# train.py
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import seaborn as sns
import math
import wandb
from config import Config, set_seed

# Thiết lập seed
set_seed()

# --------------------------
# 1. ĐỌC DỮ LIỆU ĐÃ XỬ LÝ
# --------------------------

def load_processed_data():
    """Đọc dữ liệu đã được xử lý và chia tập"""
    train = pd.read_csv(f'{Config.DATA_DIR}/train.csv', index_col='observation_date', parse_dates=True)
    valid = pd.read_csv(f'{Config.DATA_DIR}/validation.csv', index_col='observation_date', parse_dates=True)
    
    # Đọc bậc sai phân
    with open(f'{Config.DATA_DIR}/diff_order.txt', 'r') as f:
        diff_order = int(f.read())
    
    return train, valid, diff_order

# --------------------------
# 2. MÔ HÌNH LSTM
# --------------------------

class LSTMForecaster:
    def __init__(self, lstm_units=Config.LSTM_UNITS, 
                 dropout_rate=Config.DROPOUT_RATE, 
                 n_steps=Config.N_STEPS):
        self.lstm_units = lstm_units
        self.dropout_rate = dropout_rate
        self.n_steps = n_steps
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.diff_order = 0
        self.model_path = f'{Config.CHECKPOINT_DIR}/lstm_best_model.h5'
    
    def train(self, train_data, diff_order=0):
        """Huấn luyện mô hình trên chuỗi đã dừng"""
        self.diff_order = diff_order
        self._prepare_data(train_data)
        
        # Xây dựng mô hình
        self.model = Sequential()
        self.model.add(LSTM(self.lstm_units, input_shape=(self.n_steps, 1), return_sequences=True))
        self.model.add(Dropout(self.dropout_rate))
        self.model.add(LSTM(self.lstm_units))
        self.model.add(Dropout(self.dropout_rate))
        self.model.add(Dense(1))
        self.model.compile(optimizer='adam', loss='mse')
        
        # Callbacks
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=30, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=15, min_lr=0.0001),
            ModelCheckpoint(filepath=self.model_path, save_best_only=True, monitor='val_loss')
        ]
        
        # Huấn luyện
        self.history = self.model.fit(
            self.X_train, 
            self.y_train, 
            epochs=Config.EPOCHS, 
            batch_size=Config.BATCH_SIZE,
            verbose=1,
            validation_split=Config.VALIDATION_SPLIT,
            callbacks=callbacks
        )
        
        # Nạp lại mô hình tốt nhất
        self.model.load_weights(self.model_path)
        
        # Dự báo trên tập huấn luyện
        self.train_predictions = self._predict_sequence(self.X_train)
        
        # Log training history to WandB
        for epoch in range(len(self.history.history['loss'])):
            wandb.log({
                "epoch": epoch + 1,
                "train_loss": self.history.history['loss'][epoch],
                "val_loss": self.history.history['val_loss'][epoch]
            })
    
    def _prepare_data(self, data):
        """Chuẩn bị dữ liệu cho LSTM"""
        scaled_data = self.scaler.fit_transform(data['stationary'].values.reshape(-1, 1))
        
        # Tạo sequences
        X, y = [], []
        for i in range(len(scaled_data) - self.n_steps):
            X.append(scaled_data[i:i+self.n_steps])
            y.append(scaled_data[i+self.n_steps])
            
        self.X_train = np.array(X)
        self.y_train = np.array(y)
    
    def _create_sequence(self, data):
        """Tạo sequence từ dữ liệu mới nhất"""
        scaled_data = self.scaler.transform(data.reshape(-1, 1))
        sequence = scaled_data[-self.n_steps:].reshape(1, self.n_steps, 1)
        return sequence
    
    def _predict_sequence(self, X):
        """Dự báo từ tập dữ liệu đầu vào"""
        predictions_scaled = self.model.predict(X)
        predictions = self.scaler.inverse_transform(predictions_scaled)
        return predictions.flatten()
    
    def evaluate_train(self, train_data):
        """Đánh giá mô hình trên tập huấn luyện"""
        y_train_true = train_data['original'].iloc[self.n_steps:]

        # Tái tạo lại original từ train_predictions (đang là dự báo trên stationary)
        if self.diff_order > 0:
            original_series = train_data['original'].values
            fixed_predictions = []
            for i, forecast in enumerate(self.train_predictions):
                # Lấy đoạn gần đó nhất để đảo ngược sai phân
                last_obs = original_series[i + self.n_steps - self.diff_order : i + self.n_steps]
                fixed = self.inverse_difference(last_obs, forecast)
                fixed_predictions.append(fixed)
        else:
            fixed_predictions = self.train_predictions

        return {
            'mse': mean_squared_error(y_train_true, fixed_predictions),
            'mae': mean_absolute_error(y_train_true, fixed_predictions),
            'rmse': np.sqrt(mean_squared_error(y_train_true, fixed_predictions)),
            'r2': r2_score(y_train_true, fixed_predictions),
            'mape': np.mean(np.abs((y_train_true - fixed_predictions) / y_train_true)) * 100
        }, y_train_true, fixed_predictions
    def plot_training_history(self):
        """Vẽ biểu đồ loss của LSTM và log lên WandB"""
        if not hasattr(self, 'history'):
            return
        
        history = self.history.history
        plt.figure(figsize=(10, 6))
        plt.plot(history['loss'], label='Training Loss')
        plt.plot(history['val_loss'], label='Validation Loss')
        plt.title('LSTM Training History')
        plt.xlabel('Epochs')
        plt.ylabel('Loss (MSE)')
        plt.legend()
        plt.grid(True)
        
        min_val_loss = min(history['val_loss'])
        min_val_loss_epoch = history['val_loss'].index(min_val_loss) + 1
        plt.axvline(x=min_val_loss_epoch, color='r', linestyle='--', alpha=0.7)
        plt.annotate(f'Best Epoch: {min_val_loss_epoch}', 
                    xy=(min_val_loss_epoch, min_val_loss),
                    xytext=(min_val_loss_epoch + 5, min_val_loss + 0.05),
                    arrowprops=dict(facecolor='black', shrink=0.05))
        
        wandb.log({"training_history": wandb.Image(plt)})
        plt.close()
    
    def forecast(self, history):
        """Dự báo 1 bước tiếp theo"""
        stationary_hist = history['stationary'].values
        sequence = self._create_sequence(stationary_hist)
        forecast_scaled = self.model.predict(sequence)
        stationary_forecast = self.scaler.inverse_transform(forecast_scaled)[0][0]
        return stationary_forecast
    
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

# --------------------------
# 3. WALK-FORWARD VALIDATION
# --------------------------

def walk_forward_validation(train, valid, diff_order):
    """Đánh giá mô hình trên validation set"""
    forecaster = LSTMForecaster()
    forecaster.train(train, diff_order)
    forecaster.plot_training_history()
    
    # Dự báo trên validation
    val_predictions = []
    history = train.copy()
    results = []
    
    for i in range(len(valid)):
        stationary_pred = forecaster.forecast(history)
        last_obs = history['original'].iloc[-diff_order:].values if diff_order > 0 else []
        final_pred = forecaster.inverse_difference(last_obs, stationary_pred)
        actual_value = valid['original'].iloc[i]
        error = actual_value - final_pred
        
        val_predictions.append(final_pred)
        results.append({
            'date': valid.index[i],
            'actual': actual_value,
            'predicted': final_pred,
            'error': error,
            'abs_error': abs(error)
        })
        
        # Log từng bước dự báo
        wandb.log({
            "val_step": i + 1,
            "val_actual": actual_value,
            "val_predicted": final_pred,
            "val_error": error
        })
        
        new_row = valid.iloc[[i]]
        history = pd.concat([history, new_row])
    
    results_df = pd.DataFrame(results)
    results_df.set_index('date', inplace=True)
    
    # Tính toán metrics với MAPE
    actual_values = results_df['actual']
    predicted_values = results_df['predicted']
    
    val_metrics = {
        'mse': mean_squared_error(actual_values, predicted_values),
        'mae': mean_absolute_error(actual_values, predicted_values),
        'rmse': np.sqrt(mean_squared_error(actual_values, predicted_values)),
        'r2': r2_score(actual_values, predicted_values),
        'mean_abs_error': results_df['abs_error'].mean(),
        'mape': np.mean(np.abs(results_df['error'] / results_df['actual']) * 100)
    }
    
    wandb.log(val_metrics)
    return val_metrics, val_predictions, results_df, forecaster

# --------------------------
# 4. VALIDATION PIPELINE
# --------------------------

def validation_pipeline():
    """Chạy toàn bộ quy trình validation"""
    print("="*50)
    print("BẮT ĐẦU QUY TRÌNH VALIDATION")
    print("="*50)
    
    # Tạo thư mục kết quả
    
    # Khởi tạo W&B
    wandb.init(project=Config.WANDB_PROJECT_TRAIN, entity=Config.WANDB_ENTITY, config={
        "lstm_units": Config.LSTM_UNITS,
        "dropout_rate": Config.DROPOUT_RATE,
        "n_steps": Config.N_STEPS,
        "epochs": Config.EPOCHS,
        "batch_size": Config.BATCH_SIZE
    })
    
    # Đọc dữ liệu
    train, valid, diff_order = load_processed_data()
    
    # Kiểm tra dữ liệu
    wandb.log({
        "train_size": len(train),
        "valid_size": len(valid),
        "diff_order": diff_order
    })
    
    # Huấn luyện và đánh giá
    val_metrics, val_pred, val_results_df, forecaster = walk_forward_validation(train, valid, diff_order)
    
    # Lưu kết quả validation
    val_results_df.to_csv(Config.DIRS['data'] / 'validation_predictions_details.csv')
    
    # 1. ĐÁNH GIÁ TRÊN TẬP HUẤN LUYỆN
    try:
        train_metrics, y_train_true, y_train_pred = forecaster.evaluate_train(train)
        
        # Lưu kết quả dự báo tập huấn luyện
        train_results = pd.DataFrame({
            'date': train.index[forecaster.n_steps:],
            'actual': y_train_true,
            'predicted': y_train_pred
        })
        train_results.to_csv(Config.DIRS['data'] / 'train_predictions.csv', index=False)
        
    except Exception as e:
        print(f"Lỗi khi đánh giá tập huấn luyện: {str(e)}")
        train_metrics = {}
    
    # Log metrics
    wandb.log({
        **{f"train_{k}": v for k, v in train_metrics.items()},
        **{f"val_{k}": v for k, v in val_metrics.items()}
    })
    
    # 2. TRỰC QUAN HÓA KẾT QUẢ
    plt.figure(figsize=(18, 12))
    
    # Biểu đồ 1: So sánh dự báo và thực tế trên cả train và validation
    plt.subplot(2, 2, 1)
    plt.plot(train.index, train['original'], 'b-', label='Train Actual')
    plt.plot(train_results['date'], train_results['predicted'], 'c--', label='Train Predicted')
    plt.plot(valid.index, valid['original'], 'g-', label='Validation Actual')
    plt.plot(valid.index, val_pred, 'r--', label='Validation Predicted')
    plt.title('Dự báo vs Thực tế trên Tập Train và Validation')
    plt.xlabel('Thời gian')
    plt.ylabel('Giá trị')
    plt.legend()
    plt.grid(True)
    
    # Biểu đồ 2: Sai số validation theo thời gian
    plt.subplot(2, 2, 2)
    plt.bar(val_results_df.index, val_results_df['abs_error'], color='orange', alpha=0.7)
    plt.axhline(y=val_metrics['mean_abs_error'], color='r', linestyle='--', label='Sai số trung bình')
    plt.title('Sai số Tuyệt đối trên Validation')
    plt.xlabel('Thời gian')
    plt.ylabel('Sai số tuyệt đối')
    plt.legend()
    plt.grid(True)
    
    # Biểu đồ 3: Phân phối sai số validation
    plt.subplot(2, 2, 3)
    sns.histplot(val_results_df['error'], kde=True, color='purple')
    plt.axvline(x=0, color='r', linestyle='--')
    plt.title('Phân phối Sai số Validation')
    plt.xlabel('Sai số')
    plt.ylabel('Tần suất')
    
    # Biểu đồ 4: So sánh kết quả train và validation
    plt.subplot(2, 2, 4)
    plt.plot(train_results['date'], train_results['actual'], 'b-', label='Train Actual')
    plt.plot(train_results['date'], train_results['predicted'], 'r--', label='Train Predicted')
    plt.title('Dự báo trên Tập Huấn luyện')
    plt.xlabel('Thời gian')
    plt.ylabel('Giá trị')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(Config.DIRS['plots'] / 'full_analysis.png', dpi=300)
    wandb.log({"full_analysis": wandb.Image(str(Config.DIRS['plots'] / 'full_analysis.png'))})
    plt.close()
    
    # Lưu model
    model_path = f'{Config.CHECKPOINT_DIR}/lstm_final_model.h5'
    forecaster.model.save(model_path)
    wandb.save(model_path)
    
    # Lưu tất cả kết quả
    wandb.save(str(Config.DIRS['data'] / '*.csv'))
    
    # Kết thúc W&B
    wandb.finish()
    
    print("HOÀN THÀNH VALIDATION PIPELINE!")
    return train_metrics, val_metrics, forecaster

# Chạy validation pipeline
if __name__ == "__main__":
    train_metrics, val_metrics, forecaster = validation_pipeline()
    
    # In kết quả metrics
    print("\nKẾT QUẢ ĐÁNH GIÁ:")
    print("Trên tập huấn luyện:")
    for metric, value in train_metrics.items():
        print(f"{metric.upper()}: {value:.4f}")
    
    print("\nTrên tập validation:")
    for metric, value in val_metrics.items():
        print(f"{metric.upper()}: {value:.4f}")