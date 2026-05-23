# train.py
import os
import tensorflow as tf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import Input, Dense, MultiHeadAttention, LayerNormalization, Dropout, GlobalAveragePooling1D
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import seaborn as sns
from statsmodels.tsa.stattools import adfuller
import tensorflow as tf
from tensorflow.keras.optimizers import Adam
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
# 2. MÔ HÌNH HYBRID SARIMA-TRANSFORMER
# --------------------------

class TransformerBlock(tf.keras.layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, dropout_rate=0.1, **kwargs):
        super(TransformerBlock, self).__init__(**kwargs)
        # Lưu các tham số vào thuộc tính lớp
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.dropout_rate = dropout_rate
        
        self.att = MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)
        self.ffn = tf.keras.Sequential([
            Dense(ff_dim, activation='relu'),
            Dense(embed_dim)
        ])
        self.layernorm1 = LayerNormalization(epsilon=1e-6)
        self.layernorm2 = LayerNormalization(epsilon=1e-6)
        self.dropout1 = Dropout(dropout_rate)
        self.dropout2 = Dropout(dropout_rate)
    
    def call(self, inputs, training=False):
        attn_output = self.att(inputs, inputs)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(inputs + attn_output)
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)
        return self.layernorm2(out1 + ffn_output)
    
    def get_config(self):
        config = super().get_config()
        config.update({
            'embed_dim': self.embed_dim,
            'num_heads': self.num_heads,
            'ff_dim': self.ff_dim,
            'dropout_rate': self.dropout_rate
        })
        return config

class HybridForecaster:
    def __init__(self, sarima_order=Config.SARIMA_ORDER, 
                 sarima_seasonal_order=Config.SARIMA_SEASONAL_ORDER, 
                 embed_dim=Config.EMBED_DIM, 
                 num_heads=Config.NUM_HEADS, 
                 ff_dim=Config.FF_DIM, 
                 dropout_rate=Config.DROPOUT_RATE, 
                 n_steps=Config.N_STEPS):
        # SARIMA params
        self.sarima_order = sarima_order
        self.sarima_seasonal_order = sarima_seasonal_order
        
        # Transformer params
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.dropout_rate = dropout_rate
        self.n_steps = n_steps
        self.scaler_residual = RobustScaler()
        
        # Sai phân
        self.diff_order = 0
        self.residuals = None
        self.transformer_residual_predictions = None
    
    def build_transformer_model(self):
        """Xây dựng mô hình Transformer"""
        inputs = Input(shape=(self.n_steps, 1))
        
        # Positional Encoding
        x = Dense(self.embed_dim)(inputs)
        
        # Transformer Block
        transformer_block = TransformerBlock(
            self.embed_dim,
            self.num_heads,
            self.ff_dim,
            self.dropout_rate
        )
        x = transformer_block(x)
        
        # Pooling và Output
        x = GlobalAveragePooling1D()(x)
        outputs = Dense(1)(x)
        
        model = Model(inputs=inputs, outputs=outputs)
        model.compile(optimizer=Adam(learning_rate=Config.LEARNING_RATE), 
              loss=tf.keras.losses.MeanSquaredError())
        return model
    
    def train(self, train_data, diff_order=0):
        """Huấn luyện mô hình trên chuỗi đã dừng"""
        self.diff_order = diff_order
        
        # Huấn luyện SARIMA
        self.sarima_model = SARIMAX(
            train_data['stationary'],
            order=self.sarima_order,
            seasonal_order=self.sarima_seasonal_order,
            enforce_stationarity=False
        )
        self.sarima_results = self.sarima_model.fit(disp=False)
        
        # Dự báo SARIMA và tính phần dư
        sarima_forecast = self.sarima_results.predict(start=0, end=len(train_data)-1)
        residuals = train_data['stationary'] - sarima_forecast
        self.residuals = pd.Series(residuals.values, index=train_data.index)
        
        # Log ADF test results to wandb
        adf_result = adfuller(residuals.dropna())
        wandb.log({
            "residuals_adf_statistic": adf_result[0],
            "residuals_p_value": adf_result[1]
        })
        
        # Huấn luyện Transformer trên phần dư
        residual_scaled = self.scaler_residual.fit_transform(residuals.values.reshape(-1, 1))
        X_res, y_res = self._create_sequences(residual_scaled)
        
        # Xây dựng mô hình Transformer
        self.transformer_model = self.build_transformer_model()
        
        # Callbacks
        checkpoint_path = f"{Config.CHECKPOINT_DIR}/transformer_best.h5"
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=Config.PATIENCE, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=10, min_lr=1e-6),
            ModelCheckpoint(filepath=checkpoint_path, save_best_only=True, monitor='val_loss')
        ]
        
        # Huấn luyện Transformer
        self.transformer_history = self.transformer_model.fit(
            X_res, 
            y_res, 
            epochs=Config.EPOCHS, 
            batch_size=Config.BATCH_SIZE,
            verbose=1,
            validation_split=0.2,
            callbacks=callbacks
        )
        
        # Log training history to wandb
        for epoch in range(len(self.transformer_history.history['loss'])):
            wandb.log({
                "epoch": epoch + 1,
                "train_loss": self.transformer_history.history['loss'][epoch],
                "val_loss": self.transformer_history.history['val_loss'][epoch]
            })
        
        # Nạp lại mô hình tốt nhất
        self.transformer_model = load_model(checkpoint_path, custom_objects={'TransformerBlock': TransformerBlock})
        
        # Dự báo phần dư bằng Transformer
        self.transformer_residual_predictions = self._predict_residuals(residual_scaled)
    
    def forecast(self, history):
        """Dự báo 1 bước tiếp theo"""
        # Dự báo SARIMA
        sarima_forecast = self.sarima_results.forecast(steps=1)[0]
        
        # Tính phần dư gần đây nhất
        sarima_hist = self.sarima_results.predict(start=0, end=len(history)-1)
        residuals = history['stationary'] - sarima_hist
        
        # Chuẩn bị dữ liệu cho Transformer
        residuals_scaled = self.scaler_residual.transform(residuals.values.reshape(-1, 1))
        last_residuals = residuals_scaled[-self.n_steps:].reshape(1, self.n_steps, 1)
        
        # Dự báo phần dư bằng Transformer
        residual_forecast_scaled = self.transformer_model.predict(last_residuals, verbose=0)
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
    
    def _create_sequences(self, data):
        """Tạo chuỗi dữ liệu cho Transformer"""
        X, y = [], []
        for i in range(len(data) - self.n_steps):
            X.append(data[i:i+self.n_steps])
            y.append(data[i+self.n_steps])
        return np.array(X), np.array(y)
    
    def _predict_residuals(self, residual_scaled):
        """Dự báo phần dư trên tập huấn luyện bằng Transformer"""
        X_res, _ = self._create_sequences(residual_scaled)
        predictions_scaled = self.transformer_model.predict(X_res, verbose=0)
        predictions = self.scaler_residual.inverse_transform(predictions_scaled)
        padded_predictions = np.full(len(residual_scaled), np.nan)
        padded_predictions[self.n_steps:] = predictions.flatten()
        return padded_predictions

# --------------------------
# 3. WALK-FORWARD VALIDATION
# --------------------------

def walk_forward_validation(train, valid, diff_order):
    """Đánh giá mô hình trên validation set"""
    forecaster = HybridForecaster()
    forecaster.train(train, diff_order)
    
    # Dự báo trên validation
    val_predictions = []
    history = train.copy()
    results = []
    
    for i in range(len(valid)):
        # Cập nhật SARIMA định kỳ
        if i % 6 == 0:  # Refit every 6 steps to speed up walk-forward validation
            forecaster.sarima_model = SARIMAX(
                history['stationary'],
                order=forecaster.sarima_order,
                seasonal_order=forecaster.sarima_seasonal_order,
                enforce_stationarity=False
            )
            forecaster.sarima_results = forecaster.sarima_model.fit(disp=False)
        
        # Dự báo
        stationary_pred = forecaster.forecast(history)
        last_obs = history['original'].iloc[-diff_order:].values if diff_order > 0 else []
        final_pred = forecaster.inverse_difference(last_obs, stationary_pred)
        actual_value = valid['original'].iloc[i]
        error = actual_value - final_pred
        
        # Lưu kết quả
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
        
        # Cập nhật lịch sử
        new_row = valid.iloc[[i]]
        history = pd.concat([history, new_row])
    
    # Chuyển kết quả thành DataFrame
    results_df = pd.DataFrame(results)
    results_df.set_index('date', inplace=True)
    
    # Tính toán metrics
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
    
    # Log validation metrics
    wandb.log(val_metrics)
    
    return val_metrics, val_predictions, results_df

# --------------------------
# 4. VALIDATION PIPELINE (UPDATED)
# --------------------------

def validation_pipeline():
    """Chạy toàn bộ quy trình validation với đánh giá tập train"""
    print("="*50)
    print("BẮT ĐẦU QUY TRÌNH VALIDATION")
    print("="*50)
    
    # Tạo thư mục nếu chưa tồn tại
    
    # Khởi tạo W&B
    wandb.init(project=Config.WANDB_PROJECT_TRAIN, entity=Config.WANDB_ENTITY, config={
        "sarima_order": Config.SARIMA_ORDER,
        "sarima_seasonal_order": Config.SARIMA_SEASONAL_ORDER,
        "embed_dim": Config.EMBED_DIM,
        "num_heads": Config.NUM_HEADS,
        "ff_dim": Config.FF_DIM,
        "n_steps": Config.N_STEPS,
        "learning_rate": Config.LEARNING_RATE,
        "batch_size": Config.BATCH_SIZE
    })
    
    # Đọc dữ liệu
    train, valid, diff_order = load_processed_data()
    
    # Huấn luyện và đánh giá validation
    val_metrics, val_pred, val_results_df = walk_forward_validation(train, valid, diff_order)
    
    # Lưu kết quả validation
    val_results_df.to_csv(Config.DIRS['data'] / 'validation_predictions_details.csv')
    
    # --------------------------
    # 5. ĐÁNH GIÁ TRÊN TẬP TRAIN
    # --------------------------
    
    # Tạo forecaster mới huấn luyện trên toàn bộ train
    full_train_forecaster = HybridForecaster()
    full_train_forecaster.train(train, diff_order)
    
    # Dự báo trên tập train (in-sample)
    sarima_train_forecast = full_train_forecaster.sarima_results.predict(start=0, end=len(train)-1)
    transformer_residuals = full_train_forecaster.transformer_residual_predictions
    
    # Kết hợp dự báo
    stationary_train_forecast = sarima_train_forecast + transformer_residuals
    
    # Đảo ngược sai phân cho dự báo train
    train_forecast = []
    for i in range(len(train)):
        if i < diff_order:
            train_forecast.append(train['original'].iloc[i])
        else:
            last_obs = train['original'].iloc[i-diff_order:i].values
            final_pred = full_train_forecaster.inverse_difference(last_obs, stationary_train_forecast[i])
            train_forecast.append(final_pred)
    
    # Tính metrics trên tập train
    train_actual = train['original'].values
    train_pred = np.array(train_forecast)
    
    # Bỏ qua những điểm đầu không có dự báo đầy đủ
    start_idx = max(diff_order, Config.N_STEPS)
    train_actual_valid = train_actual[start_idx:]
    train_pred_valid = train_pred[start_idx:]
    
    train_metrics = {
        'train_mse': mean_squared_error(train_actual_valid, train_pred_valid),
        'train_mae': mean_absolute_error(train_actual_valid, train_pred_valid),
        'train_rmse': np.sqrt(mean_squared_error(train_actual_valid, train_pred_valid)),
        'train_r2': r2_score(train_actual_valid, train_pred_valid),
        'train_mape': np.mean(np.abs((train_actual_valid - train_pred_valid) / train_actual_valid)) * 100
    }
    
    # Lưu kết quả train
    train_results_df = pd.DataFrame({
        'date': train.index,
        'actual': train['original'],
        'predicted': train_pred
    })
    train_results_df.to_csv(Config.DIRS['data'] / 'train_predictions_details.csv')
    
    # Log metrics
    wandb.log({
        **{f"train_{k}": v for k, v in train_metrics.items()},
        **{f"val_{k}": v for k, v in val_metrics.items()}
    })
    
    # Log results
    wandb.save(str(Config.DIRS['data'] / '*.csv'))
    wandb.save(f'{Config.CHECKPOINT_DIR}/*')
    
    # --------------------------
    # 6. TRỰC QUAN HÓA KẾT QUẢ
    # --------------------------
    
    # Tạo figure lớn
    plt.figure(figsize=(18, 12))
    
    # Biểu đồ 1: So sánh dự báo và thực tế trên cả train và validation
    plt.subplot(2, 2, 1)
    plt.plot(train.index, train['original'], 'b-', label='Train Actual')
    plt.plot(train.index, train_pred, 'c--', label='Train Predicted')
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
    
    # Biểu đồ 4: So sánh kết quả SARIMA + Transformer vs SARIMA đơn thuần
    # Tính SARIMA-only forecast
    sarima_val_forecast = []
    history = train.copy()
    for i in range(len(valid)):
        # Cập nhật SARIMA
        sarima_model = SARIMAX(
            history['stationary'],
            order=full_train_forecaster.sarima_order,
            seasonal_order=full_train_forecaster.sarima_seasonal_order,
            enforce_stationarity=False
        )
        sarima_results = sarima_model.fit(disp=False)
        
        # Dự báo SARIMA
        sarima_pred = sarima_results.forecast(steps=1)[0]
        
        # Đảo ngược sai phân
        last_obs = history['original'].iloc[-diff_order:].values if diff_order > 0 else []
        final_pred = full_train_forecaster.inverse_difference(last_obs, sarima_pred)
        sarima_val_forecast.append(final_pred)
        
        # Cập nhật lịch sử
        new_row = valid.iloc[[i]]
        history = pd.concat([history, new_row])
    
    plt.subplot(2, 2, 4)
    plt.plot(valid.index, valid['original'], 'g-', label='Thực tế')
    plt.plot(valid.index, val_pred, 'r--', label='SARIMA + Transformer')
    plt.plot(valid.index, sarima_val_forecast, 'b--', label='SARIMA đơn thuần')
    plt.title('So sánh Mô hình Hybrid vs SARIMA')
    plt.xlabel('Thời gian')
    plt.ylabel('Giá trị')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(Config.DIRS['plots'] / 'full_analysis.png', dpi=300)
    plt.close()
    
    # Log hình ảnh lên W&B
    wandb.log({"full_analysis": wandb.Image(str(Config.DIRS['plots'] / 'full_analysis.png'))})
    
    # Kết thúc W&B run
    wandb.finish()
    
    print("HOÀN THÀNH VALIDATION PIPELINE!")
    return train_metrics, val_metrics, train_results_df, val_results_df

# Chạy validation pipeline
if __name__ == "__main__":
    train_metrics, val_metrics, train_results_df, val_results_df = validation_pipeline()
    
    # In kết quả metrics
    print("\nKẾT QUẢ ĐÁNH GIÁ:")
    print("Trên tập huấn luyện:")
    for metric, value in train_metrics.items():
        print(f"{metric.upper()}: {value:.4f}")
    
    print("\nTrên tập validation:")
    for metric, value in val_metrics.items():
        print(f"{metric.upper()}: {value:.4f}")