import os
import random
import numpy as np
import tensorflow as tf
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))
from config.paths import get_model_output_dirs, get_checkpoint_dir, DATA_DIR

class Config:
    # Thư mục dữ liệu
    DATA_DIR = str(DATA_DIR)
    DIRS = get_model_output_dirs('lstm')
    OUTPUT_DIR = str(DIRS['base'])
    CHECKPOINT_DIR = str(get_checkpoint_dir('lstm'))
    
    # Tham số SARIMA
    SARIMA_ORDER = (1, 0, 1)
    SARIMA_SEASONAL_ORDER = (1, 1, 1, 12)
    
    # Tham số LSTM - THAY THẾ CHO TRANSFORMER
    LSTM_UNITS = 100        # Số units trong mỗi lớp LSTM
    LSTM_LAYERS = 2         # Số lớp LSTM (trong code sử dụng 2 lớp)
    DROPOUT_RATE = 0.4      # Tỷ lệ dropout
    N_STEPS = 24         # Số bước thời gian trong chuỗi đầu vào
    
    # Huấn luyện
    LEARNING_RATE = 0.001
    BATCH_SIZE = 32
    EPOCHS = 200
    PATIENCE = 20           # Số epoch kiên nhẫn cho EarlyStopping
    
    # WandB
    WANDB_PROJECT_TRAIN = "hybrid_sarima_lstm_train"  # Đổi tên project cho rõ ràng
    WANDB_PROJECT_TEST = "hybrid_sarima_lstm_test"
    WANDB_ENTITY = None
    
    # Dự báo
    MONTH_PREDICT = 6

def set_seed(seed=42):
    """Thiết lập seed cho tất cả các thư viện để đảm bảo tính tái lập"""
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ['TF_DETERMINISTIC_OPS'] = '1'