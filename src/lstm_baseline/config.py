# config.py
import numpy as np
import random
import tensorflow as tf
import os
# Thiết lập seed cho tất cả các thư viện
def set_seed(seed=42):
    """Thiết lập seed cho tất cả các thư viện để đảm bảo tính tái lặp"""
    # Python seed
    random.seed(seed)
    
    # Numpy seed
    np.random.seed(seed)
    
    # TensorFlow seed
    tf.random.set_seed(seed)
    
    # Thiết lập môi trường
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['TF_DETERMINISTIC_OPS'] = '1'
    os.environ['TF_CUDNN_DETERMINISTIC'] = '1'
    
    # GPU settings
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))
from config.paths import get_model_output_dirs, get_checkpoint_dir, DATA_DIR

class Config:
    # Thư mục dữ liệu
    DATA_DIR = str(DATA_DIR)
    DIRS = get_model_output_dirs('lstm_baseline')
    OUTPUT_DIR = str(DIRS['base'])
    CHECKPOINT_DIR = str(get_checkpoint_dir('lstm_baseline'))
    # Thư mục kết quả

    # Tham số mô hình LSTM
    LSTM_UNITS = 150
    DROPOUT_RATE = 0.4
    N_STEPS = 36
    
    # Tham số huấn luyện
    EPOCHS = 200
    BATCH_SIZE = 32
    VALIDATION_SPLIT = 0.2
    
    # WandB cấu hình
    WANDB_PROJECT_TRAIN = "train_lstm_based"
    WANDB_PROJECT_TEST = "test_lstm_based"
    WANDB_ENTITY = None  # Điền tên entity nếu có

os.makedirs(Config.OUTPUT_DIR, exist_ok=True)
os.makedirs(Config.CHECKPOINT_DIR, exist_ok=True)
# Thiết lập seed mặc định
set_seed()