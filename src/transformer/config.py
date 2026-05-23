# config.py
import os
import random
import numpy as np
import tensorflow as tf

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))
from config.paths import get_model_output_dirs, get_checkpoint_dir, DATA_DIR

# Thiết lập seed cho tất cả các thư viện
def set_seed(seed=42):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ['TF_DETERMINISTIC_OPS'] = '1'

# Cấu hình chung
class Config:
    # Tham số SARIMA
    SARIMA_ORDER = (1, 0, 1)
    SARIMA_SEASONAL_ORDER = (1, 1, 1, 12)
    
    # Tham số Transformer
    EMBED_DIM = 64
    NUM_HEADS = 8
    FF_DIM = 256
    DROPOUT_RATE = 0.2
    N_STEPS = 24
    
    # Huấn luyện
    EPOCHS = 200
    BATCH_SIZE = 32
    LEARNING_RATE = 0.001
    PATIENCE = 20
    
    # Đường dẫn
    DATA_DIR = str(DATA_DIR)
    DIRS = get_model_output_dirs('transformer')
    OUTPUT_DIR = str(DIRS['base'])
    CHECKPOINT_DIR = str(get_checkpoint_dir('transformer'))
    
    # W&B
    WANDB_PROJECT_TRAIN = "sarima-transformer_train"
    WANDB_PROJECT_TEST= "sarima-transformer_test"
    WANDB_ENTITY = None  # Thay bằng username của bạn nếu cần
    
#predict
month_predict=12