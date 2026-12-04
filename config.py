"""config module."""
"""Project configuration."""

from pathlib import Path


# ============================================================
# 项目路径
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent

DATA_DIR = ROOT_DIR / "data" / "tokenized"

TOKENIZER_PATH = DATA_DIR / "tokenizer"
TRAIN_DATA_PATH = DATA_DIR / "train.bin"
VAL_DATA_PATH = DATA_DIR / "val.bin"
VAL_FIX_DATA_PATH =DATA_DIR/"fixed_val_2048.npz"


# ============================================================
# 实验配置
# ============================================================

# 修改这一项即可切换实验
EXPERIMENT_NAME = "model_v3a"
FFN_TYPE = "relu"
MODEL_VERSION = EXPERIMENT_NAME

CHECKPOINT_DIR = ROOT_DIR / "checkpoints" / EXPERIMENT_NAME
CHECKPOINT_PATH = CHECKPOINT_DIR / "latest_checkpoint.pth"


# ============================================================
# 模型配置
# ============================================================

BLOCK_SIZE = 128

D_MODEL = 256
HIDDEN_DIM = 1024
NUM_HEADS = 4
NUM_LAYERS = 4


# ============================================================
# 训练配置
# ============================================================

BATCH_SIZE = 16

LEARNING_RATE = 3e-4

STEPS_PER_EPOCH = 200
TOTAL_STEPS = 40001
VAL_STEPS = 10
