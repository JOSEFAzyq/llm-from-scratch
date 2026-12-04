"""prepare_fixed_val module."""
import os
import config
import numpy as np

VAL_PATH = config.VAL_DATA_PATH
OUTPUT_PATH = config.VAL_FIX_DATA_PATH

BLOCK_SIZE = 128
NUM_SAMPLES = 2048
SEED = 20261204

# 如果文件已经存在，不要重新生成，保证验证集固定
if os.path.exists(OUTPUT_PATH):
    print(f"固定验证集已存在：{OUTPUT_PATH}")
    print("如需重新生成，请先手动删除该文件。")
    raise SystemExit

data = np.memmap(VAL_PATH, dtype=np.uint16, mode="r")

rng = np.random.default_rng(SEED)

# 每个样本随机选取一个起始位置
max_start = len(data) - (BLOCK_SIZE + 1)
starts = rng.integers(0, max_start + 1, size=NUM_SAMPLES)

sequences = np.stack([
    np.array(data[start:start + BLOCK_SIZE + 1], dtype=np.int64)
    for start in starts
])

X = sequences[:, :-1]
Y = sequences[:, 1:]

np.savez_compressed(OUTPUT_PATH, X=X, Y=Y)

print("固定验证集生成成功")
print("X Shape:", X.shape)
print("Y Shape:", Y.shape)
print("样本数量:", NUM_SAMPLES)
print("保存路径:", OUTPUT_PATH)
