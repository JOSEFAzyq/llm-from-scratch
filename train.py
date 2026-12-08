"""train module."""
import torch
import torch.nn as nn
import config
import train_fn

from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from src.dataset import GPTDataset
from src.models.gpt import GPT

model_version = config.EXPERIMENT_NAME
ffn_type = config.FFN_TYPE

checkpoint_dir = config.CHECKPOINT_DIR
checkpoint_dir.mkdir(parents=True, exist_ok=True)

checkpoint_path = config.CHECKPOINT_PATH


block_size = config.BLOCK_SIZE  # 一个批次中多少token
batch_size = config.BATCH_SIZE  # 批次数量

d_model = config.D_MODEL  # 特征维度
hidden_dim = config.HIDDEN_DIM  # 隐藏维度
num_heads = config.NUM_HEADS  # 头数量
num_layers = config.NUM_LAYERS  # 堆叠数量

learning_rate = config.LEARNING_RATE  # 学习率

# 训练配置
steps_per_epoch = config.STEPS_PER_EPOCH
total_steps = config.TOTAL_STEPS
val_steps = config.VAL_STEPS

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

use_bf16 = (
    config.USE_BF16
    and device.type == "cuda"
    and torch.cuda.is_bf16_supported()
)

print("device:", device)
print("BF16:", use_bf16)

if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name((device)))


# 加载tokenizer
tokenizer = AutoTokenizer.from_pretrained(
    str(config.TOKENIZER_PATH), trust_remote_code=True
)

vocab_size = len(tokenizer)

# 加载训练数据
num_samples = batch_size * steps_per_epoch

train_dataset = GPTDataset(
    bin_path=str(config.VAL_FIX_DATA_PATH), block_size=block_size, num_samples=num_samples
)

train_loader = DataLoader(
    train_dataset, batch_size=batch_size, shuffle=False, num_workers=0
)

val_dataset = GPTDataset(
    bin_path=str(config.VAL_DATA_PATH),
    block_size=block_size,
    num_samples=batch_size * val_steps,
)

val_loader = DataLoader(
    val_dataset, batch_size=batch_size, shuffle=False, num_workers=0
)
val_batches = list(val_loader)
print(f"固定验证 Batch 数量: {len(val_batches)}")

assert len(train_loader) == steps_per_epoch

# 创建模型
model = GPT(
    vocab_size=vocab_size,
    d_model=config.D_MODEL,
    hidden_dim=config.HIDDEN_DIM,
    num_heads=config.NUM_HEADS,
    num_layers=config.NUM_LAYERS,
    max_seq_len=block_size,
    ffn_type=ffn_type,
).to(device)

# 优化器
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

loss_fn = nn.CrossEntropyLoss()

train_fn.train(
    model=model,
    train_loader=train_loader,
    optimizer=optimizer,
    val_batches=val_batches,
    total_steps=total_steps,
    checkpoint_path=checkpoint_path,
    loss_fn=loss_fn,
    vocab_size=vocab_size,
    batch_size=batch_size,
    block_size=block_size,
    model_version=model_version,
    num_heads=num_heads,
    num_layers=num_layers,
    d_model=d_model,
    hidden_dim=hidden_dim,
    learning_rate=learning_rate,
    device=device,
    use_bf16=use_bf16,
    ffn_type=ffn_type
)

