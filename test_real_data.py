
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from src.dataset import GPTDataset
from src.models.gpt import GPT


# 1. 基础配置
block_size = 128
batch_size = 16

d_model = 128
hidden_dim = 512
num_heads = 4
num_layers = 2

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)
print("device:",device)

# 2. 加载 Tokenizer
tokenizer = AutoTokenizer.from_pretrained(
    "./data/tokenized/tokenizer",
    trust_remote_code=True
)

vocab_size = len(tokenizer)


# 3. 加载真实数据
train_dataset = GPTDataset(
    bin_path="./data/tokenized/train.bin",
    block_size=block_size,
    num_samples=batch_size * 4
)

train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=False,
    num_workers=0
)


# 4. 获取一个真实 Batch
x, y = next(iter(train_loader))

print("X shape:", x.shape)
print("Y shape:", y.shape)
print("Token ID 最大值:", x.max().item())
print("词表大小:", vocab_size)

assert x.max().item() < vocab_size
assert y.max().item() < vocab_size


# 5. 创建 GPT
model = GPT(
    vocab_size=vocab_size,
    d_model=d_model,
    hidden_dim=hidden_dim,
    num_heads=num_heads,
    num_layers=num_layers,
    max_seq_len=block_size
).to(device)


# 6. 前向传播
x = x.to(device)
y = y.to(device)

logits = model(x)

print("Logits shape:", logits.shape)

assert logits.shape == (
    batch_size,
    block_size,
    vocab_size
)


# 7. 计算 Loss
loss_fn = nn.CrossEntropyLoss()

loss = loss_fn(
    logits.reshape(-1, vocab_size),
    y.reshape(-1)
)

print("Loss:", loss.item())


# 8. 反向传播
model.zero_grad()

loss.backward()

# 检查是否有参数获得梯度
for name, param in model.named_parameters():
    assert param.grad is not None, name

print("反向传播检查通过")
print("真实数据集 GPT 集成测试通过")
