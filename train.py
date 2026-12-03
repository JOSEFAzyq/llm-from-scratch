"""train module."""
from ast import AugLoad
import torch
import os
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from src.dataset import GPTDataset
from src.models.gpt import GPT

checkpoint_dir = "./checkpoints/model_v2"
os.makedirs(checkpoint_dir, exist_ok=True)
checkpoint_path = os.path.join(
    checkpoint_dir,
    "latest_checkpoint.pth"
)

block_size = 128  # 一个批次中多少token
batch_size = 16  # 批次数量

d_model = 256  # 特征维度
hidden_dim = 1024  # 隐藏维度
num_heads = 4  # 头数量
num_layers = 4 # 堆叠数量

learning_rate = 3e-4  # 学习率

# 训练配置
steps_per_epoch = 200
total_steps = 20000
val_steps = 10

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("device",device)

# 加载tokenizer
tokenizer = AutoTokenizer.from_pretrained(
    "./data/tokenized/tokenizer/",
    trust_remote_code=True
)

vocab_size = len(tokenizer)

# 加载训练数据
num_samples = batch_size*steps_per_epoch

train_dataset = GPTDataset(
    bin_path="./data/tokenized/train.bin",
    block_size=block_size,
    num_samples=num_samples
)

train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=False,
    num_workers=0
)

val_dataset = GPTDataset(
    bin_path="./data/tokenized/val.bin",
    block_size=block_size,
    num_samples=batch_size*val_steps
)

val_loader = DataLoader(
    val_dataset,
    batch_size = batch_size,
    shuffle=False,
    num_workers=0
)
val_batches = list(val_loader)
print(f"固定验证 Batch 数量: {len(val_batches)}")

assert len(train_loader) == steps_per_epoch

# 创建模型
model = GPT(
    vocab_size=vocab_size,
    d_model=d_model,
    hidden_dim=hidden_dim,
    num_heads=num_heads,
    num_layers=num_layers,
    max_seq_len=block_size
).to(device)



# model.train() # 什么用?

# 优化器
optimizer = torch.optim.AdamW(model.parameters(),lr=learning_rate)

loss_fn = nn.CrossEntropyLoss()

def evaluate(model:nn.Module,val_batches,loss_fn,vocab_size,device):
    model.eval()
    total_loss = 0.0

    with torch.no_grad():
        for x,y in val_batches:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            loss = loss_fn(
                logits.reshape(-1,vocab_size),
                y.reshape(-1)
            )
            total_loss +=loss.item()
    avg_loss = total_loss / len(val_loader)
    return avg_loss


# 正式训练
start_epoch = 0
global_step = 0

# 加载checkpoint
if os.path.exists(checkpoint_path):
    print("发现checkpoint,正在恢复训练...")
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    start_epoch = checkpoint["epoch"]
    global_step = checkpoint["global_step"]
    print(f"恢复成功,Epoch: {start_epoch}")
    print(f"恢复成功,Global Step: {global_step}")
else:
    print("未发现 Checkpoint,从头开始训练")

epoch = start_epoch

while global_step < total_steps:
    epoch += 1
    model.train()
    total_loss = 0.0

    for step,(x,y) in enumerate(train_loader):
        x = x.to(device)
        y = y.to(device)

        # 清空梯度
        optimizer.zero_grad()

        # 前向传播
        logits = model(x)

        # 计算 loss
        loss = loss_fn(
            logits.reshape(-1,vocab_size),
            y.reshape(-1)
        )

        # 反向传播
        loss.backward()

        # 更新参数
        optimizer.step()

        # 记录训练信息
        total_loss += loss.item()
        global_step +=1

        if step % 100 == 0:
            print(
                f"Epoch: {epoch}, "
                f"Step: {step + 1}, "
                f"Global Step: {global_step}, "
                f"Loss: {loss.item():.4f}"
            )
        # 达到总训练目标就停止
        if global_step >= total_steps:
            break
    avg_loss = total_loss / (step + 1)
    val_loss = evaluate(model=model,val_batches=val_batches,loss_fn=loss_fn,vocab_size=vocab_size,device=device)
    print(
        f"Epoch: {epoch}, "
        f"Training Loss: {avg_loss:.4f}, "
        f"Validation Loss: {val_loss:.4f}"
    )
    checkpoint = {
        "epoch": epoch,
        "global_step": global_step,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "val_loss": val_loss,
        "config": {
            "vocab_size": vocab_size,
            "block_size": block_size,
            "d_model": d_model,
            "hidden_dim": hidden_dim,
            "num_heads": num_heads,
            "num_layers": num_layers,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
        }
    }
    torch.save(checkpoint,checkpoint_path)
    print(f"Checkpoint 已保存，Global Step: {global_step}")

print("Training finished!")

#
# # 获取一个batch
# x,y = next(iter(train_loader))
# x = x.to(device)  #[B,T]
# y = y.to(device)  #[B,T]
#
# #
# first_param = next(model.parameters())
# param_before = first_param.detach().clone()
#
# # 清空梯度
# optimizer.zero_grad()
#
# # 前向传播  [B,T,T]
# logits = model(x)
#
# # 计算loss
# loss = loss_fn(
#     logits.reshape(-1,vocab_size),
#     y.reshape(-1)
# )
#
# # 反向传播
# loss.backward()
#
# # 更新参数
# optimizer.step()
#
# # 查看变化
# param_diff = (first_param.detach()-param_before).abs().max().item()
#
# print("Loss:",loss.item())
# print("参数最大变化值:",param_diff)
#
# assert param_diff>0,"模型参数未发生变化!"
# print("单词训练 step 执行成功")
