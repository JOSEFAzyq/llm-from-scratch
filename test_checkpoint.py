"""test_checkpoint module."""
import torch

from src.models.gpt import GPT

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"device: {device}")

# 加载checkpoint
checkpoint_path = "./checkpoints/latest_checkpoint.pth"

checkpoint = torch.load(
    checkpoint_path,
    map_location=device,
    weights_only=True
)

config = checkpoint["config"]

print(f"Checkpoint Epoch: {checkpoint['epoch']}")
print(f"Global Step: {checkpoint['global_step']}")
print(f"Validation Loss: {checkpoint['val_loss']:.4f}")

model = GPT(
    vocab_size=config["vocab_size"],
    d_model=config["d_model"],
    hidden_dim=config["hidden_dim"],
    num_heads=config["num_heads"],
    num_layers=config["num_layers"],
    max_seq_len=config["block_size"]
)
model = model.to(device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()
print("模型参数加载成功")

for name,param in model.state_dict().items():
    saved_param = checkpoint["model_state_dict"][name]
    assert torch.equal(param,saved_param),(f"参数不一致:{name}")

print("模型参数一致性检查通过")

