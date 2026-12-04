"""evaluate_compare module."""
import torch
import config
import torch.nn as nn
import numpy as np

from src.models.gpt import GPT


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

VAL_PATH = config.VAL_FIX_DATA_PATH

CHECKPOINTS = {
    "V3-A": "./checkpoints/model_v3a/latest_checkpoint.pth",
    "V3-B": "./checkpoints/model_v3b/baseline_v3b_40000.pth",
}

BATCH_SIZE = 16

# 加载固定验证集
val_data = np.load(VAL_PATH)

X = torch.from_numpy(val_data["X"]).long()
Y = torch.from_numpy(val_data["Y"]).long()

loss_fn = nn.CrossEntropyLoss()


def evaluate_checkpoint(name, checkpoint_path):
    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True,
    )

    config = checkpoint["config"]

    # V3-A 没有保存 ffn_type 时，默认使用 relu
    ffn_type = config.get("ffn_type", "relu")

    model = GPT(
        vocab_size=config["vocab_size"],
        d_model=config["d_model"],
        hidden_dim=config["hidden_dim"],
        num_heads=config["num_heads"],
        num_layers=config["num_layers"],
        max_seq_len=config["block_size"],
        ffn_type=ffn_type,
    ).to(DEVICE)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    total_loss = 0.0
    total_tokens = 0

    with torch.inference_mode():
        for start in range(0, len(X), BATCH_SIZE):
            x = X[start:start + BATCH_SIZE].to(DEVICE)
            y = Y[start:start + BATCH_SIZE].to(DEVICE)

            logits = model(x)

            loss = loss_fn(
                logits.reshape(-1, logits.size(-1)),
                y.reshape(-1),
            )

            token_count = y.numel()
            total_loss += loss.item() * token_count
            total_tokens += token_count

    avg_loss = total_loss / total_tokens

    print(f"{name}:")
    print(f"  Global Step: {checkpoint['global_step']}")
    print(f"  FFN Type: {ffn_type}")
    print(f"  Validation Loss: {avg_loss:.6f}")

    del model
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    return avg_loss


results = {}

for name, path in CHECKPOINTS.items():
    results[name] = evaluate_checkpoint(name, path)

print("\n========== 对比结果 ==========")
print(f"V3-A: {results['V3-A']:.6f}")
print(f"V3-B: {results['V3-B']:.6f}")

improvement = (
    results["V3-A"] - results["V3-B"]
) / results["V3-A"] * 100

print(f"V3-B 相对 V3-A 的 Loss 变化: {improvement:.2f}%")
