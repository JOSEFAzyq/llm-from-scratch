"""inspect_optimizer module."""
import torch

from src.models.gpt import GPT

checkpoint_path = "./checkpoints/model_v3a/latest_checkpoint.pth"

device = torch.device("cpu")

checkpoint = torch.load(
    checkpoint_path,
    map_location=device,
    weights_only=True,
)

config = checkpoint["config"]

model = GPT(
    vocab_size=config["vocab_size"],
    d_model=config["d_model"],
    hidden_dim=config["hidden_dim"],
    num_heads=config["num_heads"],
    num_layers=config["num_layers"],
    max_seq_len=config["block_size"],
    ffn_type=config.get("ffn_type", "relu"),
)

model.load_state_dict(checkpoint["model_state_dict"])

optimizer_state = checkpoint["optimizer_state_dict"]

named_params = list(model.named_parameters())

for group_index, group in enumerate(optimizer_state["param_groups"]):
    print(f"\nOptimizer Group: {group_index}")

    for param_id, (name, param) in zip(
        group["params"],
        named_params,
    ):
        state = optimizer_state["state"].get(param_id, {})
        exp_avg = state.get("exp_avg")

        if exp_avg is None:
            continue

        if exp_avg.shape != param.shape:
            print("发现 Shape 不匹配：")
            print("参数名称:", name)
            print("模型参数 Shape:", tuple(param.shape))
            print("优化器 exp_avg Shape:", tuple(exp_avg.shape))
