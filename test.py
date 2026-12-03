"""test module."""
import torch
import torch.nn.functional as F

from src.models.gpt import GPT

vocab_size = 20
d_model = 4
hidden_dim = 6
num_heads = 2
num_layer = 2
max_seq_len = 12
batch_size  = 2
max_seq_len = 4

loss = F.cross_entropy

gpt = GPT(
    vocab_size=vocab_size,
    d_model=d_model,
    hidden_dim=hidden_dim,
    num_heads=num_heads,
    num_layers=num_layer,
    max_seq_len=max_seq_len)

transformer_params = [
    name for name,param in gpt.named_parameters()
    if name.startswith("transformer.")
]

print("Transformer 参数数量:", len(transformer_params))

assert len(transformer_params) > 0

targets = torch.randint(0,vocab_size,[batch_size,max_seq_len])

x = torch.randint(0,vocab_size,[batch_size,max_seq_len])

logits = gpt(x)

loss = loss(
    logits.reshape(-1,vocab_size),
    targets.reshape(-1)
)

gpt.zero_grad()
loss.backward()

for name,param in gpt.named_parameters():
    if name.startswith("transformer."):
        assert param.grad is not None,name

print("Loss:", loss.item())
print("Transformer 梯度检查通过")
