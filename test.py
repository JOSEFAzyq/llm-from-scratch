"""test module."""
from numpy import int16
import torch

from train.src.models.gpt import GPT

vocab_size = 20
d_model = 4
hidden_dim = 6
num_heads = 2
num_layer = 2
max_seq_len = 12

gpt = GPT(
    vocab_size=vocab_size,
    d_model=d_model,
    hidden_dim=hidden_dim,
    num_heads=num_heads,
    num_layers=num_layer,
    max_seq_len=max_seq_len)


batch_size  = 2
max_seq_len = 4
x = torch.randint(0,vocab_size,[batch_size,max_seq_len])

print("before",x.shape)
x = gpt(x)
print("after",x.shape)

