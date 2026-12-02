"""transformer_block module."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from train.src.models.feed_forward import FeedForward
from train.src.models.attention import MultiHeadAttention

class TransformerBlock(nn.Module):
    def __init__(self,d_model:int,hidden_model:int,num_heads:int):
        super().__init__()
        self.attention = MultiHeadAttention(d_model=d_model,num_heads=num_heads)
        self.ff = FeedForward(d_model=d_model,hidden_model=hidden_model)
        self.ln_1 = nn.LayerNorm(d_model)
        self.ln_2 = nn.LayerNorm(d_model)

    def forward(self,x:torch.Tensor):
        # 注意力机制 + 残值连接 + 输入归一化
        x = x + self.attention(self.ln_1(x))

        # 前馈 + pre-ln
        x = x + self.ff(self.ln_2(x))
        return x
        
