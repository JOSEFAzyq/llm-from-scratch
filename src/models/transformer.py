import torch
import torch.nn as nn

from train.src.models.transformer_block import TransformerBlock


class Transformer(nn.Module):
    def __init__(self,d_model:int,hidden_model:int,num_heads:int,num_layer):
        super().__init__()
        self.block_list = nn.ModuleList([TransformerBlock(d_model=d_model,hidden_model=hidden_model,num_heads=num_heads) for _ in range(num_layer)])

    def forward(self,x:torch.Tensor):
        for block in self.block_list:
            x = block(x)
        return x
