import torch
import torch.nn as nn

from src.models.transformer_block import TransformerBlock


class Transformer(nn.Module):
    def __init__(self,d_model:int,hidden_model:int,num_heads:int,num_layer,ffn_type:str = "relu"):
        super().__init__()
        self.block_list = nn.ModuleList([TransformerBlock(d_model=d_model,hidden_model=hidden_model,num_heads=num_heads,ffn_type=ffn_type) for _ in range(num_layer)])
        # 增加最终归一
        self.ln_f = nn.LayerNorm(d_model)

    def forward(self,x:torch.Tensor):
        for block in self.block_list:
            x = block(x)
        return self.ln_f(x)
