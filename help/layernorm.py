"""layernorm module."""
import torch
import torch.nn as nn
class LayerNorm(nn.Module):
 def __init__(self,d_model:int,eps:float = 1e-5):
     super().__init()
     self.eps =eps
     self.w = nn.Parameter(torch.ones(d_model))
     self.b = nn.Parameter(torch.ones(d_model))

def forward(self,x:torch.Tensor):
    # x [B,T,D]

    # 计算均值
    mean = x.mean(dim=-1,keepdim=True)

    # 计算方差
    var = ((x-mean)**2).mean(dim=-1,keepdim=True)

    # 归一化
    x_hat = (x - mean) / torch.sqrt(var+self.eps)

    # 可学习缩放和偏移
    return x_hat*self.w + self.b
