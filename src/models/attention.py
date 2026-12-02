"""attention module."""
import torch
import torch.nn as nn
import torch.nn.functional as F
class MultiHeadAttention(nn.Module):
    def __init__(self,d_model:int,num_heads:int) -> None:
        super().__init__()

        self.d_model = d_model
        self.num_heads = num_heads
        assert d_model%num_heads == 0
        self.head_dim =  d_model//num_heads

        self.proj_wq = nn.Linear(d_model,d_model)
        self.proj_wk = nn.Linear(d_model,d_model)
        self.proj_wv = nn.Linear(d_model,d_model)
        self.proj_out = nn.Linear(d_model,d_model)


    # x:[B,T,D]
    def forward(self,x:torch.Tensor):
        # 原始输入 [B,T,D]
        B,T,D = x.shape

        # qkv计算   [B,T,D] @ [D,D]  =  [B,T,D]
        # 先计算QKV,再转多头
        Q:torch.Tensor = self.proj_wq(x)
        K:torch.Tensor = self.proj_wk(x)
        V:torch.Tensor = self.proj_wv(x)

        # QKV 转多头   [B,T,D] =>  [B,T,H,HD] =>   [B,H,T,HD]
        Q= Q.reshape(B,T,self.num_heads,self.head_dim).transpose(1,2)
        K= K.reshape(B,T,self.num_heads,self.head_dim).transpose(1,2)
        V= V.reshape(B,T,self.num_heads,self.head_dim).transpose(1,2)

        # 计算分数 [B,H,T,HD] @ [B,H,HD,T] => [B,H,T,T]
        scores = Q @ K.transpose(-1,-2)

        # scaling [B,H,T,T]
        scores = scores.div(self.head_dim ** 0.5)

        # 掩码  [B,H,T,T] 三角掩码 [T,T] => [B,H,T,T]
        mask = torch.triu(torch.ones(T,T,device=x.device),diagonal=1).bool()  # [T,T]
        scores = scores.masked_fill(mask,float("-inf")) # [B,H,T,T]
        # 计算概率  [B,H,T,T]
        weights = F.softmax(scores,-1)

        # 提取内容  [B,H,T,T] @ [B,H,T,HD] = [B,H,T,HD]
        output = weights @ V

        # 还原   [B,H,T,HD] => [B,T,H,HD]  => [B,H,D]
        output = output.transpose(1,2).reshape(B,T,D)

        # 输出
        return self.proj_out(output)
