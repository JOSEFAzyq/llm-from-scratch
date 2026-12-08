"""rms_norm module."""

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    def __init__(
        self,
        d_model: int,
        eps: float = 1e-5
    ):
        super().__init__()

        self.eps = eps

        # TODO: 定义可学习参数 weight
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor):

        # x: [B, T, D]

        # 1. 保存原始 dtype
        input_dtype = x.dtype

        # 2. 转换为 FP32
        x = x.float()

        # 3. 计算平方均值 [B,T,1]
        mean_square = x.square().mean(dim=-1,keepdim=True)

        # 4. 使用 rsqrt 进行归一化
        x_hat = x * torch.rsqrt(mean_square + self.eps)

        # 5. 可学习缩放
        output = x_hat * self.weight

        # 6. 恢复原始精度
        return output.to(input_dtype)


x = torch.randn(16, 128, 256)

my_norm = RMSNorm(256)

torch_norm = nn.RMSNorm(256, eps=1e-5)

y1 = my_norm(x)
y2 = torch_norm(x)

print("输出维度:", y1.shape)

print("参数量:", sum(
    p.numel() for p in my_norm.parameters()
))

print("结果是否一致:", torch.allclose(
    y1, y2, atol=1e-6
))
