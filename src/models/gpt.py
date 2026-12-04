"""gpt module."""

import torch
import torch.nn as nn

from src.models.transformer import Transformer


class GPT(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        hidden_dim: int,
        num_heads: int,
        num_layers: int,
        max_seq_len: int,
        ffn_type: str = "relu",
    ):
        super().__init__()
        self.max_seq_len = max_seq_len

        self.embedding = nn.Embedding(vocab_size, d_model)
        self.position_encoding = nn.Embedding(max_seq_len, d_model)
        self.transformer = Transformer(
            d_model=d_model,
            hidden_model=hidden_dim,
            num_heads=num_heads,
            num_layer=num_layers,
            ffn_type=ffn_type,
        )
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(self, x: torch.Tensor):
        # 输入: [B,T]
        B, T = x.shape

        if T > self.max_seq_len:
            raise ValueError(
                f"Sequence length {T} exceeds max_seq_len {self.max_seq_len}"
            )

        # 嵌入  [B,T,D]
        x = self.embedding(x)

        # 位置编码 [B,T,D]
        position = torch.arange(T, device=x.device)
        pe = self.position_encoding(position)

        # 加入位置编码 [B,T,D]
        x += pe

        # 输出预测  [B,T,D]  => [B,T,D]
        x = self.transformer(x)

        # 转换token  [B,T,D] => [B,T,V]
        logits = self.lm_head(x)
        return logits
