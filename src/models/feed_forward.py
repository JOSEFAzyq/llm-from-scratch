"""feed_forward module."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FeedForward(nn.Module):
    def __init__(self, d_model: int, hidden_model: int) -> None:
        super().__init__()
        self.ff_1 = nn.Linear(d_model, hidden_model)
        self.ff_2 = nn.Linear(hidden_model, d_model)

    def forward(self, x: torch.Tensor):
        return self.ff_2(F.relu(self.ff_1(x)))


class SwiGLUFeedForward(nn.Module):
    def __init__(self, d_model: int, hidden_model: int) -> None:
        super().__init__()

        self.w_gate = nn.Linear(d_model, hidden_model)
        self.w_up = nn.Linear(d_model, hidden_model)
        self.w_down = nn.Linear(hidden_model, d_model)

    def forward(self, x: torch.Tensor):
        gate = F.silu(self.w_gate(x))
        up = self.w_up(x)

        x = gate * up

        return self.w_down(x)
