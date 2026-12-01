"""Small building blocks shared by the hybrid modules."""

from __future__ import annotations

import torch
from torch import nn


class LayerNorm2d(nn.Module):
    """LayerNorm over the channel dimension of a (B, C, H, W) tensor (per spatial position).

    Written with plain tensor ops so it exports cleanly to ONNX and quantizes well.
    """

    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


def no_autocast(device_type: str):
    """Context manager that disables autocast, used around numerically sensitive ops (exp/cumsum/division)."""
    if device_type not in {"cuda", "cpu", "xpu", "mps"}:
        device_type = "cpu"
    return torch.autocast(device_type=device_type, enabled=False)
