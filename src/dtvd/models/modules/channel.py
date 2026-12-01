"""Channel recalibration and context-aware channel modules.

All modules map (B, C, H, W) -> (B, C, H, W) and take the channel count as first argument,
so they can be inserted after any layer of a detector by :mod:`dtvd.models.builder`.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from .common import LayerNorm2d


class SE(nn.Module):
    """Squeeze-and-Excitation (Hu et al., CVPR 2018)."""

    def __init__(self, c: int, reduction: int = 16):
        super().__init__()
        hidden = max(8, c // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c, hidden, 1),
            nn.SiLU(),
            nn.Conv2d(hidden, c, 1),
            nn.Sigmoid(),
        )

    def gate(self, x: torch.Tensor) -> torch.Tensor:
        """Per-channel weights (B, C, 1, 1): forward(x) = x * gate(x)."""
        return self.fc(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gate(x)


class ECA(nn.Module):
    """Efficient Channel Attention (Wang et al., CVPR 2020): 1-D conv across channels, no dimensionality reduction."""

    def __init__(self, c: int, k: int | None = None, gamma: int = 2, b: int = 1):
        super().__init__()
        if k is None:
            t = int(abs((math.log2(c) + b) / gamma))
            k = t if t % 2 else t + 1
        k = max(3, k)
        self.conv = nn.Conv1d(1, 1, k, padding=k // 2, bias=False)

    def gate(self, x: torch.Tensor) -> torch.Tensor:
        """Per-channel weights (B, C, 1, 1): forward(x) = x * gate(x)."""
        y = x.mean((2, 3)).unsqueeze(1)  # (B, 1, C)
        return self.conv(y).squeeze(1).sigmoid()[:, :, None, None]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gate(x)


class CBAM(nn.Module):
    """Convolutional Block Attention Module (Woo et al., ECCV 2018): channel then spatial attention."""

    def __init__(self, c: int, reduction: int = 16, k: int = 7):
        super().__init__()
        hidden = max(8, c // reduction)
        self.mlp = nn.Sequential(nn.Conv2d(c, hidden, 1), nn.SiLU(), nn.Conv2d(hidden, c, 1))
        self.spatial = nn.Conv2d(2, 1, k, padding=k // 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ca = self.mlp(x.mean((2, 3), keepdim=True)) + self.mlp(x.amax((2, 3), keepdim=True))
        x = x * ca.sigmoid()
        sa = self.spatial(torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], 1))
        return x * sa.sigmoid()


class GCBlock(nn.Module):
    """Global Context block (Cao et al., GCNet 2019): context-aware channel transform.

    A softmax attention pool gathers one global context vector per image (O(HW), not O(HW^2)),
    which is transformed by a bottleneck and *added* to every position. This injects scene-level
    context (e.g. traffic density, road layout) into local features at negligible cost.
    """

    def __init__(self, c: int, ratio: float = 0.25):
        super().__init__()
        hidden = max(8, int(c * ratio))
        self.mask = nn.Conv2d(c, 1, 1)
        self.transform = nn.Sequential(
            nn.Conv2d(c, hidden, 1),
            LayerNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, c, 1),
        )

    def delta(self, x: torch.Tensor) -> torch.Tensor:
        """Residual branch (B, C, 1, 1), broadcast over positions: forward(x) = x + delta(x)."""
        b, c, h, w = x.shape
        attn = self.mask(x).view(b, 1, h * w).softmax(-1)  # (B, 1, HW)
        ctx = torch.bmm(x.view(b, c, h * w), attn.transpose(1, 2)).view(b, c, 1, 1)
        return self.transform(ctx)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.delta(x)
