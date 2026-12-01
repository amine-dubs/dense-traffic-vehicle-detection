"""Efficient (linear-complexity) attention for global token mixing."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .common import LayerNorm2d, no_autocast


class LinearAttention2D(nn.Module):
    """ReLU linear attention block (in the style of EfficientViT, Cai et al., ICCV 2023).

    Softmax attention costs O(N^2) in the number of tokens N = H*W. Replacing the softmax kernel
    with ReLU feature maps lets us compute (K^T V) first, giving O(N * d^2) cost, so global
    context can be modelled even on the high-resolution P3 feature map used for small vehicles.

    Block: x + Proj(LinAttn(DWConv(QKV(LN(x)))))  [+ x + FFN(LN(x)) if ffn_ratio > 0]
    """

    def __init__(self, c: int, head_dim: int = 32, expand: float = 1.0, ffn_ratio: float = 0.0, eps: float = 1e-6):
        super().__init__()
        inner = max(head_dim, int(c * expand) // head_dim * head_dim)
        self.heads, self.head_dim, self.inner, self.eps = inner // head_dim, head_dim, inner, eps
        self.norm1 = LayerNorm2d(c)
        self.qkv = nn.Conv2d(c, 3 * inner, 1, bias=False)
        # depthwise conv aggregates local neighbourhoods into q/k/v (EfficientViT multi-scale token aggregation)
        self.qkv_dw = nn.Conv2d(3 * inner, 3 * inner, 3, padding=1, groups=3 * inner, bias=False)
        self.proj = nn.Conv2d(inner, c, 1)
        self.ffn = None
        if ffn_ratio > 0:
            hidden = int(c * ffn_ratio)
            self.norm2 = LayerNorm2d(c)
            self.ffn = nn.Sequential(
                nn.Conv2d(c, hidden, 1),
                nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden),
                nn.GELU(),
                nn.Conv2d(hidden, c, 1),
            )

    def delta(self, x: torch.Tensor) -> torch.Tensor:
        """Residual branch: forward(x) = x + delta(x)."""
        b, _, h, w = x.shape
        n = h * w
        qkv = self.qkv_dw(self.qkv(self.norm1(x)))
        with no_autocast(x.device.type):
            q, k, v = qkv.float().view(b, 3, self.heads, self.head_dim, n).unbind(1)  # (B, heads, d, N)
            q, k = F.relu(q), F.relu(k)
            kv = k @ v.transpose(-1, -2)  # (B, heads, d_k, d_v)
            num = kv.transpose(-1, -2) @ q  # (B, heads, d_v, N)
            den = k.sum(-1, keepdim=True).transpose(-1, -2) @ q  # (B, heads, 1, N)
            out = num / (den + self.eps)
        d = self.proj(out.to(x.dtype).reshape(b, self.inner, h, w))
        if self.ffn is not None:
            d = d + self.ffn(self.norm2(x + d))
        return d

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.delta(x)
