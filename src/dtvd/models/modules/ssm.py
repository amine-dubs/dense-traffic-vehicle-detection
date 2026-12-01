"""2-D selective state space model (SSM) block for global context at linear cost.

The selective scan follows the *state space duality* (SSD) formulation of Mamba-2
(Dao & Gu, ICML 2024): a scalar-decay-per-head SSM whose recurrence is computed chunk-wise
with matrix multiplications. Unlike the official CUDA kernels, this implementation is pure
PyTorch, so it

* runs on CPU (no GPU needed for development or edge deployment),
* is differentiable with standard autograd,
* exports to ONNX (CumSum / Einsum / Trilu) for quantization and edge runtimes.

Images are flattened into token sequences along several scan directions (VMamba-style cross
scan, Liu et al. 2024) so each position receives context from the whole image in O(H*W) time,
which is what disambiguates heavily occluded vehicles in dense scenes.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from .common import LayerNorm2d, no_autocast


def segsum(x: torch.Tensor) -> torch.Tensor:
    """Stable segment sum: out[..., i, j] = sum_{j < t <= i} x[..., t] for i >= j, else -inf."""
    t = x.size(-1)
    x = x[..., None].expand(*x.shape, t)  # [..., i, j] = x[..., i]
    mask = torch.tril(torch.ones(t, t, dtype=torch.bool, device=x.device), diagonal=-1)
    x = x.masked_fill(~mask, 0)
    x_segsum = torch.cumsum(x, dim=-2)
    mask = torch.tril(torch.ones(t, t, dtype=torch.bool, device=x.device), diagonal=0)
    return x_segsum.masked_fill(~mask, -torch.inf)


def ssd_scan(x: torch.Tensor, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, chunk: int = 64) -> torch.Tensor:
    """Chunked selective scan (SSD).

    Computes, for every head, the recurrence
        h_t = exp(a_t) * h_{t-1} + x_t (outer) b_t,      y_t = h_t @ c_t

    Args:
        x: (B, L, H, P) inputs (already multiplied by dt).
        a: (B, L, H) log-decays (A * dt, must be <= 0).
        b: (B, L, N) input projections (shared across heads).
        c: (B, L, N) output projections (shared across heads).
        chunk: chunk length; cost is O(L * chunk) instead of O(L^2).

    Returns:
        y: (B, L, H, P)
    """
    bsz, length, heads, p = x.shape
    pad = (-length) % chunk
    if pad:  # zero padding at the end is causal-safe: it never influences earlier positions
        x = F.pad(x, (0, 0, 0, 0, 0, pad))
        a = F.pad(a, (0, 0, 0, pad))
        b = F.pad(b, (0, 0, 0, pad))
        c = F.pad(c, (0, 0, 0, pad))
    nc = x.shape[1] // chunk
    x = x.reshape(bsz, nc, chunk, heads, p)
    b = b.reshape(bsz, nc, chunk, -1)
    c = c.reshape(bsz, nc, chunk, -1)
    a = a.reshape(bsz, nc, chunk, heads).permute(0, 3, 1, 2)  # (B, H, C, L)
    a_cumsum = torch.cumsum(a, dim=-1)

    # 1) intra-chunk outputs (quadratic only inside a chunk)
    decay = torch.exp(segsum(a))  # (B, H, C, L, S)
    cb = torch.einsum("bcln,bcsn->bcls", c, b)  # (B, C, L, S)
    y_diag = torch.einsum("bhcls,bcshp->bclhp", cb[:, None] * decay, x)

    # 2) final state of every chunk
    decay_states = torch.exp(a_cumsum[..., -1:] - a_cumsum)  # (B, H, C, L)
    xd = x * decay_states.permute(0, 2, 3, 1)[..., None]  # (B, C, L, H, P)
    states = torch.einsum("bcln,bclhp->bchpn", b, xd)  # (B, C, H, P, N)

    # 3) inter-chunk recurrence on the (few) chunk states
    states = torch.cat([torch.zeros_like(states[:, :1]), states], dim=1)
    decay_chunk = torch.exp(segsum(F.pad(a_cumsum[..., -1], (1, 0))))  # (B, H, C+1, C+1)
    states = torch.einsum("bhzc,bchpn->bzhpn", decay_chunk, states)[:, :-1]

    # 4) contribution of the carried-in state to every position
    y_off = torch.einsum("bcln,bchpn->bclhp", c, states) * torch.exp(a_cumsum).permute(0, 2, 3, 1)[..., None]
    y = (y_diag + y_off).reshape(bsz, nc * chunk, heads, p)
    return y[:, :length]


def ssd_scan_reference(x, a, b, c):
    """Naive sequential recurrence used to unit-test :func:`ssd_scan`."""
    bsz, length, heads, p = x.shape
    h = x.new_zeros(bsz, heads, p, b.shape[-1])
    ys = []
    for t in range(length):
        h = torch.exp(a[:, t])[..., None, None] * h + x[:, t, :, :, None] * b[:, t, None, None, :]
        ys.append(torch.einsum("bhpn,bn->bhp", h, c[:, t]))
    return torch.stack(ys, 1)


def _to_direction(t: torch.Tensor, k: int, h: int, w: int) -> torch.Tensor:
    """Reorder (B, L, D) row-major tokens into scan direction k (0: row, 1: row reversed, 2: column, 3: column reversed)."""
    if k >= 2:
        t = t.view(t.shape[0], h, w, -1).transpose(1, 2).reshape(t.shape[0], h * w, -1)
    if k % 2 == 1:
        t = t.flip(1)
    return t


def _from_direction(t: torch.Tensor, k: int, h: int, w: int) -> torch.Tensor:
    """Inverse of :func:`_to_direction`."""
    if k % 2 == 1:
        t = t.flip(1)
    if k >= 2:
        t = t.view(t.shape[0], w, h, -1).transpose(1, 2).reshape(t.shape[0], h * w, -1)
    return t


class SS2D(nn.Module):
    """Selective-scan 2-D block (Mamba-2 SSD core + multi-direction cross scan).

    x -> LN -> 1x1 (u, z) -> DWConv+SiLU(u) -> SSD scans over K directions -> LN * SiLU(z) -> 1x1 -> + x

    Args:
        c: channels.
        d_state: SSM state size N.
        expand: inner width = expand * c.
        head_dim: channels per SSM head (each head has its own decay rate).
        directions: number of scan directions (1, 2 or 4). 2 = forward/backward row scan,
            4 adds column scans (VMamba cross-scan).
        chunk: chunk length of the SSD algorithm.
        d_conv: depthwise conv kernel (local mixing before the scan).
        ffn_ratio: optional FFN after the SSM (0 disables it to stay lightweight).
    """

    def __init__(
        self,
        c: int,
        d_state: int = 16,
        expand: float = 1.0,
        head_dim: int = 32,
        directions: int = 2,
        chunk: int = 64,
        d_conv: int = 3,
        ffn_ratio: float = 0.0,
        dt_min: float = 1e-3,
        dt_max: float = 1e-1,
    ):
        super().__init__()
        assert directions in {1, 2, 4}, "directions must be 1, 2 or 4"
        d_inner = max(head_dim, int(c * expand) // head_dim * head_dim)
        self.d_inner, self.d_state, self.head_dim = d_inner, d_state, head_dim
        self.heads, self.k, self.chunk = d_inner // head_dim, directions, chunk

        self.norm = LayerNorm2d(c)
        self.in_proj = nn.Conv2d(c, 2 * d_inner, 1, bias=False)
        self.dwconv = nn.Conv2d(d_inner, d_inner, d_conv, padding=d_conv // 2, groups=d_inner)
        self.x_proj = nn.Linear(d_inner, directions * (2 * d_state + self.heads), bias=False)

        # dt bias initialised so softplus(dt_bias) ~ LogUniform[dt_min, dt_max] (Mamba init)
        dt = torch.exp(torch.rand(directions, self.heads) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.A_log = nn.Parameter(torch.log(torch.empty(directions, self.heads).uniform_(1, 16)))
        self.D = nn.Parameter(torch.ones(d_inner))

        self.out_norm = nn.LayerNorm(d_inner)
        self.out_proj = nn.Conv2d(d_inner, c, 1, bias=False)
        self.ffn = None
        if ffn_ratio > 0:
            hidden = int(c * ffn_ratio)
            self.norm2 = LayerNorm2d(c)
            self.ffn = nn.Sequential(nn.Conv2d(c, hidden, 1), nn.GELU(), nn.Conv2d(hidden, c, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, _, h, w = x.shape
        length, n, nh = h * w, self.d_state, self.heads
        u, z = self.in_proj(self.norm(x)).chunk(2, 1)
        u = F.silu(self.dwconv(u)).flatten(2).transpose(1, 2)  # (B, L, D) row-major tokens
        z = z.flatten(2).transpose(1, 2)
        proj = self.x_proj(u)  # per-token projections, computed once for all directions

        with no_autocast(x.device.type):
            u32, proj = u.float(), proj.float()
            y = torch.zeros_like(u32)
            for k in range(self.k):
                p = proj[..., k * (2 * n + nh) : (k + 1) * (2 * n + nh)]
                uk, pk = _to_direction(u32, k, h, w), _to_direction(p, k, h, w)
                bk, ck, dtk = pk.split([n, n, nh], dim=-1)
                dt = F.softplus(dtk + self.dt_bias[k].float())  # (B, L, H)
                a = -torch.exp(self.A_log[k].float()) * dt  # (B, L, H) log-decay
                xk = uk.view(bsz, length, nh, self.head_dim) * dt[..., None]
                yk = ssd_scan(xk, a, bk, ck, self.chunk).reshape(bsz, length, self.d_inner)
                y = y + _from_direction(yk, k, h, w)
            y = y + u32 * self.D.float()

        y = self.out_norm(y.to(u.dtype)) * F.silu(z)
        x = x + self.out_proj(y.transpose(1, 2).reshape(bsz, self.d_inner, h, w))
        if self.ffn is not None:
            x = x + self.ffn(self.norm2(x))
        return x
