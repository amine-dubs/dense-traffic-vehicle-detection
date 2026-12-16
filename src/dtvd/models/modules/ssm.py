"""2-D selective state space model (SSM) block for global context at close to linear cost.

The selective scan follows the *state space duality* (SSD) formulation of Mamba-2
(Dao & Gu, ICML 2024): a scalar-decay-per-head SSM whose recurrence is computed chunk-wise
with matrix multiplications. Unlike the official CUDA kernels, this implementation is pure
PyTorch, so it

* runs on CPU (no GPU needed for development or edge deployment),
* is differentiable with standard autograd,
* is written as plain batched matmuls (all scan directions batched together) for good CPU speed,
* exports to ONNX (CumSum / Einsum / Trilu) for quantization and edge runtimes.

Images are flattened into token sequences along several scan directions (VMamba-style cross
scan, Liu et al. 2024) so each position receives context from the whole image.

Cost for L = H*W tokens and chunks of Q tokens: O(L*Q) inside the chunks plus O((L/Q)^2) between the chunk states.
The second term is small at our input sizes: from 640 to 1280 px (4 times the tokens) the GFLOPs of the blocks of
``yolov8n-hybrid`` grow 4.5 times. For much longer sequences, use a larger chunk.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from .common import LayerNorm2d, no_autocast

_MASKS: dict = {}


def _tril(t: int, device, diagonal: int = 0) -> torch.Tensor:
    """Cached lower-triangular boolean mask (built once per size/device)."""
    key = (t, str(device), diagonal)
    if key not in _MASKS:
        _MASKS[key] = torch.tril(torch.ones(t, t, dtype=torch.bool, device=device), diagonal)
    return _MASKS[key]


def segsum(x: torch.Tensor) -> torch.Tensor:
    """Stable segment sum: out[..., i, j] = sum_{j < t <= i} x[..., t] for i >= j, else -inf."""
    t = x.size(-1)
    x = x[..., None].expand(*x.shape, t)  # [..., i, j] = x[..., i]
    x = x.masked_fill(~_tril(t, x.device, -1), 0)
    return torch.cumsum(x, dim=-2).masked_fill(~_tril(t, x.device, 0), -torch.inf)


def ssd_scan_bhlp(x: torch.Tensor, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, chunk: int = 32) -> torch.Tensor:
    """Chunked selective scan (SSD) in head-major layout, written as plain batched matmuls (no einsum permutes).

    Computes, for every head, the recurrence
        h_t = exp(a_t) * h_{t-1} + x_t (outer) b_t,      y_t = h_t @ c_t

    Args:
        x: (B, H, L, P) inputs (already multiplied by dt).
        a: (B, H, L) log-decays (A * dt, must be <= 0).
        b: (B, L, N) input projections (shared across heads).
        c: (B, L, N) output projections (shared across heads).
        chunk: chunk length; cost is O(L * chunk + (L / chunk)^2) instead of O(L^2).

    Returns:
        y: (B, H, L, P)
    """
    bsz, heads, length, p = x.shape
    n = b.shape[-1]
    chunk = min(chunk, length)
    pad = (-length) % chunk
    if pad:  # zero padding at the end is causal-safe: it never influences earlier positions
        x = F.pad(x, (0, 0, 0, pad))
        a = F.pad(a, (0, pad))
        b = F.pad(b, (0, 0, 0, pad))
        c = F.pad(c, (0, 0, 0, pad))
    nc = x.shape[2] // chunk
    x = x.reshape(bsz, heads, nc, chunk, p)
    a = a.reshape(bsz, heads, nc, chunk)
    b = b.reshape(bsz, 1, nc, chunk, n)
    c = c.reshape(bsz, 1, nc, chunk, n)
    cs = torch.cumsum(a, dim=-1)  # chunk-local cumulative log-decay (B, H, C, L)

    # 1) intra-chunk outputs: decay[i, j] = exp(cs_i - cs_j) for i >= j (as in the Mamba-2 kernels)
    diff = (cs[..., :, None] - cs[..., None, :]).masked_fill(~_tril(chunk, x.device), -torch.inf)
    y = ((c @ b.transpose(-1, -2)) * torch.exp(diff)) @ x  # (B, H, C, L, P)

    if nc > 1:
        # 2) final state of every chunk
        xd = x * torch.exp(cs[..., -1:] - cs)[..., None]
        states = xd.transpose(-1, -2) @ b  # (B, H, C, P, N)
        # 3) inter-chunk recurrence on the (few) chunk states - exact segment sums here (long range)
        states = torch.cat([torch.zeros_like(states[:, :, :1]), states], 2).reshape(bsz, heads, nc + 1, p * n)
        decay_chunk = torch.exp(segsum(F.pad(cs[..., -1], (1, 0))))  # (B, H, C+1, C+1)
        states = (decay_chunk @ states)[:, :, :-1].reshape(bsz, heads, nc, p, n)  # state entering each chunk
        # 4) contribution of the carried-in state to every position
        y = y + (c @ states.transpose(-1, -2)) * torch.exp(cs)[..., None]
    return y.reshape(bsz, heads, nc * chunk, p)[:, :, :length]


def ssd_scan(x: torch.Tensor, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, chunk: int = 32) -> torch.Tensor:
    """Sequence-major wrapper of :func:`ssd_scan_bhlp`: x (B, L, H, P), a (B, L, H), b/c (B, L, N) -> (B, L, H, P)."""
    y = ssd_scan_bhlp(x.permute(0, 2, 1, 3), a.transpose(1, 2), b, c, chunk)
    return y.permute(0, 2, 1, 3)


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
        head_dim: channels per SSM head (each head has its own decay rate). 64 = Mamba-2 default; fewer heads
            also means smaller intra-chunk decay matrices (measured fastest on CPU together with chunk=32).
        directions: number of scan directions (1, 2 or 4). 2 = forward/backward row scan,
            4 adds column scans (VMamba cross-scan).
        chunk: chunk length of the SSD algorithm (32 measured fastest on CPU for 400-6400 tokens).
        d_conv: depthwise conv kernel (local mixing before the scan).
        ffn_ratio: optional FFN after the SSM (0 disables it to stay lightweight).
        downsample: run the scan on an average-pooled grid (2 -> 4x fewer tokens) and upsample the result;
            recommended on high-resolution maps (P3/P2) where the scan otherwise dominates CPU latency.
    """

    def __init__(
        self,
        c: int,
        d_state: int = 16,
        expand: float = 1.0,
        head_dim: int = 64,
        directions: int = 2,
        chunk: int = 32,
        d_conv: int = 3,
        ffn_ratio: float = 0.0,
        dt_min: float = 1e-3,
        dt_max: float = 1e-1,
        downsample: int = 1,
    ):
        super().__init__()
        assert directions in {1, 2, 4}, "directions must be 1, 2 or 4"
        self.downsample = int(downsample)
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

    def delta(self, x: torch.Tensor) -> torch.Tensor:
        """Residual branch: forward(x) = x + delta(x)."""
        if getattr(self, "downsample", 1) > 1:  # getattr: checkpoints pickled before this option existed
            # global context computed on a pooled grid (downsample^2 fewer tokens), upsampled back;
            # full-resolution detail is kept by the residual path (cf. spatial-reduction attention, PVT)
            ctx = self._mix(F.avg_pool2d(x, self.downsample, ceil_mode=True))
            d = F.interpolate(ctx, size=x.shape[-2:], mode="bilinear", align_corners=False)
        else:
            d = self._mix(x)
        if self.ffn is not None:
            d = d + self.ffn(self.norm2(x + d))
        return d

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.delta(x)

    def _mix(self, x: torch.Tensor) -> torch.Tensor:
        """SSM token mixing: returns the residual branch (B, C, H, W)."""
        bsz, _, h, w = x.shape
        length, n, nh = h * w, self.d_state, self.heads
        u, z = self.in_proj(self.norm(x)).chunk(2, 1)
        u = F.silu(self.dwconv(u)).flatten(2).transpose(1, 2)  # (B, L, D) row-major tokens
        z = z.flatten(2).transpose(1, 2)
        proj = self.x_proj(u)  # per-token projections, computed once for all directions

        with no_autocast(x.device.type):
            u32, proj = u.float(), proj.float()
            w_k = 2 * n + nh
            # all scan directions are processed as one batch (K*B sequences) -> one set of large matmuls
            uk = torch.cat([_to_direction(u32, k, h, w) for k in range(self.k)], 0)  # (K*B, L, D)
            pk = torch.cat([_to_direction(proj[..., k * w_k : (k + 1) * w_k], k, h, w) for k in range(self.k)], 0)
            bk, ck, dtk = pk.split([n, n, nh], dim=-1)
            dt = F.softplus(dtk + self.dt_bias.float().repeat_interleave(bsz, 0)[:, None, :])  # (K*B, L, H)
            a = -torch.exp(self.A_log.float()).repeat_interleave(bsz, 0)[:, None, :] * dt
            xk = (uk.view(self.k * bsz, length, nh, self.head_dim) * dt[..., None]).permute(0, 2, 1, 3)
            yk = ssd_scan_bhlp(xk, a.transpose(1, 2), bk, ck, self.chunk)  # (K*B, H, L, P)
            yk = yk.permute(0, 2, 1, 3).reshape(self.k * bsz, length, self.d_inner)
            y = u32 * self.D.float()
            for k in range(self.k):
                y = y + _from_direction(yk[k * bsz : (k + 1) * bsz], k, h, w)

        y = self.out_norm(y.to(u.dtype)) * F.silu(z)
        return self.out_proj(y.transpose(1, 2).reshape(bsz, self.d_inner, h, w))
