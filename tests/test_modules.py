import math

import pytest
import torch

from dtvd.models.builder import InsertedBlock
from dtvd.models.modules import MODULES, SS2D, ssd_scan, ssd_scan_reference
from dtvd.models.modules.ssm import _from_direction, _to_direction


@pytest.mark.parametrize("length,chunk", [(37, 8), (64, 16), (100, 64), (5, 64)])
def test_ssd_matches_sequential_recurrence(length, chunk):
    b, h, p, n = 2, 3, 4, 8
    x = torch.randn(b, length, h, p, dtype=torch.float64)
    a = -torch.rand(b, length, h, dtype=torch.float64)
    bb = torch.randn(b, length, n, dtype=torch.float64)
    cc = torch.randn(b, length, n, dtype=torch.float64)
    torch.testing.assert_close(ssd_scan(x, a, bb, cc, chunk), ssd_scan_reference(x, a, bb, cc))


@pytest.mark.parametrize("k", [0, 1, 2, 3])
def test_scan_directions_are_invertible(k):
    t = torch.randn(2, 6 * 5, 7)
    assert torch.equal(_from_direction(_to_direction(t, k, 6, 5), k, 6, 5), t)


@pytest.mark.parametrize("name", sorted(MODULES))
def test_modules_keep_shape_and_backprop(name):
    m = MODULES[name](64)
    x = torch.randn(2, 64, 13, 17, requires_grad=True)
    y = m(x)
    assert y.shape == x.shape
    y.square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_ss2d_is_global():
    """With slow decay, a perturbation in one corner reaches the opposite corner (long-range path exists).

    At random init the per-head decay rate may already forget over ~150 tokens; how far the
    memory reaches is learned through dt / A during training.
    """
    m = SS2D(32, directions=4).eval()
    m.A_log.data.fill_(math.log(1e-3))
    x = torch.randn(1, 32, 12, 12)
    x2 = x.clone()
    x2[..., 0, 0] += 3 * torch.randn(1, 32)  # random direction: a constant shift would be removed by LayerNorm
    with torch.no_grad():
        d = (m(x2) - m(x))[..., -1, -1].abs().max()
    assert d > 1e-6


def test_inserted_block_is_identity_at_init():
    blk = InsertedBlock(MODULES["SS2D"](32), 32, gamma_init=0.0)
    x = torch.randn(2, 32, 8, 8)
    assert torch.equal(blk(x), x)


def _ss2d_reference(m, x):
    """Slow SS2D forward: one sequential recurrence per direction (no chunking, no batching)."""
    import torch.nn.functional as F

    bsz, _, h, w = x.shape
    length, n, nh = h * w, m.d_state, m.heads
    u, z = m.in_proj(m.norm(x)).chunk(2, 1)
    u = F.silu(m.dwconv(u)).flatten(2).transpose(1, 2)
    z = z.flatten(2).transpose(1, 2)
    proj = m.x_proj(u)
    y = u * m.D
    for k in range(m.k):
        p = proj[..., k * (2 * n + nh) : (k + 1) * (2 * n + nh)]
        uk, pk = _to_direction(u, k, h, w), _to_direction(p, k, h, w)
        bk, ck, dtk = pk.split([n, n, nh], -1)
        dt = F.softplus(dtk + m.dt_bias[k])
        xk = uk.view(bsz, length, nh, m.head_dim) * dt[..., None]
        yk = ssd_scan_reference(xk, -torch.exp(m.A_log[k]) * dt, bk, ck).reshape(bsz, length, m.d_inner)
        y = y + _from_direction(yk, k, h, w)
    y = m.out_norm(y) * F.silu(z)
    return m.out_proj(y.transpose(1, 2).reshape(bsz, m.d_inner, h, w))


@pytest.mark.parametrize("directions,chunk", [(1, 16), (2, 64), (4, 32)])
def test_ss2d_matches_sequential_reference(directions, chunk):
    m = SS2D(64, directions=directions, chunk=chunk).eval()
    x = torch.randn(2, 64, 9, 11)
    with torch.no_grad():
        torch.testing.assert_close(m(x), x + _ss2d_reference(m, x), rtol=1e-4, atol=1e-4)


def test_ss2d_downsample_shape_and_grad():
    m = SS2D(32, directions=2, downsample=2)
    x = torch.randn(2, 32, 21, 17, requires_grad=True)
    y = m(x)
    assert y.shape == x.shape
    y.square().mean().backward()
    assert torch.isfinite(x.grad).all()


@pytest.mark.parametrize("name", sorted(MODULES))
def test_inserted_block_fast_path_matches_generic_formula(name):
    blk = InsertedBlock(MODULES[name](32), 32, gamma_init=0.0).eval()
    torch.nn.init.normal_(blk.gamma, std=0.5)
    x = torch.randn(2, 32, 10, 12)
    with torch.no_grad():
        torch.testing.assert_close(blk(x), x + blk.gamma * (blk.block(x) - x), rtol=1e-5, atol=1e-5)
