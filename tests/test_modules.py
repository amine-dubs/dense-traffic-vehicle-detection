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
