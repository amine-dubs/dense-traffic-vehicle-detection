"""Plug-in modules for hybrid detectors. Every module maps (B, C, H, W) -> (B, C, H, W)."""

from .attention import LinearAttention2D
from .channel import CBAM, ECA, SE, GCBlock
from .common import LayerNorm2d
from .ssm import SS2D, ssd_scan, ssd_scan_bhlp, ssd_scan_reference

#: name -> class, used by the YAML model specs in configs/models/
MODULES = {
    "SE": SE,
    "ECA": ECA,
    "CBAM": CBAM,
    "GCBlock": GCBlock,
    "LinearAttention2D": LinearAttention2D,
    "SS2D": SS2D,
}

__all__ = [
    "MODULES",
    "SE",
    "ECA",
    "CBAM",
    "GCBlock",
    "LinearAttention2D",
    "SS2D",
    "LayerNorm2d",
    "ssd_scan",
    "ssd_scan_bhlp",
    "ssd_scan_reference",
]
