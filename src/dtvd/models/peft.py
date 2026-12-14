"""Parameter-efficient fine-tuning (PEFT) for YOLO detectors.

Modes (``peft.mode`` in a model spec):

* ``none``             – full fine-tuning (default).
* ``freeze_backbone``  – pretrained backbone frozen; neck, head and inserted modules train.
* ``lora``             – every pretrained weight frozen; low-rank adapters (LoRA, Hu et al. 2022)
                         are added to the 3x3/1x1 convolutions of the chosen layers. Inserted modules
                         and (optionally) the Detect head also train. Typically 3-10 % trainable params.
* ``blocks_only``      – every pretrained weight frozen; only the inserted modules (and the Detect head if
                         ``train_head``) train. Used to test whether the blocks add anything to an already
                         trained detector.

LoRA for convolutions is applied *after BatchNorm and before the activation*::

    y = act( BN(W x) + s * Up(Down(x)) )

Because Ultralytics fuses BN into the conv for inference, the adapter is a low-rank update of the
*fused* weight and can be merged into it exactly (``merge_lora``) – zero inference overhead,
which matters for quantized edge deployment.
"""

from __future__ import annotations

import math
import re

import torch
from torch import nn

try:
    from ultralytics.nn.modules.conv import Conv
except ImportError:  # pragma: no cover
    Conv = nn.Module

PEFT_DEFAULTS = {
    "mode": "none",
    "rank": 8,
    "alpha": 16,
    "layers": "neck",  # where LoRA adapters go: all | backbone | neck | [indices]
    # Detect head: True = whole head trains, "last" = only the final 1x1 prediction convs
    # (box + class logits, needed when the class set changes), False = frozen
    "train_head": True,
    "freeze_bn_stats": True,  # put frozen BatchNorms in eval mode during training
}


class ConvLoRA(Conv):
    """Ultralytics ``Conv`` with a parallel low-rank adapter (class is swapped in place, weights untouched)."""

    def _lora(self, x):
        return self.lora_up(self.lora_down(x)) * self.lora_scale

    def forward(self, x):
        return self.act(self.bn(self.conv(x)) + self._lora(x))

    def forward_fuse(self, x):
        return self.act(self.conv(x) + self._lora(x))


def peft_cfg(peft: dict | None) -> dict:
    cfg = dict(PEFT_DEFAULTS)
    cfg.update(peft or {})
    return cfg


def _layer_index(name: str) -> int | None:
    parts = name.split(".")
    if len(parts) > 1 and parts[0] == "model" and parts[1].isdigit():
        return int(parts[1])
    return None


def _target_layers(model: nn.Module, layers) -> set[int]:
    n = len(model.model)
    backbone = len(model.yaml.get("backbone", [])) if isinstance(getattr(model, "yaml", None), dict) else n // 2
    if layers == "all":
        return set(range(n - 1))
    if layers == "backbone":
        return set(range(backbone))
    if layers == "neck":
        return set(range(backbone, n - 1))
    return {int(i) % n for i in layers}


def apply_lora(model: nn.Module, peft: dict | None) -> list[str]:
    """Add LoRA adapters in place (no-op unless ``peft.mode == 'lora'``)."""
    cfg = peft_cfg(peft)
    if cfg["mode"] != "lora":
        return []
    targets = _target_layers(model, cfg["layers"])
    r, scale = int(cfg["rank"]), float(cfg["alpha"]) / float(cfg["rank"])
    count = 0
    for name, m in model.named_modules():
        idx = _layer_index(name)
        if idx not in targets or type(m) is not Conv or ".dtvd_post" in name:
            continue
        conv = m.conv
        if conv.groups != 1 or min(conv.in_channels, conv.out_channels) <= r:
            continue
        m.lora_down = nn.Conv2d(
            conv.in_channels, r, conv.kernel_size, conv.stride, conv.padding, conv.dilation, bias=False
        ).to(conv.weight.device, conv.weight.dtype)
        m.lora_up = nn.Conv2d(r, conv.out_channels, 1, bias=False).to(conv.weight.device, conv.weight.dtype)
        nn.init.kaiming_uniform_(m.lora_down.weight, a=math.sqrt(5))
        nn.init.zeros_(m.lora_up.weight)  # adapter starts as a no-op
        m.lora_scale = scale
        m.__class__ = ConvLoRA
        count += 1
    return [f"LoRA r={r} alpha={cfg['alpha']} on {count} convs (layers={cfg['layers']})"]


def is_trainable(name: str, model: nn.Module, peft: dict | None) -> bool:
    """Decide whether parameter ``name`` trains under the PEFT config."""
    cfg = peft_cfg(peft)
    if ".dfl" in name:
        return False
    if cfg["mode"] == "none" or ".dtvd_post." in name or "lora_" in name:
        return True
    idx = _layer_index(name)
    head = len(model.model) - 1
    if idx == head:
        if cfg["train_head"] == "last":
            return re.search(r"\.(one2one_)?cv[23]\.\d+\.2\.", name) is not None
        return bool(cfg["train_head"])
    if cfg["mode"] == "freeze_backbone":
        backbone = len(model.yaml.get("backbone", [])) if isinstance(getattr(model, "yaml", None), dict) else head // 2
        return idx is not None and idx >= backbone
    if cfg["mode"] in ("lora", "blocks_only"):
        return False
    raise ValueError(f"Unknown peft mode {cfg['mode']!r}")


def apply_freeze(model: nn.Module, peft: dict | None) -> tuple[int, int]:
    """Set ``requires_grad`` according to the PEFT config. Returns (trainable, total) parameter counts."""
    trainable = total = 0
    for name, p in model.named_parameters():
        p.requires_grad = p.dtype.is_floating_point and is_trainable(name, model, peft)
        total += p.numel()
        trainable += p.numel() if p.requires_grad else 0
    return trainable, total


def frozen_batchnorms(model: nn.Module) -> list[nn.Module]:
    return [m for m in model.modules() if isinstance(m, nn.BatchNorm2d) and not m.weight.requires_grad]


@torch.no_grad()
def merge_lora(model: nn.Module) -> int:
    """Fuse Conv+BN and fold LoRA adapters into the conv weights (in place). Returns the number merged."""
    from ultralytics.utils.torch_utils import fuse_conv_and_bn

    merged = 0
    for m in model.modules():
        if not isinstance(m, ConvLoRA):
            continue
        if hasattr(m, "bn"):
            m.conv = fuse_conv_and_bn(m.conv, m.bn)
            delattr(m, "bn")
        up = m.lora_up.weight[:, :, 0, 0]  # (out, r)
        down = m.lora_down.weight  # (r, in, k, k)
        delta = torch.einsum("or,rikl->oikl", up, down) * m.lora_scale
        m.conv.weight += delta.to(m.conv.weight.dtype)
        del m.lora_up, m.lora_down, m.lora_scale
        m.__class__ = Conv
        m.forward = m.forward_fuse
        merged += 1
    return merged
