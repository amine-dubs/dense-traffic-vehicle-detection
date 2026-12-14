"""Build hybrid detectors by attaching plug-in modules to an Ultralytics YOLO model.

Design choices
--------------
* Modules are attached with a **forward hook** on the chosen layer and stored as a child
  ``dtvd_post`` of that layer. No existing parameter is renamed, so COCO-pretrained checkpoints
  (yolov8n.pt, yolo11n.pt, ...) load 1:1 into the hybrid model.
* Every inserted module is wrapped in a **zero-initialised residual gate**
  ``y = x + gamma * (block(x) - x)`` with ``gamma = 0`` at init (ReZero / LayerScale). The hybrid
  model is therefore *exactly* the pretrained detector at step 0, which makes short fine-tuning
  runs on free cloud GPUs (or CPU) stable.
* Layers can be referenced by index or symbolically (``backbone_end``, ``neck_outputs``, ``p3``,
  ``p4``, ``p5``), so the same spec works for YOLOv8, YOLO11 and P2 variants.

A model spec (configs/models/*.yaml) looks like::

    base: yolov8n.yaml          # Ultralytics architecture
    pretrained: weights/yolov8n.pt
    inserts:
      - module: SS2D
        after: backbone_end
        args: {d_state: 16, directions: 2}
      - module: ECA
        after: neck_outputs
    peft: {mode: lora, rank: 8, layers: neck}
    optim: {lr_mult: 10}        # optional: own optimizer groups for the inserted blocks (train.regroup_inserted)
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import torch
import yaml
from torch import nn

from .modules import MODULES

REPO_ROOT = Path(__file__).resolve().parents[3]


class InsertedBlock(nn.Module):
    """Residual-gated wrapper: ``y = x + gamma * (block(x) - x)``; ``gamma_init = 0`` gives identity at init."""

    def __init__(self, block: nn.Module, channels: int, gamma_init: float = 0.0):
        super().__init__()
        self.block = block
        self.gamma = nn.Parameter(torch.full((1, channels, 1, 1), float(gamma_init)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Same value as x + gamma * (block(x) - x), with fewer full-resolution passes:
        #   residual blocks  (block(x) = x + delta(x)):  x + gamma * delta(x)
        #   channel gates    (block(x) = x * w):          x * (1 + gamma * (w - 1))   (w is (B, C, 1, 1))
        if hasattr(self.block, "delta"):
            return x + self.gamma * self.block.delta(x)
        if hasattr(self.block, "gate"):
            return x * (1 + self.gamma * (self.block.gate(x) - 1))
        return x + self.gamma * (self.block(x) - x)


def _post_hook(module: nn.Module, inputs, output):
    """Forward hook applying the inserted blocks (module-level function so models stay picklable)."""
    for blk in module.dtvd_post:
        output = blk(output)
    return output


# ----------------------------------------------------------------------------------------------------------------------
# spec helpers
# ----------------------------------------------------------------------------------------------------------------------
def load_spec(spec: str | Path | dict) -> dict:
    """Load a hybrid model spec from YAML (or pass a dict through). A bare Ultralytics name gives a spec without inserts."""
    if isinstance(spec, dict):
        return deepcopy(spec)
    p = Path(spec)
    if p.suffix in {".yaml", ".yml"} and p.exists():
        d = yaml.safe_load(p.read_text()) or {}
        if "base" in d or "inserts" in d:  # dtvd spec
            d.setdefault("name", p.stem)
            return d
    # plain ultralytics model name / yaml / weights
    if p.suffix == ".pt":
        return {"name": p.stem, "base": None, "pretrained": str(spec), "inserts": []}
    return {"name": p.stem, "base": str(spec), "pretrained": None, "inserts": []}


def resolve_path(p: str | None) -> str | None:
    """Resolve spec paths: repo-relative path, then weights/<name>, else pass through to Ultralytics (auto-download)."""
    if p is None:
        return None
    q = Path(p)
    if q.is_absolute() or q.exists():
        return str(q)
    for cand in (REPO_ROOT / q, REPO_ROOT / "weights" / q.name):
        if cand.exists():
            return str(cand)
    return str(p)


def layer_info(model: nn.Module, imgsz: int = 256) -> dict:
    """Return per-layer output channels/strides and the symbolic layer groups of a DetectionModel."""
    layers = model.model
    shapes = {}

    def mk(i):
        def hook(m, inp, out):
            if isinstance(out, torch.Tensor):
                shapes[i] = tuple(out.shape)

        return hook

    handles = [m.register_forward_hook(mk(i)) for i, m in enumerate(layers)]
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            p = next(model.parameters())
            model(torch.zeros(1, 3, imgsz, imgsz, device=p.device, dtype=p.dtype))
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)

    head = layers[-1]
    neck_outputs = list(head.f) if isinstance(head.f, (list, tuple)) else [head.f]
    yaml_backbone = len(model.yaml.get("backbone", [])) if isinstance(getattr(model, "yaml", None), dict) else None
    backbone_end = (yaml_backbone - 1) if yaml_backbone else min(neck_outputs) - 1
    strides = {i: imgsz // s[-1] for i, s in shapes.items() if len(s) == 4}
    groups = {
        "backbone_end": [backbone_end],
        "neck_outputs": neck_outputs,
        "head": [len(layers) - 1],
    }
    for i in neck_outputs:  # p2/p3/p4/p5 aliases from the stride of each detection input
        groups[f"p{int(strides[i]).bit_length() - 1}"] = [i]
    return {"shapes": shapes, "strides": strides, "groups": groups, "backbone_end": backbone_end}


def _resolve_layers(after, groups: dict) -> list[int]:
    items = after if isinstance(after, (list, tuple)) else [after]
    out = []
    for a in items:
        if isinstance(a, int):
            out.append(a)
        elif isinstance(a, str) and a in groups:
            out.extend(groups[a])
        elif isinstance(a, str) and a.lstrip("-").isdigit():
            out.append(int(a))
        else:
            raise ValueError(f"Unknown layer reference {a!r}; use an index or one of {sorted(groups)}")
    return out


def apply_inserts(model: nn.Module, inserts: list[dict], imgsz: int = 256) -> list[str]:
    """Attach plug-in modules after the requested layers of an Ultralytics DetectionModel (in place)."""
    if not inserts:
        return []
    info = layer_info(model, imgsz)
    n_layers = len(model.model)
    log = []
    for ins in inserts:
        name = ins["module"]
        if name not in MODULES:
            raise KeyError(f"Unknown module {name!r}. Available: {sorted(MODULES)}")
        for i in _resolve_layers(ins.get("after", "neck_outputs"), info["groups"]):
            i = i % n_layers
            if i == n_layers - 1:
                raise ValueError("Cannot insert after the Detect head")
            c = info["shapes"][i][1]
            block = InsertedBlock(MODULES[name](c, **(ins.get("args") or {})), c, ins.get("gamma_init", 0.0))
            layer = model.model[i]
            p = next(layer.parameters(), None)
            if p is not None:
                block.to(device=p.device, dtype=p.dtype)
            if not hasattr(layer, "dtvd_post"):
                layer.dtvd_post = nn.ModuleList()
                layer.register_forward_hook(_post_hook)
            layer.dtvd_post.append(block)
            log.append(f"layer {i:>2} ({layer.type.split('.')[-1]}, c={c}, stride={info['strides'].get(i)}): +{name}")
    return log


def gate_summary(model: nn.Module) -> dict[str, float]:
    """Mean |gamma| of every inserted block, keyed 'L<layer>.<Module>#<k>'.

    gamma starts at 0, so a block that never "opens" (stays ~0 after training) contributes nothing and the
    hybrid silently equals the baseline - check this first if the hybrid does not beat the baseline.
    """
    out = {}
    for i, layer in enumerate(getattr(model, "model", [])):
        for k, blk in enumerate(getattr(layer, "dtvd_post", [])):
            out[f"L{i}.{type(blk.block).__name__}#{k}"] = float(blk.gamma.detach().abs().mean())
    return out


def zero_gates(model: nn.Module, keys: list[str]) -> list[str]:
    """Set gamma = 0 for the inserted blocks named in ``keys`` (gate_summary keys, or 'all'); return the keys changed.

    With gamma = 0 a block is switched off exactly, so evaluating a trained hybrid with some gates at 0 shows how
    much each block adds to the trained detector.
    """
    blocks = {}
    for i, layer in enumerate(getattr(model, "model", [])):
        for k, blk in enumerate(getattr(layer, "dtvd_post", [])):
            blocks[f"L{i}.{type(blk.block).__name__}#{k}"] = blk
    chosen = list(blocks) if "all" in keys else list(keys)
    unknown = [k for k in chosen if k not in blocks]
    if unknown:
        raise KeyError(f"Unknown blocks {unknown}; available: {sorted(blocks)}")
    with torch.no_grad():
        for k in chosen:
            blocks[k].gamma.zero_()
    return chosen


def build_hybrid(spec: str | Path | dict, nc: int | None = None, load_pretrained: bool = True, verbose: bool = True):
    """Build a hybrid DetectionModel outside the trainer (for profiling, tests and export).

    Returns:
        (DetectionModel, dict): model and the resolved spec.
    """
    from ultralytics.nn.tasks import DetectionModel, load_checkpoint

    from .peft import apply_lora

    spec = load_spec(spec)
    weights = None
    if spec.get("pretrained") and load_pretrained:
        weights, _ = load_checkpoint(resolve_path(spec["pretrained"]))
    base = spec.get("base")
    cfg = resolve_path(base) if base else deepcopy(weights.yaml)
    model = DetectionModel(cfg, nc=nc, verbose=False)
    log = apply_inserts(model, spec.get("inserts") or [])
    log += apply_lora(model, spec.get("peft"))
    if weights is not None:
        model.load(weights, verbose=False)
    model.dtvd_spec = spec
    if verbose:
        for line in log:
            print(f"[dtvd] {line}")
    return model, spec
