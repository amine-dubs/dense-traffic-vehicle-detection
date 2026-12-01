"""Device selection and small helpers so the same commands run on CPU, free cloud GPUs and real GPUs."""

from __future__ import annotations

import os
from pathlib import Path

import torch
import yaml


def select_device(device: str | None = "auto") -> str:
    """Return an Ultralytics device string: '0' for the first CUDA GPU, 'mps' on Apple silicon, else 'cpu'."""
    if device not in (None, "", "auto"):
        return str(device)
    if torch.cuda.is_available():
        return "0" if torch.cuda.device_count() == 1 else ",".join(str(i) for i in range(torch.cuda.device_count()))
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def device_summary() -> str:
    if torch.cuda.is_available():
        names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        return f"CUDA x{len(names)}: {', '.join(names)}"
    return f"CPU ({os.cpu_count()} threads, torch {torch.__version__})"


def cpu_safe_overrides(device: str, overrides: dict) -> dict:
    """Make training settings sensible on CPU (no AMP, few workers, small batch) unless set explicitly."""
    if device == "cpu":
        overrides.setdefault("amp", False)
        overrides.setdefault("workers", min(4, os.cpu_count() or 1))
        overrides.setdefault("batch", 4)
        overrides.setdefault("cache", False)
    return overrides


def load_yaml(path: str | Path) -> dict:
    return yaml.safe_load(Path(path).read_text()) or {}


def parse_kv(items: list[str] | None) -> dict:
    """Parse ['lr0=0.01', 'mosaic=1.0', 'freeze=[0,1]'] into a dict with YAML typing."""
    out = {}
    for it in items or []:
        k, _, v = it.partition("=")
        out[k.strip()] = yaml.safe_load(v)
    return out
