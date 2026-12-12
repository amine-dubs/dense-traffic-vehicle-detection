"""Device selection must not start a multi-GPU run that loses the hybrid spec."""

import pytest
import torch

from dtvd.models.builder import REPO_ROOT
from dtvd.train import train
from dtvd.utils import select_device


def test_auto_device_uses_one_gpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    assert select_device("auto") == "0"


def test_hybrid_refuses_multi_gpu():
    spec = REPO_ROOT / "configs" / "models" / "yolov8n-hybrid.yaml"
    with pytest.raises(ValueError, match="one GPU"):
        train(str(spec), "data.yaml", overrides={"device": "0,1"})
