"""Device selection must not start a multi-GPU run that loses the hybrid spec."""

import pytest
import torch
import yaml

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


def test_experiment_configs_do_not_let_a_time_limit_replace_the_epoch_count():
    # Ultralytics ignores `epochs` when `time` is set and trains until the time is up.
    for path in sorted((REPO_ROOT / "configs" / "experiments").glob("*.yaml")):
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert not ("time" in cfg and "epochs" in cfg), f"{path.name}: `time` overrides `epochs={cfg['epochs']}`"
