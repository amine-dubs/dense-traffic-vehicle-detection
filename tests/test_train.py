"""Training setup: device selection, experiment configs and the optimizer groups of the inserted blocks."""

import logging

import pytest
import torch
import yaml
from torch import nn
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils import LOGGER

from dtvd.models.builder import REPO_ROOT, build_hybrid
from dtvd.train import HybridTrainer, train
from dtvd.utils import select_device

SPEC = {
    "base": "yolov8n.yaml",
    "inserts": [
        {"module": "SS2D", "after": "backbone_end", "args": {"directions": 4}},
        {"module": "GCBlock", "after": "neck_outputs"},
    ],
}
OPT = {"lr": 0.01, "momentum": 0.9, "decay": 5e-4, "iterations": 1e5}


def _optimizers(spec, name):
    """(optimizer built by HybridTrainer, optimizer Ultralytics builds for the same model, model)."""
    LOGGER.setLevel(logging.WARNING)
    model, _ = build_hybrid(spec, nc=3, load_pretrained=False, verbose=False)
    trainer = object.__new__(HybridTrainer)  # build_optimizer needs no dataset when the optimizer is named
    return (
        trainer.build_optimizer(model, name=name, **OPT),
        DetectionTrainer.build_optimizer(trainer, model, name=name, **OPT),
        model,
    )


def _group_of(opt):
    return {id(p): g for g in opt.param_groups for p in g["params"]}


def _inserted(model):
    """{id(param): True for conv/linear weights, False for gates, SSM rates, norms and biases} of the inserted blocks."""
    out = {}
    for layer in model.model:
        for m in (m for blk in getattr(layer, "dtvd_post", []) for m in blk.modules()):
            for name, p in m.named_parameters(recurse=False):
                out[id(p)] = name == "weight" and isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Linear))
    return out


@pytest.mark.parametrize("name", ["MuSGD", "AdamW", "SGD"])
def test_inserted_blocks_get_their_own_optimizer_groups(name):
    opt, ref, model = _optimizers({**SPEC, "optim": {"lr_mult": 10}}, name)
    group, ref_group, inserted = _group_of(opt), _group_of(ref), _inserted(model)
    assert sum(len(g["params"]) for g in opt.param_groups) == len(group) == len(list(model.parameters()))
    keys = ("lr", "weight_decay", "use_muon", "param_group")
    for p in model.parameters():
        g = group[id(p)]
        if id(p) not in inserted:  # the pretrained detector keeps the Ultralytics settings
            assert {k: g.get(k) for k in keys} == {k: ref_group[id(p)].get(k) for k in keys}
        elif inserted[id(p)]:  # weight matrices: same treatment as the detector's, 10x learning rate
            assert g["lr"] == pytest.approx(0.1) and g["weight_decay"] == 5e-4
            assert g.get("use_muon", False) == (name == "MuSGD")
        else:  # gates (gamma), A_log, dt_bias, D, norms, biases: no weight decay and never Muon
            assert g["lr"] == pytest.approx(0.1) and g["weight_decay"] == 0 and not g.get("use_muon", False)


def test_inserted_blocks_keep_the_ultralytics_groups_without_an_optim_section():
    opt, ref, _ = _optimizers(SPEC, "MuSGD")
    assert [[id(p) for p in g["params"]] for g in opt.param_groups] == [
        [id(p) for p in g["params"]] for g in ref.param_groups
    ]


def _tensors(out):
    """Every tensor in a model output (train mode returns a dict of lists)."""
    if torch.is_tensor(out):
        yield out
    elif isinstance(out, (dict, list, tuple)):
        for v in out.values() if isinstance(out, dict) else out:
            yield from _tensors(v)


def test_regrouped_optimizer_steps_and_reloads_its_state():
    spec = {**SPEC, "optim": {"lr_mult": 10}}
    opt, ref, model = _optimizers(spec, "MuSGD")
    assert len(opt.param_groups) == len(ref.param_groups) + 2  # inserted weights, inserted gates/rates/norms
    for blk in (b for layer in model.model for b in getattr(layer, "dtvd_post", [])):
        nn.init.constant_(blk.gamma, 0.1)  # open the gates so every inserted parameter gets a gradient
    model.train()
    sum(t.float().pow(2).mean() for t in _tensors(model(torch.rand(2, 3, 64, 64)))).backward()
    opt.step()
    assert all(torch.isfinite(p).all() for p in model.parameters())
    again, _, _ = _optimizers(spec, "MuSGD")  # resume rebuilds the optimizer, then loads the saved state
    again.load_state_dict(opt.state_dict())


def test_optim_section_rejects_unknown_keys():
    with pytest.raises(ValueError, match="lr_mul"):
        _optimizers({**SPEC, "optim": {"lr_mul": 10}}, "MuSGD")


def test_auto_device_uses_one_gpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    assert select_device("auto") == "0"


def test_hybrid_refuses_multi_gpu():
    spec = REPO_ROOT / "configs" / "models" / "yolov8n-hybrid.yaml"
    with pytest.raises(ValueError, match="one GPU"):
        train(str(spec), "data.yaml", overrides={"device": "0,1"})


def test_pilot_config_uses_the_optimizer_that_auto_picks_for_the_100_epoch_runs():
    # optimizer=auto picks AdamW below 10,000 iterations, so a 10-epoch pilot must name MuSGD to test what the
    # 100-epoch runs use (auto: MuSGD, lr0 0.01, bias warmup from 0)
    cfg = yaml.safe_load((REPO_ROOT / "configs" / "experiments" / "gpu_t4_pilot10.yaml").read_text(encoding="utf-8"))
    assert (cfg["optimizer"], cfg["lr0"], cfg["warmup_bias_lr"]) == ("MuSGD", 0.01, 0.0)


def test_experiment_configs_do_not_let_a_time_limit_replace_the_epoch_count():
    # Ultralytics ignores `epochs` when `time` is set and trains until the time is up.
    for path in sorted((REPO_ROOT / "configs" / "experiments").glob("*.yaml")):
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert not ("time" in cfg and "epochs" in cfg), f"{path.name}: `time` overrides `epochs={cfg['epochs']}`"


def test_configs_that_name_an_optimizer_start_the_bias_warmup_at_zero():
    # Ultralytics sets warmup_bias_lr to 0 only when it picks the optimizer itself (optimizer=auto). A config that
    # names one keeps the default 0.1, and AdamW with lr 0.1 on the biases of new blocks breaks them in the first steps.
    for path in sorted((REPO_ROOT / "configs" / "experiments").glob("*.yaml")):
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        if str(cfg.get("optimizer", "auto")).lower() != "auto":
            assert cfg.get("warmup_bias_lr") == 0.0, f"{path.name}: names an optimizer without warmup_bias_lr: 0.0"
