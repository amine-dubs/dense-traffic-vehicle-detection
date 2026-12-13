"""Train baseline or hybrid detectors with the Ultralytics training engine.

Examples
--------
CPU smoke test (minutes, tiny subset)::

    python -m dtvd.train --model configs/models/yolov8n-hybrid.yaml \
        --data data/processed/visdrone-tiny/data.yaml --exp configs/experiments/cpu_smoke.yaml

Kaggle / Colab GPU::

    python -m dtvd.train --model configs/models/yolov8n-hybrid.yaml \
        --data data/processed/visdrone/data.yaml --exp configs/experiments/gpu_t4.yaml

Any Ultralytics training argument can be overridden with ``--set key=value``.
Resume an interrupted cloud session with ``--resume runs/<project>/<name>/weights/last.pt``.
"""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path

import torch
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import LOGGER, RANK
from ultralytics.utils.torch_utils import unwrap_model

from .models.builder import REPO_ROOT, apply_inserts, gate_summary, load_spec, resolve_path
from .models.peft import apply_freeze, apply_lora, frozen_batchnorms, peft_cfg
from .utils import cpu_safe_overrides, device_summary, load_yaml, parse_kv, select_device


class HybridTrainer(DetectionTrainer):
    """DetectionTrainer that builds hybrid models from a dtvd spec and applies PEFT freezing."""

    hybrid_spec: dict | None = None

    def get_model(self, cfg=None, weights=None, verbose=True):
        spec = self.hybrid_spec or getattr(weights, "dtvd_spec", None) or {}
        model = DetectionModel(cfg, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose and RANK == -1)
        model = self.set_model_names_for_load(model)
        log = apply_inserts(model, spec.get("inserts") or [])
        log += apply_lora(model, spec.get("peft"))
        if weights:
            model.load(weights)  # pretrained (plain YOLO) or resumed (hybrid) weights; matched by name+shape
        model.dtvd_spec = deepcopy(spec)
        if RANK in {-1, 0}:
            for line in log:
                LOGGER.info(f"[dtvd] {line}")
        return model

    def _model_train(self):
        super()._model_train()
        spec = getattr(unwrap_model(self.model), "dtvd_spec", None) or {}
        if peft_cfg(spec.get("peft"))["freeze_bn_stats"]:
            for m in frozen_batchnorms(unwrap_model(self.model)):
                m.eval()


def _apply_peft_callback(trainer):
    """Ultralytics re-enables requires_grad on every non-'freeze' layer in _setup_train; re-apply PEFT afterwards."""
    model = unwrap_model(trainer.model)
    spec = getattr(model, "dtvd_spec", None) or {}
    tr, tot = apply_freeze(model, spec.get("peft"))
    LOGGER.info(f"[dtvd] trainable parameters: {tr:,} / {tot:,} ({100 * tr / max(tot, 1):.2f} %)")
    if trainer.save_dir and RANK in {-1, 0}:
        info = {"spec": spec, "trainable_params": tr, "total_params": tot, "device": device_summary()}
        (Path(trainer.save_dir) / "dtvd_spec.json").write_text(json.dumps(info, indent=2, default=str))


def _log_gates_callback(trainer):
    """Append mean |gamma| of every inserted block to <save_dir>/gates.csv after each epoch."""
    if RANK not in {-1, 0} or not trainer.save_dir:
        return
    if trainer.epoch + 1 > trainer.epochs:  # final best.pt validation re-fires this callback with epoch = epochs
        return
    gates = gate_summary(unwrap_model(trainer.model))
    if not gates:
        return
    f = Path(trainer.save_dir) / "gates.csv"
    new = not f.exists()
    with open(f, "a") as fh:
        if new:
            fh.write("epoch," + ",".join(gates) + "\n")
        fh.write(f"{trainer.epoch + 1}," + ",".join(f"{v:.6f}" for v in gates.values()) + "\n")


def unfinished(last_pt: str | Path) -> bool:
    """True if a run's last.pt still has epochs to train (Ultralytics stores epoch = -1 once a run has ended)."""
    ckpt = torch.load(last_pt, map_location="cpu", weights_only=False)
    return 0 < ckpt["epoch"] + 1 < ckpt["train_args"]["epochs"]


def train(model: str, data: str, exp: str | None = None, overrides: dict | None = None, resume: str | None = None):
    """Programmatic entry point. Returns the trainer (metrics in ``trainer.metrics``, run dir in ``trainer.save_dir``)."""
    args = load_yaml(exp) if exp else {}
    args.update(overrides or {})
    device = select_device(args.pop("device", "auto"))
    args = cpu_safe_overrides(device, args)
    if args.get("project") and not Path(args["project"]).is_absolute():
        args["project"] = str(Path(args["project"]).resolve())  # Ultralytics would nest it under runs/detect/

    spec = load_spec(model) if model else {}
    if "," in device and (spec.get("inserts") or spec.get("peft")):
        # Ultralytics rebuilds the trainer in new processes for multi-GPU, and hybrid_spec does not go with it
        raise ValueError(f"Hybrid and PEFT models train on one GPU only (got device={device!r}); use device=0.")
    if "rtdetr" in str(spec.get("base") or spec.get("pretrained") or resume or ""):
        # transformer SOTA baseline (RT-DETR, Zhao et al. CVPR 2024) via its own Ultralytics trainer
        from ultralytics import RTDETR

        args.setdefault("project", str(REPO_ROOT / "runs" / Path(data or ".").parent.name))
        args.setdefault("name", spec.get("name"))
        src = resume or resolve_path(spec.get("pretrained") or spec.get("base"))
        rt = RTDETR(src)
        rt.train(**({"resume": True} if resume else {"data": data}), device=device, **args)
        return rt.trainer

    if resume:
        trainer = HybridTrainer(overrides={"model": resume, "resume": resume, "device": device, **args})
    else:
        args.setdefault("name", spec.get("name"))
        args.setdefault("project", str(REPO_ROOT / "runs" / Path(data).parent.name))
        base = resolve_path(spec.get("base")) if spec.get("base") else resolve_path(spec.get("pretrained"))
        pretrained = resolve_path(spec.get("pretrained")) if spec.get("pretrained") else False
        trainer = HybridTrainer(
            overrides={"model": base, "data": data, "pretrained": pretrained, "device": device, **args}
        )
        trainer.hybrid_spec = spec
    trainer.add_callback("on_pretrain_routine_end", _apply_peft_callback)
    trainer.add_callback("on_fit_epoch_end", _log_gates_callback)
    LOGGER.info(f"[dtvd] device: {device} | {device_summary()}")
    trainer.train()
    return trainer


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="dtvd spec (configs/models/*.yaml) or Ultralytics model name/weights")
    ap.add_argument("--data", help="Ultralytics data.yaml (from python -m dtvd.data.convert)")
    ap.add_argument("--exp", help="experiment hyper-parameters (configs/experiments/*.yaml)")
    ap.add_argument("--resume", help="last.pt of an interrupted run")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="Ultralytics overrides, e.g. epochs=50")
    a = ap.parse_args()
    if not a.resume and not (a.model and a.data):
        ap.error("--model and --data are required unless --resume is given")
    train(a.model, a.data, a.exp, parse_kv(a.set), a.resume)


if __name__ == "__main__":
    main()
