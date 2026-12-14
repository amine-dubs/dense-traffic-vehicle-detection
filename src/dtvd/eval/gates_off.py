"""Switch off inserted blocks of a trained hybrid (gamma = 0) and measure the accuracy change.

For each variant (all blocks on, each block off on its own, all blocks off) a copy of the checkpoint is written with
those gates at 0 and scored with the COCO evaluation. If switching a block off does not lower AP, the trained detector
does not use what that block adds.

    python -m dtvd.eval.gates_off --model runs/visdrone/yolov8n-hybrid/weights/best.pt \
        --data data/processed/visdrone/data.yaml --split val --out results/visdrone/gates_off/yolov8n-hybrid.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import tempfile
from pathlib import Path

import torch
import yaml

from ..models.builder import gate_summary, zero_gates
from .coco import build_coco_gt, coco_metrics, predict_coco, print_table, split_images

KEYS = ["AP", "AP50", "AP_small", "AP_medium", "AP_large"]


def _models(ckpt: dict) -> list:
    return [ckpt[k] for k in ("model", "ema") if ckpt.get(k) is not None]


def checkpoint_with_gates_off(src: str | Path, keys: list[str], out: str | Path) -> Path:
    """Write a copy of an Ultralytics checkpoint with the gates in ``keys`` set to 0 (the source is not changed)."""
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    for m in _models(ckpt):
        zero_gates(m, keys)
    out = Path(out)
    torch.save(ckpt, out)
    return out


def block_names(src: str | Path) -> list[str]:
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    return list(gate_summary(_models(ckpt)[0]))


def run(model: str, data: str, split: str, imgsz: int, device, batch: int) -> list[dict]:
    blocks = block_names(model)
    if not blocks:
        raise SystemExit(f"{model} has no inserted blocks")
    variants = [("none", [])] + [(b, [b]) for b in blocks] + [("all", ["all"])]
    # ground truth built once, without occlusion levels: the per-occlusion scores triple the CPU time
    cfg = yaml.safe_load(Path(data).read_text())
    images = split_images(data, split)
    gt = build_coco_gt(images, cfg["names"])
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for name, keys in variants:
            path = checkpoint_with_gates_off(model, keys, Path(tmp) / f"off_{len(rows)}.pt") if keys else model
            res = coco_metrics(gt, predict_coco(str(path), images, imgsz=imgsz, device=device, batch=batch))
            print(f"off={name}: ", end="", flush=True)
            print_table({k: res[k] for k in KEYS})
            rows.append({"off": name, **{k: res[k] for k in KEYS}, "per_class_AP": json.dumps(res["per_class_AP"])})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="trained hybrid .pt")
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", required=True, help="CSV file, one row per variant")
    a = ap.parse_args()
    rows = run(a.model, a.data, a.split, a.imgsz, a.device, a.batch)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
