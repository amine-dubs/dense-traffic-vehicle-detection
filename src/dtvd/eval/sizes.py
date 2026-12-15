"""AP at several input sizes, one CSV row per size (for accuracy against speed curves).

A detector trained at 640 px can also run at other input sizes: a larger input helps small vehicles and costs more
time. To compare a slower model with a faster one at equal speed, score both at several sizes here and time them at
the same sizes with `dtvd.eval.profile`. The ground truth is built once, without occlusion levels (they triple the
CPU time). Sizes already in --out are skipped, so a cut run can be started again with the same command.

    python -m dtvd.eval.sizes --model runs/visdrone/yolov8n/weights/best.pt --name yolov8n \
        --data data/processed/visdrone_full/data.yaml --split test --sizes 512 640 768 896 1024 \
        --out results/visdrone_testdev/sizes/yolov8n.csv

--off scores a copy of a hybrid checkpoint with those gates at 0 (as `dtvd.eval.gates_off` does). The trained
yolov8n-hybrid with its P4 and P5 GCBlocks off scores as yolov8n-hybrid-core:

    python -m dtvd.eval.sizes --model runs/visdrone/yolov8n-hybrid/weights/best.pt --name yolov8n-hybrid-core \
        --off L18.GCBlock#0 L21.GCBlock#0 --data data/processed/visdrone_full/data.yaml --split test \
        --out results/visdrone_testdev/sizes/yolov8n-hybrid-core.csv
"""

from __future__ import annotations

import argparse
import csv
import tempfile
from pathlib import Path

import yaml

from .coco import build_coco_gt, coco_metrics, predict_coco, split_images
from .gates_off import checkpoint_with_gates_off

KEYS = ["AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large", "AR_small"]
FIELDS = ["model", "imgsz", *KEYS, "weights", "off"]


def done_sizes(out: Path) -> set[int]:
    if not out.exists():
        return set()
    return {int(r["imgsz"]) for r in csv.DictReader(out.read_text().splitlines())}


def _append(out: Path, row: dict) -> None:
    new = not out.exists() or out.stat().st_size == 0
    with open(out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def run(
    model: str,
    name: str,
    data: str,
    split: str,
    sizes: list[int],
    out: str | Path,
    off: list[str] | tuple = (),
    device="auto",
    batch: int = 8,
) -> list[dict]:
    """Score ``model`` at each input size not yet in ``out`` and append one row per size."""
    out = Path(out)
    todo = [s for s in sizes if s not in done_sizes(out)]
    if not todo:
        return []
    cfg = yaml.safe_load(Path(data).read_text())
    images = split_images(data, split)
    gt = build_coco_gt(images, cfg["names"])
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        path = checkpoint_with_gates_off(model, list(off), Path(tmp) / "off.pt") if off else model
        for s in todo:
            res = coco_metrics(gt, predict_coco(str(path), images, imgsz=s, device=device, batch=batch))
            row = {"model": name, "imgsz": s, **{k: res.get(k) for k in KEYS}}
            row.update({"weights": str(model), "off": " ".join(off)})
            _append(out, row)
            rows.append(row)
            print(f"{name} @ {s} px: " + " | ".join(f"{k}={res.get(k)}" for k in KEYS), flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="trained .pt or .onnx")
    ap.add_argument("--name", help="row label (default: the run folder, runs/<dataset>/<name>/weights/best.pt)")
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--sizes", nargs="+", type=int, default=[512, 640, 768, 896, 1024])
    ap.add_argument("--off", nargs="*", default=[], help="gates to set to 0 first, e.g. L18.GCBlock#0")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", required=True, help="CSV file, one row per size (rows are appended)")
    a = ap.parse_args()
    name = a.name or Path(a.model).parent.parent.name
    run(a.model, name, a.data, a.split, a.sizes, a.out, a.off, a.device, a.batch)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
