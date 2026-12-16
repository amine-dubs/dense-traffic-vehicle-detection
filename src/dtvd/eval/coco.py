"""COCO-style accuracy evaluation with dense-traffic breakdowns.

Reports, for a trained model (.pt, or .onnx incl. INT8) on a YOLO-format split:

* AP@[.5:.95] with up to 100 detections per image and class (the COCO default), and ``AP@500`` with up to 500
  (dense scenes; VisDrone protocol). All the values below use up to 500.
* AP50, AP75, AR
* AP_small / AP_medium / AP_large (COCO area ranges, original image pixels)
* per-class AP
* AP per **occlusion level** (none / partial / heavy) when the converter stored occlusion metadata
  (VisDrone, UA-DETRAC, BDD100K): boxes of other levels are marked *ignore*, so detections on them
  are neither TP nor FP — the standard way to evaluate a GT subset.

    python -m dtvd.eval.coco --model runs/visdrone/yolov8n-hybrid/weights/best.pt \
        --data data/processed/visdrone/data.yaml --split val --out results/visdrone_hybrid.json
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from ..data.common import read_image_list

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
MAX_DETS = [1, 100, 500]


def split_images(data: str | Path, split: str = "val") -> list[Path]:
    cfg = yaml.safe_load(Path(data).read_text())
    root = Path(cfg.get("path", Path(data).parent))
    entry = root / cfg[split] if not Path(cfg[split]).is_absolute() else Path(cfg[split])
    if entry.suffix == ".txt":
        return read_image_list(entry)
    return sorted(p for p in entry.rglob("*") if p.suffix.lower() in IMG_EXT)


def label_path(img: Path) -> Path:
    parts = list(img.parts)
    i = len(parts) - 1 - parts[::-1].index("images")
    parts[i] = "labels"
    return Path(*parts).with_suffix(".txt")


def _load_occ_levels(data: str | Path, split: str) -> dict[tuple[str, int], str]:
    """(image stem, box index) -> occlusion level from meta/<split>_boxes.csv (written by the converters)."""
    cfg = yaml.safe_load(Path(data).read_text())
    root = Path(cfg.get("path", Path(data).parent))
    occ = {}
    files = sorted((root / "meta").glob("*_boxes.csv")) if (root / "meta").exists() else []
    for f in sorted(files, key=lambda f: not f.name.startswith(split)):  # all splits: stems are unique
        if f.exists():
            with open(f) as fh:
                for r in csv.DictReader(fh):
                    if r.get("occ_level"):
                        occ.setdefault((r["image"], int(r["box"])), r["occ_level"])
    return occ


def build_coco_gt(images: list[Path], names: dict, occ: dict | None = None) -> dict:
    occ = occ or {}
    gt = {"images": [], "annotations": [], "categories": [{"id": int(k), "name": v} for k, v in names.items()]}
    aid = 0
    for iid, img in enumerate(images):
        with Image.open(img) as im:
            w, h = im.size
        gt["images"].append({"id": iid, "file_name": img.name, "width": w, "height": h})
        lp = label_path(img)
        rows = [r.split() for r in lp.read_text().splitlines() if r.strip()] if lp.exists() else []
        for bi, r in enumerate(rows):
            c, cx, cy, bw, bh = int(r[0]), *map(float, r[1:5])
            bw, bh = bw * w, bh * h
            aid += 1
            gt["annotations"].append(
                {
                    "id": aid,
                    "image_id": iid,
                    "category_id": c,
                    "bbox": [cx * w - bw / 2, cy * h - bh / 2, bw, bh],
                    "area": bw * bh,
                    "iscrowd": 0,
                    "occ_level": occ.get((img.stem, bi)),
                }
            )
    return gt


def predict_coco(model: str, images: list[Path], imgsz=640, device=None, conf=0.001, iou=0.7, batch=8) -> list[dict]:
    from ultralytics import YOLO

    from ..utils import select_device

    yolo = YOLO(model, task="detect")
    dets = []
    stem_to_id = {p.name: i for i, p in enumerate(images)}
    # Ultralytics loads a list source as one batch of len(list) and ignores `batch`, so each call gets `batch`
    # images (256 at once ran a P2 head out of GPU memory). rect=False pads every image to a square, as the old
    # mixed-shape 256-image chunks did, so the scores match those of earlier runs.
    for start in range(0, len(images), batch):
        chunk = [str(p) for p in images[start : start + batch]]
        for r in yolo.predict(
            chunk,
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            max_det=MAX_DETS[-1],
            device=select_device(device),
            batch=batch,
            rect=False,
            verbose=False,
            stream=True,
        ):
            iid = stem_to_id[Path(r.path).name]
            b = r.boxes
            for (x1, y1, x2, y2), c, s in zip(b.xyxy.tolist(), b.cls.tolist(), b.conf.tolist()):
                dets.append(
                    {"image_id": iid, "category_id": int(c), "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(s)}
                )
    return dets


class SubsetCOCOeval(COCOeval):
    """COCOeval where GT boxes failing ``keep(ann)`` are set to ignore (subset evaluation)."""

    def __init__(self, *a, keep=None, **k):
        super().__init__(*a, **k)
        self.keep = keep

    def _prepare(self):
        super()._prepare()
        if self.keep is not None:
            for gts in self._gts.values():
                for g in gts:
                    if not self.keep(g):
                        g["ignore"] = 1


def _run(gt: COCO, dt, keep=None, quiet=True) -> COCOeval:
    e = SubsetCOCOeval(gt, dt, "bbox", keep=keep)
    e.params.maxDets = MAX_DETS
    with contextlib.redirect_stdout(io.StringIO()) if quiet else contextlib.nullcontext():
        e.evaluate()
        e.accumulate()
        e.summarize()
    return e


def coco_metrics(gt_dict: dict, dets: list[dict]) -> dict:
    gt = COCO()
    gt.dataset = gt_dict
    with contextlib.redirect_stdout(io.StringIO()):
        gt.createIndex()
        dt = gt.loadRes(dets) if dets else None
    if dt is None:
        return {"AP": 0.0, "note": "no detections"}
    e = _run(gt, dt)
    s = e.stats
    prec = e.eval["precision"][:, :, :, 0, -1]  # [T, R, K, A, M]: area=all, maxDets=last
    res = {
        "AP": s[0],  # pycocotools takes 100 detections per image and class here, whatever params.maxDets says
        f"AP@{MAX_DETS[-1]}": float(np.mean(prec[prec > -1])) if (prec > -1).any() else None,
        "AP50": s[1],
        "AP75": s[2],
        "AP_small": s[3],
        "AP_medium": s[4],
        "AP_large": s[5],
        f"AR@{MAX_DETS[-1]}": s[8],
        "AR_small": s[9],
    }
    res["per_class_AP"] = {}
    for ki, cid in enumerate(e.params.catIds):
        p = prec[:, :, ki]
        res["per_class_AP"][gt.cats[cid]["name"]] = float(np.mean(p[p > -1])) if (p > -1).any() else None

    levels = sorted({a["occ_level"] for a in gt_dict["annotations"] if a.get("occ_level")})
    if len(levels) > 1:
        res["occlusion"] = {}
        counts = defaultdict(int)
        for a in gt_dict["annotations"]:
            counts[a.get("occ_level")] += 1
        for lvl in levels:
            el = _run(gt, dt, keep=lambda g, lvl=lvl: g.get("occ_level") == lvl)
            res["occlusion"][lvl] = {
                "AP": round(float(el.stats[0]), 4),
                "AP50": round(float(el.stats[1]), 4),
                "n_boxes": counts[lvl],
            }
    return {k: (round(float(v), 4) if isinstance(v, float) else v) for k, v in res.items()}


def evaluate(
    model: str,
    data: str,
    split: str = "val",
    imgsz: int = 640,
    device=None,
    batch: int = 8,
    images: list[Path] | None = None,
) -> dict:
    cfg = yaml.safe_load(Path(data).read_text())
    images = images if images is not None else split_images(data, split)
    gt = build_coco_gt(images, cfg["names"], _load_occ_levels(data, split))
    dets = predict_coco(model, images, imgsz=imgsz, device=device, batch=batch)
    res = coco_metrics(gt, dets)
    res.update(
        {
            "model": str(model),
            "data": str(data),
            "split": split,
            "imgsz": imgsz,
            "images": len(images),
            "gt_boxes": len(gt["annotations"]),
        }
    )
    return res


def print_table(res: dict) -> None:
    keys = ["AP", f"AP@{MAX_DETS[-1]}", "AP50", "AP75", "AP_small", "AP_medium", "AP_large", f"AR@{MAX_DETS[-1]}"]
    print(" | ".join(f"{k}={res.get(k, float('nan')):.4f}" for k in keys if k in res))
    if res.get("occlusion"):
        print(
            "occlusion: " + " | ".join(f"{k}: AP={v['AP']:.4f} (n={v['n_boxes']})" for k, v in res["occlusion"].items())
        )
    if res.get("per_class_AP"):
        print("per-class: " + ", ".join(f"{k}={v:.3f}" for k, v in res["per_class_AP"].items() if v is not None))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help=".pt or .onnx weights")
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", help="write metrics json here")
    a = ap.parse_args()
    res = evaluate(a.model, a.data, a.split, a.imgsz, a.device, a.batch)
    print_table(res)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=2))
        print(f"saved {a.out}")


if __name__ == "__main__":
    main()
