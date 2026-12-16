"""Example detections on real images: vehicles found, vehicles missed and false alarms, one column per model.

    python -m dtvd.eval.examples --models yolov8n=runs/visdrone/yolov8n/weights/best.pt \
        yolov8n-hybrid=runs/visdrone/yolov8n-hybrid/weights/best.pt --data data/processed/visdrone/data.yaml \
        --split test --percentiles 50 75 95 --out report/figures/examples_visdrone.jpg

The images are picked by their number of labelled vehicles (the median image, the 75th and the 95th percentile by
default), never by how well a model does on them. A vehicle is found when a box overlaps it with IoU >= 0.5, whatever the
class: the figure shows what a vehicle count would miss. Each box is used once, the most confident first.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .coco import label_path, predict_coco, split_images

FOUND, MISSED, FALSE = "#257de0", "#ec4647", "#f2a600"


def _vehicles(img: Path) -> int:
    lp = label_path(img)
    return sum(1 for r in lp.read_text().splitlines() if r.strip()) if lp.exists() else 0


def pick_images(data: str | Path, split: str, percentiles: list[float]) -> list[tuple[Path, int]]:
    """Images at these percentiles of the number of labelled vehicles, as (path, number of vehicles)."""
    ranked = sorted(((p, _vehicles(p)) for p in split_images(data, split)), key=lambda x: (x[1], x[0].name))
    return [ranked[round(q / 100 * (len(ranked) - 1))] for q in percentiles]


def _iou(a, b) -> float:
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / (a[2] * a[3] + b[2] * b[3] - w * h)


def match(gt: list[list[float]], dets: list[dict], iou: float = 0.5) -> tuple[list, list, list]:
    """(found, missed, false alarms) as lists of x, y, w, h boxes: labels for the first two, detections for the last."""
    free = list(range(len(gt)))
    found, false = [], []
    for d in sorted(dets, key=lambda d: -d["score"]):
        best = max(free, key=lambda i: _iou(gt[i], d["bbox"]), default=None)
        if best is not None and _iou(gt[best], d["bbox"]) >= iou:
            free.remove(best)
            found.append(gt[best])
        else:
            false.append(d["bbox"])
    return found, [gt[i] for i in free], false


def _labels(img: Path, w: int, h: int) -> list[list[float]]:
    lp = label_path(img)
    rows = [list(map(float, r.split()[1:5])) for r in lp.read_text().splitlines() if r.strip()] if lp.exists() else []
    return [[(cx - bw / 2) * w, (cy - bh / 2) * h, bw * w, bh * h] for cx, cy, bw, bh in rows]


def run(
    models: dict[str, str],
    data: str | Path,
    split: str,
    percentiles: list[float],
    imgsz: int,
    device: str,
    conf: float,
    out: str | Path,
) -> list[dict]:
    """Draw the figure and return the counts per image and model."""
    import cv2
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Patch, Rectangle

    from ..viz import TEXT, setup

    plt = setup()
    picked = pick_images(data, split, percentiles)
    paths = [p for p, _ in picked]
    imgs = [cv2.imread(str(p))[..., ::-1] for p in paths]
    dets = {m: predict_coco(w, paths, imgsz=imgsz, device=device, conf=conf) for m, w in models.items()}
    width = 4.6
    heights = [width * im.shape[0] / im.shape[1] + 0.25 for im in imgs]
    fig, axes = plt.subplots(
        len(imgs), len(models), figsize=(width * len(models), sum(heights) + 0.3), height_ratios=heights, squeeze=False
    )
    rows = []
    for i, im in enumerate(imgs):
        gt = _labels(paths[i], im.shape[1], im.shape[0])
        for ax, m in zip(axes[i], models):
            found, missed, false = match(gt, [d for d in dets[m] if d["image_id"] == i])
            ax.imshow(im)
            ax.autoscale(False)  # a box that leaves the image must not shrink it
            for boxes, colour, lw in ((found, FOUND, 0.7), (false, FALSE, 0.9), (missed, MISSED, 0.9)):
                patches = [Rectangle((x, y), w, h) for x, y, w, h in boxes]
                ax.add_collection(PatchCollection(patches, facecolor="none", edgecolor=colour, linewidth=lw))
            ax.set_title(f"{m}: {len(found)} of {len(gt)} found, {len(false)} false alarms", fontsize=9, color=TEXT)
            ax.axis("off")
            rows.append(
                {"image": paths[i].stem, "model": m, "vehicles": len(gt), "found": len(found), "false_alarms": len(false)}
            )
    names = (("vehicle found", FOUND), ("vehicle missed", MISSED), ("false alarm", FALSE))
    handles = [Patch(facecolor="none", edgecolor=c, linewidth=1.5, label=n) for n, c in names]
    fig.legend(handles=handles, loc="lower center", ncols=3, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.3 / fig.get_figheight(), 1, 1), pad=0.3)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    kw = {"pil_kwargs": {"quality": 82}} if Path(out).suffix.lower() in {".jpg", ".jpeg"} else {}
    fig.savefig(out, dpi=200, **kw)
    plt.close(fig)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True, help="name=weights, one figure column each")
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--percentiles", nargs="+", type=float, default=[50, 75, 95], help="of the vehicles per image")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25, help="lowest confidence drawn")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", required=True, help="figure; the counts go next to it as .json")
    a = ap.parse_args()
    models = dict(m.split("=", 1) for m in a.models)
    rows = run(models, a.data, a.split, a.percentiles, a.imgsz, a.device, a.conf, a.out)
    Path(a.out).with_suffix(".json").write_text(json.dumps(rows, indent=2))
    for r in rows:
        print(r)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
