"""Draw YOLO labels on images to verify a conversion by eye (do this before any training run).

    python -m dtvd.data.visualize --data data/processed/visdrone/data.yaml --split val --n 12 --out results/labels_check
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import yaml

from ..eval.coco import label_path, split_images

COLORS = [(56, 56, 255), (151, 157, 255), (31, 112, 255), (29, 178, 255), (49, 210, 207), (10, 249, 72), (23, 204, 146)]


def draw(img_path: Path, names: dict) -> "cv2.Mat":
    img = cv2.imread(str(img_path))
    h, w = img.shape[:2]
    lp = label_path(img_path)
    for row in lp.read_text().splitlines() if lp.exists() else []:
        c, cx, cy, bw, bh = row.split()[:5]
        c, cx, cy, bw, bh = int(c), float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
        p1, p2 = (int(cx - bw / 2), int(cy - bh / 2)), (int(cx + bw / 2), int(cy + bh / 2))
        col = COLORS[c % len(COLORS)]
        cv2.rectangle(img, p1, p2, col, 1)
        cv2.putText(img, str(names.get(c, c)), (p1[0], max(10, p1[1] - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True, help="output folder")
    a = ap.parse_args()
    names = yaml.safe_load(Path(a.data).read_text())["names"]
    imgs = split_images(a.data, a.split)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for p in random.Random(a.seed).sample(imgs, min(a.n, len(imgs))):
        cv2.imwrite(str(out / p.name), draw(p, names))
    print(f"wrote {min(a.n, len(imgs))} annotated images to {out}")


if __name__ == "__main__":
    main()
