"""Create small reproducible subsets (symlinks, no copies) for CPU development and smoke tests.

    # 200 train + 100 val images from an existing YOLO dataset
    python -m dtvd.data.subset --data data/processed/visdrone/data.yaml --out data/processed/visdrone-mini \
        --train 200 --val 100

    # overfit sanity check: 50 images, validated on themselves (mAP must approach 1)
    python -m dtvd.data.subset --data data/processed/visdrone/data.yaml --out data/processed/visdrone-overfit50 \
        --source-split val --train 50 --overfit

    # carve train AND val out of a single split (e.g. when only VisDrone-val is downloaded)
    python -m dtvd.data.subset --data data/processed/visdrone/data.yaml --out data/processed/visdrone-tiny \
        --source-split val --train 64 --val 32
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

import yaml

from .common import link_or_copy, read_image_list

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def _images(root: Path, rel: str) -> list[Path]:
    p = root / rel
    if p.suffix == ".txt":
        return read_image_list(p)
    return sorted(q for q in p.rglob("*") if q.suffix.lower() in IMG_EXT)


def _label_of(img: Path) -> Path:
    parts = list(img.parts)
    i = len(parts) - 1 - parts[::-1].index("images")
    parts[i] = "labels"
    return Path(*parts).with_suffix(".txt")


def make_subset(
    data: str, out: str, train: int, val: int, source_split: str | None = None, seed: int = 0, overfit: bool = False
) -> Path:
    cfg = yaml.safe_load(Path(data).read_text())
    root = Path(cfg.get("path", Path(data).parent))
    rng = random.Random(seed)
    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    plan = {}
    if overfit:
        pool = _images(root, cfg[source_split or "train"])
        rng.shuffle(pool)
        plan = {"train": pool[:train], "val": []}
    elif source_split:
        pool = _images(root, cfg[source_split])
        rng.shuffle(pool)
        plan = {"train": pool[:train], "val": pool[train : train + val]}
    else:
        for split, n in (("train", train), ("val", val)):
            pool = _images(root, cfg[split])
            rng.shuffle(pool)
            plan[split] = pool[:n]
    for split, imgs in plan.items():
        for img in imgs:
            link_or_copy(img, out / "images" / split / img.name)
            lbl = _label_of(img.resolve() if not img.is_symlink() else img)
            if not lbl.exists():
                lbl = _label_of(img)
            if lbl.exists():
                link_or_copy(lbl, out / "labels" / split / lbl.name)
    if (root / "meta").exists():  # per-box metadata (occlusion) is keyed by image stem -> reusable as is
        try:
            (out / "meta").symlink_to((root / "meta").resolve(), target_is_directory=True)
        except OSError:  # Windows without the right to create symlinks
            shutil.copytree(root / "meta", out / "meta")
    val_dir = "images/train" if overfit else "images/val"  # overfit test: validate on the training images
    new = {"path": str(out.resolve()), "train": "images/train", "val": val_dir, "names": cfg["names"]}
    (out / "data.yaml").write_text(yaml.safe_dump(new, sort_keys=False))
    print(f"subset: {len(plan['train'])} train / {len(plan['val'])} val -> {out / 'data.yaml'}")
    return out / "data.yaml"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train", type=int, default=200)
    ap.add_argument("--val", type=int, default=100)
    ap.add_argument("--source-split", help="take both subsets from this split of --data")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--overfit", action="store_true", help="val = the same --train images (overfit sanity check)")
    a = ap.parse_args()
    make_subset(a.data, a.out, a.train, a.val, a.source_split, a.seed, a.overfit)


if __name__ == "__main__":
    main()
