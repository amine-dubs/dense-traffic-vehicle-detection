"""Shared YOLO-format writer used by every dataset converter.

Output layout (Ultralytics convention)::

    <out>/images/<split>/<stem>.jpg      (symlink to the source image, or a masked copy)
    <out>/labels/<split>/<stem>.txt      (cls cx cy w h, normalised)
    <out>/meta/<split>_boxes.csv         (per-box occlusion / truncation / area -> occlusion & scale analysis)
    <out>/meta/<split>_images.csv        (per-image attributes: weather, time of day, sequence, density)
    <out>/splits/<split>_<attr>_<value>.txt   (image lists, e.g. val_weather_rainy.txt -> real-condition robustness)
    <out>/data.yaml                      (Ultralytics dataset file)
    <out>/stats.json                     (dataset statistics for the thesis tables)
"""

from __future__ import annotations

import csv
import json
import os
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image

SMALL, MEDIUM = 32**2, 96**2  # COCO area thresholds (pixels)


@dataclass
class Box:
    cls: str
    x1: float
    y1: float
    x2: float
    y2: float
    occlusion: float | None = None  # raw dataset value: VisDrone 0/1/2, UA-DETRAC overlap ratio, BDD 0/1
    truncation: float | None = None
    occ_level: str | None = None  # normalised: none | partial | heavy | occluded (BDD: degree unknown)


@dataclass
class Sample:
    split: str
    image: Path | None  # source image path (None when `array` is given, e.g. decoded video frames)
    stem: str
    width: int
    height: int
    boxes: list[Box] = field(default_factory=list)
    ignore: list[tuple[float, float, float, float]] = field(default_factory=list)  # x1,y1,x2,y2 regions to mask
    attrs: dict = field(default_factory=dict)
    array: np.ndarray | None = None  # BGR image if it must be written from memory


def read_image_list(f: Path) -> list[Path]:
    """Image paths of a split file, one per line (paths may contain spaces)."""
    return [Path(x) for x in f.read_text().splitlines() if x.strip()]


def image_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as im:
        return im.size  # (w, h)


def link_or_copy(src: Path, dst: Path, mode: str = "symlink") -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if mode == "symlink":
        try:
            os.symlink(src.resolve(), dst)
            return
        except OSError:
            pass
    if mode in {"symlink", "hardlink"}:
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


class YoloWriter:
    """Accumulates samples, writes images/labels, and finally data.yaml, metadata and statistics."""

    def __init__(
        self,
        out: str | Path,
        names: list[str],
        class_map: dict[str, str | None],
        mask_ignored: bool = False,
        image_mode: str = "symlink",
        min_size: float = 1.0,
        dataset: str = "",
    ):
        self.out = Path(out)
        self.names = list(names)
        self.index = {n: i for i, n in enumerate(self.names)}
        self.class_map = class_map
        self.mask_ignored = mask_ignored
        self.image_mode = image_mode
        self.min_size = min_size
        self.dataset = dataset
        self.box_rows = defaultdict(list)
        self.img_rows = defaultdict(list)
        self.counts = defaultdict(Counter)
        self.size_counts = defaultdict(Counter)
        self.n_images = Counter()
        self.dropped = Counter()

    def add(self, s: Sample) -> None:
        img_dst = self.out / "images" / s.split / f"{s.stem}.jpg"
        lbl_dst = self.out / "labels" / s.split / f"{s.stem}.txt"
        lbl_dst.parent.mkdir(parents=True, exist_ok=True)

        lines = []
        for b in s.boxes:
            target = self.class_map.get(b.cls)
            if target is None:
                self.dropped[b.cls] += 1
                continue
            x1, y1 = max(0.0, b.x1), max(0.0, b.y1)
            x2, y2 = min(float(s.width), b.x2), min(float(s.height), b.y2)
            w, h = x2 - x1, y2 - y1
            if w < self.min_size or h < self.min_size:
                self.dropped["<degenerate>"] += 1
                continue
            ci = self.index[target]
            lines.append(
                f"{ci} {(x1 + w / 2) / s.width:.6f} {(y1 + h / 2) / s.height:.6f} {w / s.width:.6f} {h / s.height:.6f}"
            )
            area = w * h
            scale = "small" if area < SMALL else "medium" if area < MEDIUM else "large"
            self.counts[s.split][target] += 1
            self.size_counts[s.split][scale] += 1
            self.box_rows[s.split].append(
                [s.stem, len(lines) - 1, target, round(area, 1), scale, b.occlusion, b.occ_level, b.truncation]
            )
        lbl_dst.write_text("\n".join(lines) + ("\n" if lines else ""))

        needs_write = s.array is not None or (self.mask_ignored and s.ignore)
        if needs_write:
            img = s.array if s.array is not None else cv2.imread(str(s.image))
            if self.mask_ignored:
                for x1, y1, x2, y2 in s.ignore:
                    img[max(0, int(y1)) : int(np.ceil(y2)), max(0, int(x1)) : int(np.ceil(x2))] = 114
            img_dst.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(img_dst), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        else:
            link_or_copy(Path(s.image), img_dst, self.image_mode)

        self.n_images[s.split] += 1
        self.img_rows[s.split].append({"image": s.stem, "n_boxes": len(lines), **s.attrs})

    def finish(self, extra_yaml: dict | None = None) -> Path:
        meta, splits_dir = self.out / "meta", self.out / "splits"
        meta.mkdir(parents=True, exist_ok=True)
        for split, rows in self.box_rows.items():
            with open(meta / f"{split}_boxes.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["image", "box", "cls", "area", "scale", "occlusion", "occ_level", "truncation"])
                w.writerows(rows)
        attr_lists = defaultdict(list)
        for split, rows in self.img_rows.items():
            keys = sorted({k for r in rows for k in r})
            with open(meta / f"{split}_images.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=keys)
                w.writeheader()
                w.writerows(rows)
            for r in rows:
                for k in ("weather", "timeofday", "scene", "condition"):
                    if r.get(k) not in (None, "", "undefined"):
                        attr_lists[f"{split}_{k}_{r[k]}"].append(
                            str((self.out / "images" / split / f"{r['image']}.jpg").resolve())
                        )
        if attr_lists:
            splits_dir.mkdir(exist_ok=True)
            for name, files in attr_lists.items():
                (splits_dir / f"{name.replace(' ', '_')}.txt").write_text("\n".join(files) + "\n")

        splits = sorted(self.n_images)
        data = {"path": str(self.out.resolve())}
        for split in ("train", "val", "test"):
            if split in self.n_images:
                data[split] = f"images/{split}"
        if "val" not in data and "test" in data:
            data["val"] = "images/test"
        data["names"] = dict(enumerate(self.names))
        data.update(extra_yaml or {})
        (self.out / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False))

        stats = {
            "dataset": self.dataset,
            "classes": self.names,
            "splits": {
                s: {
                    "images": self.n_images[s],
                    "boxes": int(sum(self.counts[s].values())),
                    "boxes_per_image": round(sum(self.counts[s].values()) / max(self.n_images[s], 1), 2),
                    "per_class": dict(self.counts[s]),
                    "per_scale": dict(self.size_counts[s]),
                }
                for s in splits
            },
            "dropped_annotations": dict(self.dropped),
            "condition_subsets": {k: len(v) for k, v in attr_lists.items()},
        }
        (self.out / "stats.json").write_text(json.dumps(stats, indent=2))
        return self.out / "data.yaml"


def occ_level_from_ratio(r: float | None) -> str | None:
    """Occluded-area ratio -> level (KITTI/DETRAC-style bins)."""
    if r is None:
        return None
    return "none" if r <= 0.0 else "partial" if r <= 0.5 else "heavy"


def preset_map(all_names: list[str], vehicles: list[str], preset: str, aliases: dict | None = None):
    """Return (names, class_map) for a class preset: 'all', 'vehicles' or 'single' (one 'vehicle' class)."""
    aliases = aliases or {}
    if preset == "all":
        names = list(all_names)
        cmap = {n: n for n in all_names}
    elif preset == "vehicles":
        names = list(vehicles)
        cmap = {n: n for n in vehicles}
    elif preset == "single":
        names = ["vehicle"]
        cmap = {n: "vehicle" for n in vehicles}
    else:
        raise ValueError(f"unknown class preset {preset!r} (all | vehicles | single)")
    for a, n in aliases.items():
        if n in cmap:
            cmap[a] = cmap[n]
    return names, cmap
