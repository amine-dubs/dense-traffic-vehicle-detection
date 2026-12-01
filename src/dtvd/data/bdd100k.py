"""BDD100K (detection) -> YOLO, with weather / time-of-day subsets for real-condition robustness.

Download (free registration) from https://bdd-data.berkeley.edu : "100K Images" and "Detection 2020 Labels".
Expected::

    <src>/images/100k/{train,val}/*.jpg
    <src>/labels/det_20/det_{train,val}.json        (or bdd100k_labels_images_{train,val}.json)

``--labels-train / --labels-val`` override the label file paths.
Writes e.g. ``splits/val_weather_rainy.txt``, ``val_weather_foggy.txt``, ``val_timeofday_night.txt``.
"""

from __future__ import annotations

import json
from pathlib import Path

from tqdm import tqdm

from .common import Box, Sample, YoloWriter, preset_map

ALL = ["pedestrian", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle", "traffic light", "traffic sign"]
VEHICLES = ["car", "truck", "bus", "train", "motorcycle"]
ALIASES = {"person": "pedestrian", "motor": "motorcycle", "bike": "bicycle"}
W, H = 1280, 720


def _find_labels(src: Path, split: str) -> Path | None:
    for pat in (f"**/det_{split}.json", f"**/bdd100k_labels_images_{split}.json", f"**/*det*{split}*.json"):
        hits = sorted(src.glob(pat))
        if hits:
            return hits[0]
    return None


def _find_images(src: Path, split: str) -> Path | None:
    for cand in (src / "images" / "100k" / split, src / "100k" / split, src / "images" / split):
        if cand.exists():
            return cand
    hits = [p for p in src.rglob(split) if p.is_dir() and any(p.glob("*.jpg"))]
    return hits[0] if hits else None


def convert(
    src: str | Path,
    out: str | Path,
    classes: str = "vehicles",
    labels_train: str | None = None,
    labels_val: str | None = None,
    **kw,
) -> Path:
    src = Path(src)
    names, cmap = preset_map(ALL, VEHICLES, classes, ALIASES)
    writer = YoloWriter(out, names, cmap, dataset="BDD100K", **kw)
    for split, override in (("train", labels_train), ("val", labels_val)):
        lbl = Path(override) if override else _find_labels(src, split)
        imgs = _find_images(src, split)
        if lbl is None or imgs is None:
            print(f"[bdd100k] skipping {split}: labels={lbl} images={imgs}")
            continue
        for fr in tqdm(json.loads(lbl.read_text()), desc=f"BDD100K {split}"):
            img = imgs / fr["name"]
            if not img.exists():
                continue
            boxes = []
            for lab in fr.get("labels") or []:
                b2 = lab.get("box2d")
                if not b2:
                    continue
                at = lab.get("attributes") or {}
                boxes.append(
                    Box(
                        lab["category"],
                        b2["x1"],
                        b2["y1"],
                        b2["x2"],
                        b2["y2"],
                        occlusion=int(bool(at.get("occluded", False))),
                        truncation=int(bool(at.get("truncated", False))),
                        occ_level="occluded" if at.get("occluded") else "none",
                    )
                )
            attrs = {k: (fr.get("attributes") or {}).get(k) for k in ("weather", "timeofday", "scene")}
            writer.add(Sample(split, img, Path(fr["name"]).stem, W, H, boxes, [], attrs))
    return writer.finish()
