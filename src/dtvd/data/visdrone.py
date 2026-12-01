"""VisDrone2019-DET -> YOLO.

Expected source layout (as distributed, or via ``python -m dtvd.data.download visdrone``)::

    <src>/VisDrone2019-DET-train/{images,annotations}
    <src>/VisDrone2019-DET-val/{images,annotations}
    <src>/VisDrone2019-DET-test-dev/{images,annotations}

Annotation rows: ``x,y,w,h,score,category,truncation,occlusion`` where category 0 = ignored region,
11 = others, occlusion 0 = none, 1 = partial (1-50 %), 2 = heavy (50-100 %).
"""

from __future__ import annotations

from pathlib import Path

from tqdm import tqdm

from .common import Box, Sample, YoloWriter, image_size, preset_map

ALL = ["pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor"]
VEHICLES = ["car", "van", "truck", "bus", "motor", "tricycle", "awning-tricycle"]
OCC_LEVELS = {0: "none", 1: "partial", 2: "heavy"}
SPLITS = {"train": "train", "val": "val", "test-dev": "test"}


def convert(src: str | Path, out: str | Path, classes: str = "vehicles", mask_ignored: bool = True, **kw) -> Path:
    src = Path(src)
    names, cmap = preset_map(ALL, VEHICLES, classes)
    writer = YoloWriter(out, names, cmap, mask_ignored=mask_ignored, dataset="VisDrone2019-DET", **kw)
    found = False
    for folder, split in SPLITS.items():
        d = src / f"VisDrone2019-DET-{folder}"
        if not (d / "annotations").exists():
            continue
        found = True
        for ann in tqdm(sorted((d / "annotations").glob("*.txt")), desc=f"VisDrone {folder}"):
            img = d / "images" / f"{ann.stem}.jpg"
            if not img.exists():
                continue
            w, h = image_size(img)
            boxes, ignore = [], []
            for line in ann.read_text().strip().splitlines():
                row = [int(v) for v in line.strip().rstrip(",").split(",")[:8]]
                x, y, bw, bh, score, cat = row[:6]
                trunc, occ = (row[6], row[7]) if len(row) >= 8 else (None, None)
                if cat == 0 or score == 0:  # ignored region
                    ignore.append((x, y, x + bw, y + bh))
                elif 1 <= cat <= 10:
                    boxes.append(
                        Box(
                            ALL[cat - 1],
                            x,
                            y,
                            x + bw,
                            y + bh,
                            occlusion=occ,
                            truncation=trunc,
                            occ_level=OCC_LEVELS.get(occ),
                        )
                    )
            writer.add(Sample(split, img, ann.stem, w, h, boxes, ignore))
    if not found:
        raise FileNotFoundError(f"no VisDrone2019-DET-*/annotations folders under {src}")
    return writer.finish()
