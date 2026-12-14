"""UA-DETRAC -> YOLO (frame-sampled, with weather / density / occlusion metadata).

The official site is offline; the data is mirrored on Kaggle (search "UA-DETRAC"). The converter
indexes the source folder, so any layout works as long as it contains:

* the XML annotations (``DETRAC-Train-Annotations-XML/MVI_xxxxx.xml`` and the Test equivalent), and
* per-sequence image folders ``.../MVI_xxxxx/img00001.jpg``.

The split is taken from the XML folder name (``Train`` -> train, ``Test`` -> test). By default the test split is
also used as val. With ``--val-every N``, every N-th training sequence (sorted by name) becomes a val split of whole
sequences, so the best checkpoint is not picked on the test set.
Consecutive frames are nearly identical (25 fps), so ``--stride`` (default 10) subsamples frames;
this also keeps CPU / free-GPU experiments tractable.
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from pathlib import Path

from tqdm import tqdm

from .common import Box, Sample, YoloWriter, occ_level_from_ratio, preset_map

ALL = ["car", "bus", "van", "others"]
W, H = 960, 540


def _index_sequences(src: Path) -> dict[str, Path]:
    seqs = {}
    for root, _dirs, files in os.walk(src, followlinks=True):
        name = os.path.basename(root)
        if name.startswith("MVI_") and any(f.endswith(".jpg") for f in files):
            seqs.setdefault(name, Path(root))
    return seqs


def _is_test(xml: Path, src: Path) -> bool:
    """Test annotations have 'test' in a folder name below the source root (not above it)."""
    return "test" in str(xml.relative_to(src).parent).lower()


def _occlusion_ratio(target, x1, y1, x2, y2) -> float:
    occ = target.find("occlusion")
    if occ is None:
        return 0.0
    area = max((x2 - x1) * (y2 - y1), 1e-6)
    covered = 0.0
    for r in occ.findall("region_overlap"):
        ox1, oy1 = float(r.get("left")), float(r.get("top"))
        ox2, oy2 = ox1 + float(r.get("width")), oy1 + float(r.get("height"))
        iw, ih = max(0.0, min(x2, ox2) - max(x1, ox1)), max(0.0, min(y2, oy2) - max(y1, oy1))
        covered += iw * ih
    return round(min(covered / area, 1.0), 3)


def convert(
    src: str | Path,
    out: str | Path,
    classes: str = "all",
    stride: int = 10,
    mask_ignored: bool = True,
    val_every: int = 0,
    **kw,
) -> Path:
    src = Path(src)
    names, cmap = preset_map(ALL, ALL, classes)
    writer = YoloWriter(out, names, cmap, mask_ignored=mask_ignored, dataset="UA-DETRAC", **kw)
    xmls = sorted(src.rglob("MVI_*.xml"))
    if not xmls:
        raise FileNotFoundError(f"no MVI_*.xml annotation files under {src}")
    seqs = _index_sequences(src)
    train_seqs = sorted(x.stem for x in xmls if not _is_test(x, src))
    val_seqs = set(train_seqs[val_every - 1 :: val_every]) if val_every > 0 else set()
    missing = 0
    for xml in tqdm(xmls, desc="UA-DETRAC sequences"):
        split = "test" if _is_test(xml, src) else "val" if xml.stem in val_seqs else "train"
        seq_dir = seqs.get(xml.stem)
        if seq_dir is None:
            missing += 1
            continue
        root = ET.parse(xml).getroot()
        sa = root.find("sequence_attribute")
        weather = sa.get("sence_weather") if sa is not None else None
        camera = sa.get("camera_state") if sa is not None else None
        ignore = []
        ir = root.find("ignored_region")
        if ir is not None:
            for b in ir.findall("box"):
                x, y = float(b.get("left")), float(b.get("top"))
                ignore.append((x, y, x + float(b.get("width")), y + float(b.get("height"))))
        for frame in root.findall("frame"):
            num = int(frame.get("num"))
            if (num - 1) % stride:
                continue
            img = seq_dir / f"img{num:05d}.jpg"
            if not img.exists():
                continue
            boxes = []
            tl = frame.find("target_list")
            for t in tl.findall("target") if tl is not None else []:
                b, a = t.find("box"), t.find("attribute")
                x1, y1 = float(b.get("left")), float(b.get("top"))
                x2, y2 = x1 + float(b.get("width")), y1 + float(b.get("height"))
                occ = _occlusion_ratio(t, x1, y1, x2, y2)
                boxes.append(
                    Box(
                        a.get("vehicle_type"),
                        x1,
                        y1,
                        x2,
                        y2,
                        occlusion=occ,
                        truncation=float(a.get("truncation_ratio", 0) or 0),
                        occ_level=occ_level_from_ratio(occ),
                    )
                )
            attrs = {"sequence": xml.stem, "weather": weather, "camera": camera, "density": frame.get("density")}
            writer.add(Sample(split, img, f"{xml.stem}_img{num:05d}", W, H, boxes, ignore, attrs))
    if missing:
        print(f"[uadetrac] warning: {missing} annotation files had no matching image folder")
    return writer.finish()
