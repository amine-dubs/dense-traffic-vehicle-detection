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

Ignored regions are painted grey, and a vehicle with at least half of its box inside them is left out, as in the
official toolkit: it cannot be seen any more, so it must not be learned or scored.
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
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


def _xyxy(e) -> tuple[float, float, float, float]:
    """Corners of an XML element with left / top / width / height."""
    x, y = float(e.get("left")), float(e.get("top"))
    return x, y, x + float(e.get("width")), y + float(e.get("height"))


def _hidden_ratios(targets) -> dict[str, float]:
    """Share of each vehicle's box that is hidden, by target id.

    An overlap is written once per pair, on either of the two vehicles. ``occlusion_status`` says which one is hidden:
    0: this target, behind vehicle ``occlusion_id``; 1: vehicle ``occlusion_id``, behind this target; -1: this target,
    behind the background. (Checked on the annotations: the vehicle in front has the lower bottom edge.)
    """
    boxes = {t.get("id"): _xyxy(t.find("box")) for t in targets}
    covered = dict.fromkeys(boxes, 0.0)
    for t in targets:
        for r in t.iterfind("occlusion/region_overlap"):
            hidden = r.get("occlusion_id") if r.get("occlusion_status") == "1" else t.get("id")
            if hidden in boxes:
                (x1, y1, x2, y2), (ox1, oy1, ox2, oy2) = boxes[hidden], _xyxy(r)
                covered[hidden] += max(0.0, min(x2, ox2) - max(x1, ox1)) * max(0.0, min(y2, oy2) - max(y1, oy1))
    return {
        k: round(min(covered[k] / max((x2 - x1) * (y2 - y1), 1e-6), 1.0), 3) for k, (x1, y1, x2, y2) in boxes.items()
    }


def _painted_mask(ignore) -> np.ndarray:
    """Pixels that YoloWriter paints grey for these ignored regions."""
    mask = np.zeros((H, W), dtype=bool)
    for x1, y1, x2, y2 in ignore:
        mask[max(0, int(y1)) : int(np.ceil(y2)), max(0, int(x1)) : int(np.ceil(x2))] = True
    return mask


def _painted_share(mask: np.ndarray, box) -> float:
    x1, y1, x2, y2 = box
    part = mask[max(0, round(y1)) : round(y2), max(0, round(x1)) : round(x2)]
    return float(part.mean()) if part.size else 0.0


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
                ignore.append(_xyxy(b))
        painted = _painted_mask(ignore if mask_ignored else [])
        for frame in root.findall("frame"):
            num = int(frame.get("num"))
            if (num - 1) % stride:
                continue
            img = seq_dir / f"img{num:05d}.jpg"
            if not img.exists():
                continue
            boxes = []
            tl = frame.find("target_list")
            targets = tl.findall("target") if tl is not None else []
            hidden = _hidden_ratios(targets)
            for t in targets:
                a, xyxy = t.find("attribute"), _xyxy(t.find("box"))
                if _painted_share(painted, xyxy) >= 0.5:
                    writer.dropped["<ignored region>"] += 1
                    continue
                occ = hidden[t.get("id")]
                boxes.append(
                    Box(
                        a.get("vehicle_type"),
                        *xyxy,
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
