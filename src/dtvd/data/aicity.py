"""AI City Challenge (CityFlow / MTMC vehicle track, MOT-style ``gt.txt``) -> YOLO frames.

Request the data at https://www.aicitychallenge.org . Expected::

    <src>/{train,validation}/S0x/c0yy/{vdo.avi, gt/gt.txt, roi.jpg}

gt rows: ``frame,id,left,top,width,height,1,-1,-1,-1`` (frame is 1-based).

Caveat for the thesis: CityFlow MTMC ground truth only covers vehicles seen by >= 2 cameras, so
many vehicles are unlabeled. Use it for *evaluation of recall on labeled vehicles / cross-domain
tests*, or prefer a detection-complete AI City track (e.g. FishEye8K, 2024 Track 4, COCO format ->
``python -m dtvd.data.convert coco``). ``--roi-mask`` greys out areas outside the camera ROI.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import cv2
from tqdm import tqdm

from .common import Box, Sample, YoloWriter

SPLITS = {"train": "train", "validation": "val", "test": "test"}


def convert(
    src: str | Path, out: str | Path, classes: str = "single", stride: int = 10, roi_mask: bool = False, **kw
) -> Path:
    src = Path(src)
    writer = YoloWriter(out, ["vehicle"], {"vehicle": "vehicle"}, dataset="AICity-CityFlow", **kw)
    cams = sorted(src.glob("*/S*/c*/gt/gt.txt"))
    if not cams:
        raise FileNotFoundError(f"no */S*/c*/gt/gt.txt under {src}")
    for gt in tqdm(cams, desc="AI City cameras"):
        cam_dir = gt.parent.parent
        split = SPLITS.get(cam_dir.parent.parent.name, "train")
        boxes_by_frame = defaultdict(list)
        for line in gt.read_text().splitlines():
            r = line.split(",")
            f, x, y, w, h = int(r[0]), float(r[2]), float(r[3]), float(r[4]), float(r[5])
            boxes_by_frame[f].append(Box("vehicle", x, y, x + w, y + h))
        roi = cv2.imread(str(cam_dir / "roi.jpg"), cv2.IMREAD_GRAYSCALE) if roi_mask else None
        cap = cv2.VideoCapture(str(cam_dir / "vdo.avi"))
        frame_id = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_id += 1
            if (frame_id - 1) % stride or frame_id not in boxes_by_frame:
                continue
            if roi is not None and roi.shape[:2] == frame.shape[:2]:
                frame[roi < 128] = 114
            h, w = frame.shape[:2]
            stem = f"{cam_dir.parent.name}_{cam_dir.name}_{frame_id:06d}"
            attrs = {"sequence": f"{cam_dir.parent.name}_{cam_dir.name}"}
            writer.add(Sample(split, None, stem, w, h, boxes_by_frame[frame_id], [], attrs, array=frame))
        cap.release()
    return writer.finish()
