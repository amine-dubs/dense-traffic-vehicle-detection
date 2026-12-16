"""Counting error of the prototype on real traffic video: its line counts against the true tracks of UA-DETRAC.

    python -m dtvd.app.count_eval --model runs/visdrone/yolov8n-hybrid/weights/best.pt --src data/raw/uadetrac \
        --step 2 --out results/uadetrac_counting/yolov8n-hybrid.csv

For every test sequence, the vehicles of the annotations and the vehicles tracked by the prototype (detector + ByteTrack)
cross the same line, and both are counted by the same rule: each vehicle once, when its centre crosses. The line is the
same for all sequences (by default across the whole image at 60 % of its height), so it is not tuned to a camera.
Ignored regions are painted grey and the vehicles in them left out, as in the converter. Motorbikes and tricycles are
not counted, because UA-DETRAC does not annotate them. The true count uses all frames (25 per second); ``--step 2``
gives the prototype every second frame.

Error: the sum over sequences and directions of |counted - true|, divided by the number of true crossings. One CSV row per
sequence; sequences already in --out are skipped, so a cut run can be started again with the same command.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

from ..data.uadetrac import H, W, _index_sequences, _is_test, _painted_mask, _painted_share, _xyxy
from .analytics import LineCounter, parse_points

ANNOTATED = {"car", "van", "bus", "truck", "others"}  # UA-DETRAC has no boxes for motorbikes and tricycles
FIELDS = ["sequence", "weather", "frames", "true_in", "true_out", "counted_in", "counted_out", "ms_per_frame"]


def class_ids(names: dict[int, str]) -> list[int]:
    return [i for i, n in names.items() if n in ANNOTATED]


def make_tracker(model: str, imgsz=640, conf=0.25, iou=0.7, tracker="bytetrack.yaml", device="auto"):
    """image -> (track ids, xyxy boxes, class names), for the frames of one video in order."""
    from ultralytics import YOLO

    from ..utils import select_device

    yolo = YOLO(model, task="detect")
    names = yolo.names if isinstance(yolo.names, dict) else dict(enumerate(yolo.names))
    kw = dict(imgsz=imgsz, conf=conf, iou=iou, tracker=tracker, device=select_device(device), verbose=False)
    kw["classes"] = class_ids(names)

    def track(img):
        b = yolo.track(img, persist=True, **kw)[0].boxes
        if b.id is None:
            return [], np.zeros((0, 4)), []
        return b.id.int().tolist(), b.xyxy.cpu().numpy(), [names[int(c)] for c in b.cls.tolist()]

    return track


def _centres(boxes) -> list[tuple[float, float]]:
    return [((x1 + x2) / 2, (y1 + y2) / 2) for x1, y1, x2, y2 in boxes]


def _count_sequence(model: str, xml: Path, seq_dir: Path, line: str, step: int, kw: dict) -> dict:
    root = ET.parse(xml).getroot()
    region = root.find("ignored_region")
    painted = _painted_mask([_xyxy(b) for b in region.findall("box")] if region is not None else [])
    a, b = parse_points(line, W, H)
    true, counted = LineCounter(a, b), LineCounter(a, b)
    track = make_tracker(model, **kw)
    frames, spent = 0, 0.0
    for frame in root.findall("frame"):
        num = int(frame.get("num"))
        t = (num - 1) / 25.0
        seen = [(e, _xyxy(e.find("box"))) for e in frame.iterfind("target_list/target")]
        seen = [(e, box) for e, box in seen if _painted_share(painted, box) < 0.5]
        kinds = [e.find("attribute").get("vehicle_type") for e, _ in seen]
        true.update([int(e.get("id")) for e, _ in seen], _centres([box for _, box in seen]), kinds, t)
        img = cv2.imread(str(seq_dir / f"img{num:05d}.jpg")) if (num - 1) % step == 0 else None
        if img is None:
            continue
        img[painted] = 114
        start = time.perf_counter()
        ids, boxes, names = track(img)
        counted.update(ids, _centres(boxes), names, t)
        spent += time.perf_counter() - start
        frames += 1
    sa = root.find("sequence_attribute")
    return {
        "sequence": xml.stem,
        "weather": sa.get("sence_weather") if sa is not None else None,
        "frames": frames,
        "true_in": true.total("in"),
        "true_out": true.total("out"),
        "counted_in": counted.total("in"),
        "counted_out": counted.total("out"),
        "ms_per_frame": round(1000 * spent / max(frames, 1), 1),
    }


def _read(out: Path) -> list[dict]:
    if not out.exists():
        return []
    numbers = {"frames": int, "true_in": int, "true_out": int, "counted_in": int, "counted_out": int}
    with open(out, newline="") as f:
        return [{k: numbers.get(k, str)(v) for k, v in r.items()} | {"ms_per_frame": float(r["ms_per_frame"])}
                for r in csv.DictReader(f)]  # fmt: skip


def run(model: str, src, out, line="0,0.6,1,0.6", step=1, every=1, **kw) -> list[dict]:
    """Count every ``every``-th test sequence and append one row each to ``out``. Returns all the rows of the file."""
    src, out = Path(src), Path(out)
    xmls = sorted(x for x in src.rglob("MVI_*.xml") if _is_test(x, src))[::every]
    folders = _index_sequences(src)
    done = {r["sequence"] for r in _read(out)}
    out.parent.mkdir(parents=True, exist_ok=True)
    for xml in xmls:
        if xml.stem in done or xml.stem not in folders:
            continue
        row = _count_sequence(str(model), xml, folders[xml.stem], line, step, kw)
        new = not out.exists()
        with open(out, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if new:
                w.writeheader()
            w.writerow(row)
        print(row, flush=True)
    return _read(out)


def _error(rows: list[dict]) -> float:
    wrong = sum(abs(r["counted_in"] - r["true_in"]) + abs(r["counted_out"] - r["true_out"]) for r in rows)
    return round(wrong / max(sum(r["true_in"] + r["true_out"] for r in rows), 1), 4)


def summary(rows: list[dict]) -> dict:
    per_weather = {w: [r for r in rows if r["weather"] == w] for w in sorted({r["weather"] for r in rows})}
    return {
        "sequences": len(rows),
        "true": sum(r["true_in"] + r["true_out"] for r in rows),
        "counted": sum(r["counted_in"] + r["counted_out"] for r in rows),
        "error": _error(rows),
        "error_per_weather": {w: _error(rs) for w, rs in per_weather.items()},
        "ms_per_frame": round(float(np.median([r["ms_per_frame"] for r in rows])), 1),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help=".pt or .onnx")
    ap.add_argument("--src", required=True, help="raw UA-DETRAC folder (XML annotations and image folders)")
    ap.add_argument("--out", required=True, help="CSV file, one row per sequence (rows are appended)")
    ap.add_argument("--line", default="0,0.6,1,0.6", help="counting segment x1,y1,x2,y2 (normalised)")
    ap.add_argument("--step", type=int, default=1, help="give the prototype every n-th frame")
    ap.add_argument("--every", type=int, default=1, help="use every n-th test sequence")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    rows = run(a.model, a.src, a.out, a.line, a.step, a.every, imgsz=a.imgsz, conf=a.conf, device=a.device)
    print(json.dumps(summary(rows), indent=2))


if __name__ == "__main__":
    main()
