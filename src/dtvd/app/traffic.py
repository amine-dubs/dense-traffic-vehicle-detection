"""Traffic-monitoring prototype: detect + track vehicles in a video / stream / image sequence and report
counts (per class and direction), density (occupancy level) and flow rate.

    python -m dtvd.app.traffic --model runs/visdrone/yolov8n-hybrid/weights/best.pt --source traffic.mp4 \
        --line 0,0.6,1,0.6 --roi "0.05,0.35;0.95,0.35;0.95,0.95;0.05,0.95" --out runs/app/demo

Sources: a video file, an RTSP/HTTP stream URL, a webcam index (0), or a folder of frames (e.g. a
UA-DETRAC sequence ``Insight-MVT_Annotation_Test/MVI_40701``). Models: trained .pt or exported .onnx
(FP32/INT8). COCO weights also work (vehicle classes are selected by name).

Outputs in ``--out``: ``annotated.mp4``, ``frames.csv`` (per-frame counts / density / flow / speed),
``events.csv`` (each line crossing), ``summary.json`` and ``timeline.png``.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from ..viz import SERIES
from .analytics import VEHICLE_NAMES, DensityMeter, FlowMeter, LineCounter, parse_points

LEVEL_BGR = {"free": (35, 172, 10), "moderate": (21, 179, 251), "dense": (89, 138, 241), "congested": (61, 60, 220)}


def _bgr(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)


def _source_fps(source: str, default: float) -> float:
    p = Path(source)
    if p.is_file():
        cap = cv2.VideoCapture(str(p))
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        if fps and fps > 0:
            return float(fps)
    return default


def _panel(img, lines: list[tuple[str, tuple]], x=10, y=10):
    """Semi-transparent info panel with text lines [(text, bgr)]."""
    h = 20 * len(lines) + 12
    w = max(cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0] for t, _ in lines) + 20
    overlay = img.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), (25, 25, 25), -1)
    cv2.addWeighted(overlay, 0.65, img, 0.35, 0, img)
    for i, (t, col) in enumerate(lines):
        cv2.putText(img, t, (x + 10, y + 22 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)


def run(a) -> dict:
    from ultralytics import YOLO

    from ..utils import select_device

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model = YOLO(a.model, task="detect")
    names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))
    wanted = set(a.classes) if a.classes else VEHICLE_NAMES
    cls_ids = [i for i, n in names.items() if n in wanted]
    if not cls_ids:
        raise SystemExit(f"none of {sorted(wanted)} in model classes {list(names.values())}")
    colors = {cid: _bgr(SERIES[k % len(SERIES)]) for k, cid in enumerate(cls_ids)}  # fixed order by class id
    fps_src = a.fps or _source_fps(a.source, 25.0)

    counter = density = None
    flow = FlowMeter(window_s=a.flow_window)
    writer = None
    frames_rows, t_start = [], time.perf_counter()
    stream = model.track(
        source=a.source, stream=True, persist=True, tracker=a.tracker, imgsz=a.imgsz, conf=a.conf, iou=a.iou,
        classes=cls_ids, device=select_device(a.device), verbose=False, vid_stride=a.vid_stride,
    )  # fmt: skip
    for fi, r in enumerate(stream):
        if a.max_frames and fi >= a.max_frames:
            break
        tic = time.perf_counter()
        img = r.orig_img.copy()
        h, w = img.shape[:2]
        if counter is None:
            ln = parse_points(a.line, w, h)
            counter = LineCounter(ln[0], ln[1])
            density = DensityMeter(parse_points(a.roi, w, h), w * h, tuple(a.density_thresholds))
        t = fi * a.vid_stride / fps_src

        b = r.boxes
        xyxy = b.xyxy.cpu().numpy() if len(b) else np.zeros((0, 4))
        cls = b.cls.cpu().numpy().astype(int) if len(b) else np.zeros(0, int)
        ids = b.id.cpu().numpy().astype(int) if (len(b) and b.id is not None) else np.full(len(xyxy), -1)
        centers = np.stack([(xyxy[:, 0] + xyxy[:, 2]) / 2, (xyxy[:, 1] + xyxy[:, 3]) / 2], 1) if len(xyxy) else []
        tracked = ids >= 0
        new = counter.update(
            ids[tracked].tolist(), [tuple(c) for c in np.asarray(centers)[tracked]], [names[c] for c in cls[tracked]], t
        )
        dens = density.measure(xyxy)
        rate = flow.update(len(new), t)

        if not a.no_video:
            for (x1, y1, x2, y2), c, tid in zip(xyxy.astype(int), cls, ids):
                cv2.rectangle(img, (x1, y1), (x2, y2), colors[c], 2)
                if a.show_ids and tid >= 0:
                    cv2.putText(img, str(tid), (x1, max(12, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, colors[c], 1)
            p1, p2 = tuple(counter.a.astype(int)), tuple(counter.b.astype(int))
            cv2.line(img, p1, p2, (20, 20, 20), 5, cv2.LINE_AA)
            cv2.line(img, p1, p2, (255, 255, 255), 2, cv2.LINE_AA)
            if density.roi is not None:
                cv2.polylines(img, [density.roi.astype(np.int32)], True, (230, 230, 230), 1, cv2.LINE_AA)
            per_cls = Counter()
            for (n, _), k in counter.counts.items():
                per_cls[n] += k
            lines = [
                (f"in {counter.total('in')}   out {counter.total('out')}   flow {rate:.1f} veh/min", (255, 255, 255)),
                (f"in view {dens['count']}   occupancy {100 * dens['occupancy']:.1f}%   {dens['level']}",
                 LEVEL_BGR[dens["level"]]),
            ] + [(f"{n}: {k}", colors[cid]) for cid in cls_ids if (k := per_cls.get(n := names[cid]))]  # fmt: skip
            _panel(img, lines)
            if writer is None:
                writer = cv2.VideoWriter(str(out / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                         fps_src / a.vid_stride, (w, h))  # fmt: skip
            writer.write(img)

        sp = r.speed or {}
        frames_rows.append({
            "frame": fi * a.vid_stride, "time_s": round(t, 3), "vehicles": dens["count"],
            "occupancy": dens["occupancy"], "level": dens["level"], "in": counter.total("in"),
            "out": counter.total("out"), "flow_per_min": round(rate, 2),
            "model_ms": round(sum(sp.get(k, 0.0) for k in ("preprocess", "inference", "postprocess")), 2),
            "overlay_ms": round((time.perf_counter() - tic) * 1000, 2),
        })  # fmt: skip
    if writer is not None:
        writer.release()
    if not frames_rows:
        raise SystemExit("no frames were read from the source")

    wall = time.perf_counter() - t_start
    with open(out / "frames.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(frames_rows[0]))
        wr.writeheader()
        wr.writerows(frames_rows)
    with open(out / "events.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["time_s", "track_id", "class", "direction"])
        wr.writerows(counter.events)
    veh = np.array([r["vehicles"] for r in frames_rows])
    summary = {
        "model": str(a.model), "source": str(a.source), "frames": len(frames_rows),
        "video_seconds": round(frames_rows[-1]["time_s"], 2),
        "crossings": {"in": counter.total("in"), "out": counter.total("out")},
        "crossings_per_class": {f"{n}/{d}": k for (n, d), k in sorted(counter.counts.items())},
        "mean_flow_per_min": round(60 * counter.total() / max(frames_rows[-1]["time_s"], 1e-6), 2),
        "vehicles_in_view": {"mean": round(float(veh.mean()), 2), "max": int(veh.max())},
        "level_share": {k: round(v / len(frames_rows), 3) for k, v in Counter(r["level"] for r in frames_rows).items()},
        "model_ms_median": round(float(np.median([r["model_ms"] for r in frames_rows])), 2),
        "end_to_end_fps": round(len(frames_rows) / wall, 2),
    }  # fmt: skip
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    timeline(frames_rows, out / "timeline.png")
    return summary


def timeline(rows: list[dict], path: Path) -> None:
    """Two stacked single-measure panels (no dual axis): vehicles in view, and cumulative crossings."""
    from ..viz import SERIES, TEXT_2, setup

    plt = setup()
    t = [r["time_s"] for r in rows]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 4.2), sharex=True)
    ax1.plot(t, [r["vehicles"] for r in rows], color=SERIES[0])
    ax1.set_title("Vehicles in view")
    ax1.set_ylim(bottom=0)
    ax2.plot(t, [r["in"] + r["out"] for r in rows], color=SERIES[0])
    ax2.set_title("Cumulative line crossings")
    ax2.set_ylim(bottom=0)
    ax2.set_xlabel("video time (s)")
    for ax in (ax1, ax2):
        ax.yaxis.label.set_color(TEXT_2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help=".pt or .onnx")
    ap.add_argument("--source", required=True, help="video file, stream URL, webcam index or frame folder")
    ap.add_argument("--out", default="runs/app/latest")
    ap.add_argument("--line", default="0,0.5,1,0.5", help="counting segment x1,y1,x2,y2 (normalised)")
    ap.add_argument("--roi", help="density region polygon 'x,y;x,y;...' (normalised); default full frame")
    ap.add_argument("--density-thresholds", type=float, nargs=3, default=[0.05, 0.15, 0.30],
                    help="occupancy limits for free/moderate/dense (above = congested)")  # fmt: skip
    ap.add_argument("--classes", nargs="*", help="class names to keep (default: all vehicle classes)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--tracker", default="bytetrack.yaml")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--fps", type=float, help="source frame rate (read from the video when possible, else 25)")
    ap.add_argument("--vid-stride", type=int, default=1, help="process every n-th frame")
    ap.add_argument("--flow-window", type=float, default=60.0, help="seconds for the flow-rate window")
    ap.add_argument("--max-frames", type=int)
    ap.add_argument("--show-ids", action="store_true")
    ap.add_argument("--no-video", action="store_true", help="skip writing annotated.mp4 (faster)")
    a = ap.parse_args()
    s = run(a)
    print(json.dumps(s, indent=2))
    print(f"outputs in {a.out}")


if __name__ == "__main__":
    main()
