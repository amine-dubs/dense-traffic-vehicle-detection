"""Traffic analytics on top of tracked detections: line counting, density / occupancy, flow rate.

Pure Python + NumPy (no model, no video) so the logic is unit-tested independently.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np

VEHICLE_NAMES = {
    "car", "van", "truck", "bus", "motor", "motorcycle", "tricycle", "awning-tricycle", "vehicle", "others", "train",
}  # fmt: skip


def parse_points(spec: str | None, w: int, h: int) -> np.ndarray | None:
    """'x1,y1;x2,y2;...' or 'x1,y1,x2,y2' in normalised [0,1] coordinates -> (K, 2) pixel array."""
    if not spec:
        return None
    vals = [float(v) for v in spec.replace(";", ",").split(",") if v.strip()]
    if len(vals) % 2:
        raise ValueError(f"odd number of coordinates in {spec!r}")
    pts = np.array(vals, dtype=np.float64).reshape(-1, 2)
    return pts * np.array([w, h], dtype=np.float64)


def _cross(o, a, b) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def segments_intersect(p1, p2, q1, q2) -> bool:
    """Proper intersection test of segments p1p2 and q1q2 (touching counts)."""
    d1, d2 = _cross(q1, q2, p1), _cross(q1, q2, p2)
    d3, d4 = _cross(p1, p2, q1), _cross(p1, p2, q2)
    if ((d1 > 0) != (d2 > 0) or d1 == 0 or d2 == 0) and ((d3 > 0) != (d4 > 0) or d3 == 0 or d4 == 0):
        return (min(p1[0], p2[0]) <= max(q1[0], q2[0]) and min(q1[0], q2[0]) <= max(p1[0], p2[0])
                and min(p1[1], p2[1]) <= max(q1[1], q2[1]) and min(q1[1], q2[1]) <= max(p1[1], p2[1]))  # fmt: skip
    return False


@dataclass
class LineCounter:
    """Counts each track once when its centre moves across the counting segment a->b.

    Direction 'in' = from the left side of a->b to the right side (image coordinates), 'out' otherwise.
    """

    a: np.ndarray
    b: np.ndarray
    last: dict = field(default_factory=dict)
    counted: set = field(default_factory=set)
    counts: Counter = field(default_factory=Counter)  # (class_name, direction) -> n
    events: list = field(default_factory=list)  # (time_s, track_id, class_name, direction)

    def update(self, ids, centers, names, t: float) -> list[tuple]:
        new = []
        for tid, c, name in zip(ids, centers, names):
            prev = self.last.get(tid)
            self.last[tid] = c
            if prev is None or tid in self.counted or not segments_intersect(prev, c, self.a, self.b):
                continue
            s_prev, s_now = _cross(self.a, self.b, prev), _cross(self.a, self.b, c)
            if s_prev == s_now:
                continue
            direction = "in" if s_prev < s_now else "out"
            self.counted.add(tid)
            self.counts[(name, direction)] += 1
            ev = (round(t, 3), int(tid), name, direction)
            self.events.append(ev)
            new.append(ev)
        return new

    def total(self, direction: str | None = None) -> int:
        return sum(n for (_, d), n in self.counts.items() if direction in (None, d))


@dataclass
class DensityMeter:
    """Vehicles inside a region of interest and their occupancy (box area / ROI area), mapped to a level.

    The level thresholds are on occupancy (scale-free, works for drone and CCTV views) and should be
    calibrated per camera; defaults: <5 % free, <15 % moderate, <30 % dense, else congested.
    """

    roi: np.ndarray | None  # (K, 2) polygon in pixels, or None for the full frame
    frame_area: float
    thresholds: tuple = (0.05, 0.15, 0.30)
    levels: tuple = ("free", "moderate", "dense", "congested")

    def __post_init__(self):
        if self.roi is not None:
            x, y = self.roi[:, 0], self.roi[:, 1]
            self.area = 0.5 * abs(float(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))
        else:
            self.area = float(self.frame_area)

    def inside(self, centers: np.ndarray) -> np.ndarray:
        if self.roi is None or len(centers) == 0:
            return np.ones(len(centers), dtype=bool)
        import cv2

        poly = self.roi.astype(np.float32).reshape(-1, 1, 2)
        return np.array([cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0 for x, y in centers])

    def measure(self, boxes_xyxy: np.ndarray) -> dict:
        if len(boxes_xyxy) == 0:
            return {"count": 0, "occupancy": 0.0, "level": self.levels[0]}
        centers = np.stack([(boxes_xyxy[:, 0] + boxes_xyxy[:, 2]) / 2, (boxes_xyxy[:, 1] + boxes_xyxy[:, 3]) / 2], 1)
        m = self.inside(centers)
        areas = (boxes_xyxy[m, 2] - boxes_xyxy[m, 0]) * (boxes_xyxy[m, 3] - boxes_xyxy[m, 1])
        occ = min(float(areas.sum()) / max(self.area, 1.0), 1.0)
        level = self.levels[int(np.searchsorted(self.thresholds, occ, side="right"))]
        return {"count": int(m.sum()), "occupancy": round(occ, 4), "level": level}


@dataclass
class FlowMeter:
    """Vehicles per minute crossing the line, over a sliding window (default 60 s of video time).

    Until ``min_span_s`` seconds have passed, the count is divided by that span: one vehicle in the first half second
    would otherwise read as 120 vehicles per minute.
    """

    window_s: float = 60.0
    min_span_s: float = 10.0
    times: deque = field(default_factory=deque)

    def update(self, n_new: int, t: float) -> float:
        self.times.extend([t] * n_new)
        while self.times and self.times[0] < t - self.window_s:
            self.times.popleft()
        span = min(max(t, self.min_span_s), self.window_s)
        return 60.0 * len(self.times) / span
