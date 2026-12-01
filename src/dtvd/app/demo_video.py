"""Make a short test video by panning a camera window across a (dense) still image.

Static vehicles drift through the frame, so they cross a counting line: a quick way to exercise the
tracker / counter / overlay without a real traffic video. For real demos use a traffic video or a
UA-DETRAC frame folder instead.

    python -m dtvd.app.demo_video --image data/raw/visdrone/VisDrone2019-DET-val/images/0000295_01000_d_0000026.jpg \
        --out runs/app/pan_demo.mp4 --frames 150
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

def make(image: str, out: str, frames: int = 150, size: tuple[int, int] = (960, 540), fps: float = 25.0,
         axis: str = "x") -> Path:  # fmt: skip
    img = cv2.imread(image)
    if img is None:
        raise FileNotFoundError(image)
    W, H = size
    if img.shape[1] < W or img.shape[0] < H:
        s = max(W / img.shape[1], H / img.shape[0])
        img = cv2.resize(img, None, fx=s, fy=s)
    span = (img.shape[1] - W) if axis == "x" else (img.shape[0] - H)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    wr = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for i in range(frames):
        o = int(round(span * i / max(frames - 1, 1)))
        crop = img[:H, o : o + W] if axis == "x" else img[o : o + H, :W]
        wr.write(crop)
    wr.release()
    return Path(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--axis", choices=["x", "y"], default="x")
    a = ap.parse_args()
    print(make(a.image, a.out, a.frames, axis=a.axis))


if __name__ == "__main__":
    main()
