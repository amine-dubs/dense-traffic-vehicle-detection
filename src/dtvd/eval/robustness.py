"""Robustness benchmark under degraded conditions (rain, fog, night, ...).

1. **Synthetic** corruptions (:mod:`dtvd.eval.corruptions`) applied to the clean val split at
   severities 1-5 -> mPC (mean AP under corruption) and rPC = mPC / clean AP (Michaelis et al. 2019).
2. **Real** adverse-condition subsets written by the converters (e.g. BDD100K ``splits/val_weather_rainy.txt``,
   ``val_weather_foggy.txt``, ``val_timeofday_night.txt``; UA-DETRAC ``val_weather_night.txt`` ...).

    python -m dtvd.eval.robustness --models runs/.../yolov8n/weights/best.pt runs/.../yolov8n-hybrid/weights/best.pt \
        --data data/processed/visdrone/data.yaml --corruptions rain fog night --severities 1 3 5 \
        --out results/robustness_visdrone.csv

Corrupted images are cached under ``data/corrupted/<dataset>/<corruption>/s<severity>/`` and reused.
``--preview fig.jpg`` saves an example grid for the report.
"""

from __future__ import annotations

import argparse
import random
import zlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from ..data.common import link_or_copy, read_image_list
from ..models.builder import REPO_ROOT
from .coco import evaluate, label_path, split_images
from .corruptions import CORRUPTIONS, WEATHER, corrupt


def corrupted_split(images: list[Path], dataset: str, name: str, severity: int, cache: Path) -> list[Path]:
    root = cache / dataset / name / f"s{severity}"
    out = []
    for img in tqdm(images, desc=f"{name} s{severity}", leave=False):
        dst = root / "images" / "val" / img.name
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            im = cv2.imread(str(img))
            cv2.imwrite(str(dst), corrupt(im, name, severity, seed=zlib.crc32(img.stem.encode())))
        lbl = label_path(img)
        if lbl.exists():
            link_or_copy(lbl, root / "labels" / "val" / lbl.name)
        out.append(dst)
    return out


def preview(image: Path, out: str, names: list[str], severities=(1, 3, 5), width: int = 480) -> None:
    im = cv2.imread(str(image))
    im = cv2.resize(im, (width, int(im.shape[0] * width / im.shape[1])))
    rows = []
    for n in names:
        tiles = [im] + [corrupt(im, n, s, seed=0) for s in severities]
        row = np.concatenate(tiles, 1)
        cv2.putText(row, n, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        rows.append(row)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(out, np.concatenate(rows, 0))
    print(f"preview saved to {out} (columns: clean, severities {list(severities)})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True, help="trained .pt / .onnx")
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--corruptions", nargs="*", default=WEATHER,
                    help=f"subset of {list(CORRUPTIONS)} or 'all'; nothing: only the real conditions")  # fmt: skip
    ap.add_argument("--severities", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    ap.add_argument("--no-real", action="store_true", help="skip real adverse-condition subsets")
    ap.add_argument("--max-images", type=int, help="random subset of the split (CPU budget)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--cache", default=str(REPO_ROOT / "data" / "corrupted"))
    ap.add_argument("--preview", help="save an example grid image and continue")
    ap.add_argument("--out", required=True, help="csv with one row per (model, condition, severity)")
    a = ap.parse_args()

    names = list(CORRUPTIONS) if a.corruptions == ["all"] else a.corruptions
    cfg = yaml.safe_load(Path(a.data).read_text())
    dataset = Path(cfg.get("path", Path(a.data).parent)).name
    images = split_images(a.data, a.split)
    if a.max_images and len(images) > a.max_images:
        images = sorted(random.Random(0).sample(images, a.max_images))
    if a.preview:
        preview(images[0], a.preview, names)

    conditions = [("clean", 0, images)]
    for n in names:
        for s in a.severities:
            conditions.append((n, s, corrupted_split(images, dataset, n, s, Path(a.cache))))
    if not a.no_real:
        root = Path(cfg.get("path", Path(a.data).parent))
        for f in sorted((root / "splits").glob(f"{a.split}_*.txt")) if (root / "splits").exists() else []:
            real = read_image_list(f)
            if real:
                conditions.append((f"real:{f.stem[len(a.split) + 1:]}", 0, real))

    rows = []
    for m in a.models:
        for cond, sev, imgs in conditions:
            r = evaluate(m, a.data, a.split, a.imgsz, a.device, images=imgs)
            rows.append(
                {
                    "model": m,
                    "condition": cond,
                    "severity": sev,
                    "images": len(imgs),
                    "AP": r["AP"],
                    "AP50": r["AP50"],
                    "AP_small": r.get("AP_small"),
                }
            )
            print(f"{Path(m).parent.parent.name:28s} {cond:22s} s{sev}  AP={r['AP']:.4f}  AP50={r['AP50']:.4f}")
    df = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)

    # summary: clean AP, mPC, rPC and per-corruption mean AP
    syn = df[~df.condition.isin(["clean"]) & ~df.condition.str.startswith("real:")]
    summ = []
    for m, g in df.groupby("model", sort=False):
        clean = float(g[g.condition == "clean"].AP.iloc[0])
        s = syn[syn.model == m]
        mpc = float(s.AP.mean()) if len(s) else float("nan")
        row = {"model": m, "clean_AP": clean, "mPC": round(mpc, 4), "rPC": round(mpc / clean, 4) if clean else None}
        row.update({f"AP_{c}": round(float(v), 4) for c, v in s.groupby("condition").AP.mean().items()})
        row.update(
            {c: round(float(v), 4) for c, v in g[g.condition.str.startswith("real:")].set_index("condition").AP.items()}
        )
        summ.append(row)
    summary = pd.DataFrame(summ)
    out_sum = Path(a.out).with_name(Path(a.out).stem + "_summary.csv")
    summary.to_csv(out_sum, index=False)
    print("\n" + summary.to_string(index=False))
    print(f"\nsaved {a.out} and {out_sum}")


if __name__ == "__main__":
    main()
