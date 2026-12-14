"""Convert benchmark datasets to YOLO format.

    python -m dtvd.data.convert visdrone --src data/raw/visdrone --out data/processed/visdrone [--classes vehicles]
    python -m dtvd.data.convert uadetrac --src data/raw/ua-detrac --out data/processed/uadetrac [--stride 10]
    python -m dtvd.data.convert bdd100k  --src data/raw/bdd100k  --out data/processed/bdd100k
    python -m dtvd.data.convert aicity   --src data/raw/aicity   --out data/processed/aicity [--roi-mask]
    python -m dtvd.data.convert coco     --json x.json --images dir --split train --out data/processed/name

Class presets (--classes): all (official label set, for comparison with published results),
vehicles (motor-vehicle classes only, default), single (one 'vehicle' class, for cross-dataset tests).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import aicity, bdd100k, coco, uadetrac, visdrone

CONVERTERS = {
    "visdrone": visdrone.convert,
    "uadetrac": uadetrac.convert,
    "bdd100k": bdd100k.convert,
    "aicity": aicity.convert,
    "coco": coco.convert,
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", choices=sorted(CONVERTERS))
    ap.add_argument("--src", help="raw dataset root")
    ap.add_argument("--out", required=True, help="output dataset folder")
    ap.add_argument("--classes", choices=["all", "vehicles", "single"], help="class preset (dataset default if unset)")
    ap.add_argument("--stride", type=int, help="video datasets: keep 1 frame every N (default 10)")
    ap.add_argument("--val-every", type=int, help="uadetrac: every N-th train sequence becomes the val split")
    ap.add_argument("--no-mask-ignored", action="store_true", help="do not grey out annotated 'ignore' regions")
    ap.add_argument("--image-mode", default="symlink", choices=["symlink", "hardlink", "copy"])
    ap.add_argument("--roi-mask", action="store_true", help="aicity: grey out pixels outside the camera ROI")
    ap.add_argument("--labels-train", help="bdd100k: explicit train label json")
    ap.add_argument("--labels-val", help="bdd100k: explicit val label json")
    ap.add_argument("--json", dest="json_path", help="coco: annotation json")
    ap.add_argument("--images", help="coco: image folder")
    ap.add_argument("--split", default="train", help="coco: split name to write")
    ap.add_argument("--keep", nargs="*", help="coco: class names to keep (in this order)")
    a = ap.parse_args()

    kw = {"image_mode": a.image_mode}
    if a.classes:
        kw["classes"] = a.classes
    if a.dataset in {"uadetrac", "aicity"} and a.stride:
        kw["stride"] = a.stride
    if a.dataset == "uadetrac" and a.val_every:
        kw["val_every"] = a.val_every
    if a.dataset in {"visdrone", "uadetrac"}:
        kw["mask_ignored"] = not a.no_mask_ignored
    if a.dataset == "aicity":
        kw["roi_mask"] = a.roi_mask
    if a.dataset == "bdd100k":
        kw.update(labels_train=a.labels_train, labels_val=a.labels_val)
    if a.dataset == "coco":
        kw.update(json_path=a.json_path, images=a.images, split=a.split, keep=a.keep)
        kw.pop("classes", None)
    elif not a.src:
        ap.error("--src is required")

    data_yaml = CONVERTERS[a.dataset](a.src, a.out, **kw)
    stats = json.loads((Path(a.out) / "stats.json").read_text())
    print(f"\nwrote {data_yaml}")
    for split, s in stats["splits"].items():
        print(
            f"  {split:5s}: {s['images']:6d} images, {s['boxes']:8d} boxes ({s['boxes_per_image']}/img), scale {s['per_scale']}"
        )


if __name__ == "__main__":
    main()
