"""Download helpers. Only VisDrone is directly downloadable; the others need registration.

python -m dtvd.data.download visdrone --out data/raw/visdrone --splits train val test-dev
python -m dtvd.data.download weights --names yolov8n.pt yolo11n.pt   # pretrained checkpoints -> weights/
python -m dtvd.data.download uadetrac|bdd100k|aicity      # prints instructions
"""

from __future__ import annotations

import argparse
import urllib.request
import zipfile
from pathlib import Path

WEIGHTS_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/{}"
DEFAULT_WEIGHTS = ["yolov8n.pt", "yolo11n.pt"]
VISDRONE_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-{}.zip"

INSTRUCTIONS = {
    "uadetrac": """UA-DETRAC (official site offline). Use a Kaggle mirror, e.g.:
    pip install kaggle   # put kaggle.json in ~/.kaggle (Kaggle > Settings > API)
    kaggle datasets list -s "ua-detrac"
    kaggle datasets download -d <owner>/<dataset> -p data/raw/ua-detrac --unzip
  On a Kaggle notebook simply "Add data" -> search UA-DETRAC (no download needed: /kaggle/input/...).
  You need the XML annotations (DETRAC-Train/Test-Annotations-XML) and the Insight-MVT image folders.
  Then: python -m dtvd.data.convert uadetrac --src data/raw/ua-detrac --out data/processed/uadetrac""",
    "bdd100k": """BDD100K: register at https://bdd-data.berkeley.edu (free, academic) and download
  '100K Images' and 'Detection 2020 Labels' into data/raw/bdd100k
  Then: python -m dtvd.data.convert bdd100k --src data/raw/bdd100k --out data/processed/bdd100k""",
    "aicity": """AI City Challenge: request access at https://www.aicitychallenge.org (data-access form).
  CityFlow (MTMC) -> python -m dtvd.data.convert aicity --src data/raw/aicity --out data/processed/aicity
  FishEye8K (2024 Track 4, COCO json) -> python -m dtvd.data.convert coco --json ... --images ... --split train""",
}


def download_visdrone(out: str, splits: list[str]) -> None:
    out_p = Path(out)
    out_p.mkdir(parents=True, exist_ok=True)
    for s in splits:
        if (out_p / f"VisDrone2019-DET-{s}").exists():
            print(f"[skip] {s} already extracted")
            continue
        z = out_p / f"VisDrone2019-DET-{s}.zip"
        if not z.exists():
            print(f"downloading {s} ...")
            urllib.request.urlretrieve(VISDRONE_URL.format(s), z)
        with zipfile.ZipFile(z) as f:
            f.extractall(out_p)
        z.unlink()
        print(f"[ok] {s}")


def download_weights(out: str, names: list[str]) -> None:
    """Fetch COCO-pretrained checkpoints with urllib (honours HTTPS_PROXY).

    Model specs resolve `pretrained: yolov8n.pt` to weights/yolov8n.pt first, so training never depends on
    Ultralytics' own auto-download, whose online check (DNS lookups) fails behind some proxies/firewalls.
    """
    out_p = Path(out)
    out_p.mkdir(parents=True, exist_ok=True)
    for n in names:
        dst = out_p / n
        if dst.exists() and dst.stat().st_size > 100_000:
            print(f"[skip] {dst}")
            continue
        print(f"downloading {n} ...")
        urllib.request.urlretrieve(WEIGHTS_URL.format(n), dst)
        print(f"[ok] {dst} ({dst.stat().st_size / 2**20:.1f} MB)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", choices=["visdrone", "weights", "uadetrac", "bdd100k", "aicity"])
    ap.add_argument("--out", help="output folder (default: data/raw/visdrone or weights/)")
    ap.add_argument("--names", nargs="+", default=DEFAULT_WEIGHTS, help="weights: checkpoint file names")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test-dev"])
    a = ap.parse_args()
    if a.dataset == "visdrone":
        download_visdrone(a.out or "data/raw/visdrone", a.splits)
    elif a.dataset == "weights":
        download_weights(a.out or "weights", a.names)
    else:
        print(INSTRUCTIONS[a.dataset])


if __name__ == "__main__":
    main()
