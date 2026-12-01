"""Download helpers. Only VisDrone is directly downloadable; the others need registration.

    python -m dtvd.data.download visdrone --out data/raw/visdrone --splits train val test-dev
    python -m dtvd.data.download uadetrac|bdd100k|aicity      # prints instructions
"""

from __future__ import annotations

import argparse
import urllib.request
import zipfile
from pathlib import Path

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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", choices=["visdrone", "uadetrac", "bdd100k", "aicity"])
    ap.add_argument("--out", default="data/raw/visdrone")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test-dev"])
    a = ap.parse_args()
    if a.dataset == "visdrone":
        download_visdrone(a.out, a.splits)
    else:
        print(INSTRUCTIONS[a.dataset])


if __name__ == "__main__":
    main()
