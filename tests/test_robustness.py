import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from dtvd.eval import robustness


def test_real_condition_subsets_are_scored_when_the_folder_has_a_space(monkeypatch, tmp_path):
    root = tmp_path / "Vehicle detection" / "ds"
    images = [root / "images" / "val" / f"{n}.jpg" for n in "ab"]
    for f in images:
        f.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(f), np.full((48, 64, 3), 128, np.uint8))
    (root / "splits").mkdir()
    (root / "splits" / "val_weather_night.txt").write_text(f"{images[1]}\n")
    (root / "data.yaml").write_text(yaml.safe_dump({"path": str(root), "val": "images/val", "names": {0: "car"}}))
    scored = []

    def evaluate(model, data, split, imgsz, device, images):
        scored.append([Path(p) for p in images])
        return {"AP": 0.5, "AP50": 0.6, "AP_small": 0.1}

    monkeypatch.setattr(robustness, "evaluate", evaluate)
    out = tmp_path / "r.csv"
    args = f"--corruptions night --severities 1 --cache {(tmp_path / 'cache').as_posix()} --out {out.as_posix()}"
    monkeypatch.setattr(sys, "argv", ["robustness", "--models", "m.pt", "--data", str(root / "data.yaml"), *args.split()])
    robustness.main()
    assert scored[0] == images and scored[-1] == [images[1]]
    rows = pd.read_csv(out)
    assert list(rows.condition) == ["clean", "night", "real:weather_night"] and list(rows.images) == [2, 2, 1]
