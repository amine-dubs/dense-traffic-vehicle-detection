import json

import pandas as pd

from dtvd.thesis import generate, latex_table, tex_escape


def test_escape_and_bold_ties():
    assert tex_escape("a_b%") == r"a\_b\%"
    df = pd.DataFrame({"model": ["yolov8n", "yolov8n-hybrid"], "AP": [0.1234, 0.12341], "lat": [10.0, 12.0]})
    t = latex_table(df, [("model", "M", "str", None), ("AP", "AP", "pct", "max"), ("lat", "ms", "f1", "min")], "c", "l")
    assert t.count(r"\textbf{12.3}") == 2  # equal once rounded -> both bold
    assert r"\textbf{10.0}" in t and "yolov8n-hybrid (ours)" in t


def test_generate_skips_smoke_and_writes_placeholders(tmp_path):
    res = tmp_path / "results"
    (res / "smoke").mkdir(parents=True)
    pd.DataFrame({"model": ["x"], "AP": [0.5], "GFLOPs": [1.0], "params_M": [1.0]}).to_csv(
        res / "smoke" / "comparison.csv", index=False
    )
    (res / "visdrone").mkdir()
    data = tmp_path / "data" / "visdrone"
    data.mkdir(parents=True)
    (data / "stats.json").write_text(
        json.dumps(
            {
                "dataset": "VisDrone",
                "classes": ["car"],
                "splits": {
                    "val": {
                        "images": 2,
                        "boxes": 10,
                        "boxes_per_image": 5.0,
                        "per_class": {},
                        "per_scale": {"small": 4},
                    }
                },
            }
        )
    )
    files = generate(res, tmp_path / "data", tmp_path / "report")
    assert "tables/main_visdrone.tex" in files and not any("smoke" in f for f in files)
    assert "Pending" in (tmp_path / "report" / "tables" / "main_visdrone.tex").read_text()
    assert "VisDrone" in (tmp_path / "report" / "tables" / "datasets.tex").read_text()
