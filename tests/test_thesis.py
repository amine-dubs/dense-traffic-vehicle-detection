import json

import pandas as pd

from dtvd.thesis import generate, latex_table, sizes_figure, sizes_frame, tex_escape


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


def _training_files(d, model, maps, gates):
    """Write a run's Ultralytics results.csv (as curves/<model>.csv) and gates.csv (as gates/<model>.csv)."""
    (d / "curves").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {"epoch": range(1, len(maps) + 1), "metrics/mAP50(B)": [m + 0.1 for m in maps], "metrics/mAP50-95(B)": maps}
    ).to_csv(d / "curves" / f"{model}.csv", index=False)
    if gates:
        (d / "gates").mkdir(exist_ok=True)
        rows = [{"epoch": e + 1, "L9.SS2D#0": g, "L15.GCBlock#1": g / 2} for e, g in enumerate(gates)]
        pd.DataFrame(rows).to_csv(d / "gates" / f"{model}.csv", index=False)


def test_generate_writes_training_and_gate_tables_without_a_pending_main_table_for_pilots(tmp_path):
    res = tmp_path / "results"
    pilot = res / "pilot_visdrone"
    _training_files(pilot, "yolov8n", [0.10, 0.20, 0.15], None)
    _training_files(pilot, "yolov8n-hybrid-groups", [0.11, 0.18, 0.19], [0.01, 0.02, 0.03])
    files = generate(res, tmp_path / "data", tmp_path / "report")
    assert "tables/main_pilot_visdrone.tex" not in files
    training = (tmp_path / "report" / "tables" / "training_pilot_visdrone.tex").read_text()
    # last epoch 15.0 / best 20.0 at epoch 2 for yolov8n; last = best = 19.0 at epoch 3 for the hybrid
    assert "yolov8n & 3 & 15.0 & 25.0 & 20.0 & 2" in training
    assert "yolov8n-hybrid-groups (ours) & 3 & \\textbf{19.0}" in training
    gates = (tmp_path / "report" / "tables" / "gates_pilot_visdrone.tex").read_text()
    assert "yolov8n-hybrid-groups (ours) & 3 & 0.030 & 0.015" in gates and "L9 SS2D" in gates


def test_gates_off_table(tmp_path):
    d = tmp_path / "results" / "visdrone" / "gates_off"
    d.mkdir(parents=True)
    rows = [("none", 0.2213, 0.3560, 0.1050), ("L9.SS2D#0", 0.2129, 0.3394, 0.1009), ("L21.GCBlock#0", 0.2212, 0.3559, 0.1049), ("all", 0.2030, 0.3271, 0.0950)]
    pd.DataFrame(rows, columns=["off", "AP", "AP50", "AP_small"]).to_csv(d / "yolov8n-hybrid.csv", index=False)
    files = generate(tmp_path / "results", tmp_path / "data", tmp_path / "report")
    assert "tables/gates_off_visdrone.tex" in files
    t = (tmp_path / "report" / "tables" / "gates_off_visdrone.tex").read_text()
    assert "\\label{tab:gates_off_visdrone}" in t
    assert "yolov8n-hybrid (ours) & none & 22.1 & 35.6 & 10.5 & 0.0" in t
    assert "yolov8n-hybrid (ours) & L9 SS2D & 21.3 & 33.9 & 10.1 & -0.8" in t
    assert "yolov8n-hybrid (ours) & L21 GCBlock & 22.1 & 35.6 & 10.5 & 0.0 \\\\" in t  # no "-0.0"
    assert "yolov8n-hybrid (ours) & all & 20.3 & 32.7 & 9.5 & -1.8" in t


def test_sizes_table_joins_accuracy_and_latency_by_model_and_input_size(tmp_path):
    d = tmp_path / "results" / "visdrone_testdev"
    (d / "sizes").mkdir(parents=True)
    (d / "speed").mkdir()
    acc = [("yolov8n", 640, 0.1821, 0.0693, 0.149), ("yolov8n", 1024, 0.2105, 0.1100, 0.230),
           ("yolov8n-hybrid-core", 640, 0.1879, 0.0714, 0.148)]  # fmt: skip
    for m in ("yolov8n", "yolov8n-hybrid-core"):
        rows = [r for r in acc if r[0] == m]
        pd.DataFrame(rows, columns=["model", "imgsz", "AP", "AP_small", "AR_small"]).to_csv(d / "sizes" / f"{m}.csv")
    speed = [("yolov8n", "torch-fp16", "cuda:0", 640, 4.0), ("yolov8n", "torch-fp32", "cuda:0", 640, 8.1),
             ("yolov8n", "torch-fp32", "cpu/4thr", 640, 102.2),
             ("yolov8n-hybrid-core", "torch-fp16", "cuda:0", 640, 6.5),
             ("yolov8n-hybrid", "torch-fp16", "cuda:0", 640, 7.5)]  # fmt: skip
    cols = ["model", "backend", "device", "imgsz", "latency_ms"]
    pd.DataFrame(speed, columns=cols).to_csv(d / "speed" / "t4_640.csv", index=False)
    files = generate(tmp_path / "results", tmp_path / "data", tmp_path / "report")
    assert "tables/sizes_visdrone_testdev.tex" in files
    t = (tmp_path / "report" / "tables" / "sizes_visdrone_testdev.tex").read_text()
    assert "yolov8n & 640 & 18.2 & 6.9 & 0.149 & 4.0 & 102.2 \\\\" in t  # FP16 when the GPU was timed in both
    assert "yolov8n & 1024 & 21.1 & 11.0 & 0.230 & -- & -- \\\\" in t
    assert "yolov8n-hybrid-core (ours) & 640 & 18.8 & 7.1 & 0.148 & 6.5 & -- \\\\" in t
    assert "yolov8n-hybrid (ours)" not in t  # timed but not scored: no row
    assert "figures/sizes_visdrone_testdev.pdf" in files


def test_sizes_figure_draws_at_most_three_models_full_curves_first(tmp_path):
    runs = [("yolov8n-p2-hybrid", [640, 1024]), ("yolov8n", [512, 640, 1024]), ("yolov8n-p2", [640, 1024]),
            ("yolov8n-hybrid-core", [512, 640, 1024])]  # fmt: skip
    acc = {m: pd.DataFrame({"model": m, "imgsz": s, "AP": [0.15 + 0.01 * i for i in range(len(s))]}) for m, s in runs}
    rows = [(m, "torch-fp32", "cpu/4thr", s, 100.0 + s / 10) for m, sizes in runs for s in sizes]
    speed = pd.DataFrame(rows, columns=["model", "backend", "device", "imgsz", "latency_ms"])
    # four colours fail the all-pairs check, so the P2 hybrid (two sizes, sorts after yolov8n-p2) stays table-only
    assert sizes_figure(sizes_frame(acc, speed), tmp_path / "f.pdf") == ["yolov8n", "yolov8n-hybrid-core", "yolov8n-p2"]
    assert (tmp_path / "f.pdf").read_bytes()[:4] == b"%PDF"
    assert sizes_figure(sizes_frame(acc, None), tmp_path / "g.pdf") == []  # no latency, no figure
    assert not (tmp_path / "g.pdf").exists()
