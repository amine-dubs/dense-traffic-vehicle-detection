import json

import pandas as pd

from dtvd.thesis import gates_table, generate, latex_table, main_table, sizes_figure, sizes_frame, tex_escape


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


def test_seeds_table_gives_mean_std_and_gain_paired_by_seed(tmp_path):
    """results/<ds> holds seed 0 and results/<ds>_seed<k> seed k; the seed folders get no tables of their own."""
    res = tmp_path / "results"
    ap = {0: (0.1820, 0.1870, 0.2344, 0.2402), 1: (0.1840, 0.1900, 0.2350, 0.2380), 2: (0.1810, 0.1880, 0.2330, 0.2410)}
    for seed, (plain640, core640, plain1280, core1280) in ap.items():
        d = res / f"visdrone_testdev{f'_seed{seed}' if seed else ''}" / "sizes"
        d.mkdir(parents=True)
        plain = {640: plain640, 1280: plain1280} | ({1024: 0.2269} if seed == 0 else {})  # 1024 px only for seed 0
        for m, rows in (("yolov8n", plain), ("yolov8n-hybrid-core", {640: core640, 1280: core1280})):
            t = pd.DataFrame({"model": m, "imgsz": list(rows), "AP": list(rows.values())})
            t.to_csv(d / f"{m}.csv", index=False)
    (res / "visdrone_testdev_seed1_old").mkdir()  # not a seed folder
    for seed, hybrid in ((0, 0.1890), (1, 0.1910)):  # scores at 640 px can also come from dtvd.eval.coco
        d = res / f"visdrone_testdev{f'_seed{seed}' if seed else ''}"
        for name, ckpt, value in (("yolov8n-hybrid", "best", hybrid), ("yolov8n_last", "last", 0.9)):
            model = f"runs/visdrone/{name.removesuffix('_last')}/weights/{ckpt}.pt"
            (d / f"{name}_coco.json").write_text(json.dumps({"model": model, "imgsz": 640, "AP": value}))
    files = generate(res, tmp_path / "data", tmp_path / "report")
    assert "tables/seeds_visdrone_testdev.tex" in files
    assert not any("_seed1" in f or "_seed2" in f for f in files)
    t = (tmp_path / "report" / "tables" / "seeds_visdrone_testdev.tex").read_text()
    rows = [line for line in t.splitlines() if "&" in line][1:]
    assert rows == [
        r"yolov8n & 640 & 18.2 & 18.4 & 18.1 & 18.2 & 0.2 & -- & -- \\",
        r"yolov8n & 1280 & 23.4 & 23.5 & 23.3 & 23.4 & 0.1 & -- & -- \\",
        r"yolov8n-hybrid (ours) & 640 & 18.9 & 19.1 & -- & 19.0 & 0.1 & +0.7 & 0.0 \\",  # last.pt scores are left out
        r"yolov8n-hybrid-core (ours) & 640 & 18.7 & 19.0 & 18.8 & 18.8 & 0.2 & +0.6 & 0.1 \\",
        r"yolov8n-hybrid-core (ours) & 1280 & 24.0 & 23.8 & 24.1 & 24.0 & 0.2 & +0.6 & 0.3 \\",
    ]


def test_no_seeds_table_without_extra_seeds(tmp_path):
    d = tmp_path / "results" / "visdrone" / "sizes"
    d.mkdir(parents=True)
    pd.DataFrame({"model": ["yolov8n"], "imgsz": [640], "AP": [0.22]}).to_csv(d / "yolov8n.csv", index=False)
    assert not any("seeds" in f for f in generate(tmp_path / "results", tmp_path / "data", tmp_path / "report"))


def test_a_generated_table_is_not_replaced_by_a_pending_box(tmp_path):
    """Dataset statistics and overhead timings are not in a fresh clone: the tables made from them must survive."""
    tables = tmp_path / "report" / "tables"
    tables.mkdir(parents=True)
    (tables / "datasets.tex").write_text("real table")
    files = generate(tmp_path / "results", tmp_path / "data", tmp_path / "report")
    assert (tables / "datasets.tex").read_text() == "real table"
    assert "tables/datasets.tex" not in files
    assert "Pending" in (tables / "overhead.tex").read_text()  # no table yet: the box is written


def test_quantization_table_lists_every_model_format_and_size(tmp_path):
    d = tmp_path / "results" / "visdrone_testdev"
    d.mkdir(parents=True)
    common = {"split": "test", "threads": 4, "AP50": 0.3, "AP_small": 0.1, "FPS": 10.0}
    rows = []
    for m, fmt, size, mb, ap, ms in (
        ("yolov8n", "PyTorch FP32", 640, 12.0, 0.182, 120.0),
        ("yolov8n", "ONNX INT8", 640, 3.3, 0.178, 45.0),
        ("yolov8n-hybrid", "ONNX INT8, blocks FP32", 640, 4.5, 0.184, 60.0),
        ("yolov8n-hybrid", "ONNX INT8", 768, 3.8, 0.2, 80.0),
    ):
        suffix = ".pt" if "Py" in fmt else "_int8.onnx"
        rows.append(
            {"model": f"runs/visdrone/{m}/weights/best{suffix}", "format": fmt, "imgsz": size, "AP": ap}
            | {"latency_ms": ms, "size_MB": mb}
            | common
        )
    (d / "export_int8.json").write_text(json.dumps(rows))
    generate(tmp_path / "results", tmp_path / "data", tmp_path / "report")
    t = (tmp_path / "report" / "tables" / "quantization_visdrone_testdev.tex").read_text()
    assert "yolov8n & ONNX INT8 & 640 & \\textbf{3.3} & 17.8" in t
    assert "yolov8n-hybrid (ours) & ONNX INT8, blocks FP32 & 640 & 4.5 & 18.4" in t
    assert "yolov8n-hybrid (ours) & ONNX INT8 & 768 & 3.8 & \\textbf{20.0}" in t
    assert "4 CPU threads" in t


def test_tables_fit_the_page_and_have_no_empty_column():
    df = pd.DataFrame({"model": ["yolov8n", "yolov8n-hybrid"], "AP": [0.2, 0.3], "params_M": [None, None]})
    cols = [("model", "Model", "str", None), ("params_M", "Params (M)", "f2", "min"), ("AP", "AP", "pct", "max")]
    tex = latex_table(df, cols, "c", "tab:x")
    assert "Params" not in tex and "--" not in tex  # a column without any value says nothing
    assert r"\begin{tabular}{lr}" in tex
    # a table wider than the text is scaled down to it, the others keep their size
    assert r"\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%" in tex


def test_captions_name_the_dataset_and_the_split_not_the_folder():
    df = pd.DataFrame({"model": ["yolov8n"], "AP": [0.2]})
    assert "on VisDrone val (" in main_table(df, "visdrone")
    assert "on VisDrone test-dev (" in main_table(df, "visdrone_testdev")
    gates = {"yolov8n-hybrid": pd.DataFrame({"epoch": [10], "L9.SS2D#0": [0.1]})}
    assert "VisDrone, 10-epoch pilot." in gates_table(gates, "pilot_visdrone")
    assert "on VisDrone." in gates_table(gates, "visdrone")  # training has no split
    assert "on my\\_data (" in main_table(df, "my_data")


def test_dataset_table_uses_the_committed_statistics_when_the_data_is_not_here(tmp_path):
    """A clone has no data/: results/<ds>/dataset_stats.json keeps the rows. Local data wins for the same dataset."""

    def stats(name, boxes):
        split = {"images": 100, "boxes": boxes, "boxes_per_image": boxes / 100, "per_class": {}, "per_scale": {"small": 1}}
        return json.dumps({"dataset": name, "classes": ["car"], "splits": {"test": split}})

    for ds, name, boxes in (("uadetrac", "UA-DETRAC", 1111), ("visdrone", "VisDrone", 2222)):
        d = tmp_path / "results" / ds
        d.mkdir(parents=True)
        (d / "dataset_stats.json").write_text(stats(name, boxes))
    local = tmp_path / "data" / "visdrone"
    local.mkdir(parents=True)
    (local / "stats.json").write_text(stats("VisDrone", 3333))
    generate(tmp_path / "results", tmp_path / "data", tmp_path / "report")
    table = (tmp_path / "report" / "tables" / "datasets.tex").read_text()
    assert r"1\,111" in table and r"3\,333" in table and r"2\,222" not in table


def test_counting_table_gives_the_error_over_all_sequences_and_per_weather(tmp_path):
    d = tmp_path / "results" / "uadetrac_counting"
    d.mkdir(parents=True)
    cols = ["sequence", "weather", "frames", "true_in", "true_out", "counted_in", "counted_out", "ms_per_frame"]
    rows = [["A", "sunny", 10, 20, 0, 18, 0, 90.0], ["B", "rainy", 10, 10, 10, 10, 14, 90.0]]
    pd.DataFrame(rows, columns=cols).to_csv(d / "yolov8n.csv", index=False)
    files = generate(tmp_path / "results", tmp_path / "data", tmp_path / "report")
    assert "tables/counting_uadetrac.tex" in files and "tables/main_uadetrac_counting.tex" not in files
    table = (tmp_path / "report" / "tables" / "counting_uadetrac.tex").read_text()
    body = [line for line in table.splitlines() if line.startswith("yolov8n")]
    assert body == [
        r"yolov8n & all & 2 & 40 & 42 & 15.0 \\",  # (2 + 0 + 0 + 4) / 40
        r"yolov8n & rainy & 1 & 20 & 24 & 20.0 \\",
        r"yolov8n & sunny & 1 & 20 & 18 & 10.0 \\",
    ]
