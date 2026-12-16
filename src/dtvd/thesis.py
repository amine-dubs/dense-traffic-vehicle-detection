"""Generate the thesis tables (LaTeX) and figures (PDF) directly from ``results/`` and dataset stats.

Rule of the project: **no number in the report is typed by hand**. Chapters ``\\input`` the files written
here; re-run this command after every new experiment and recompile.

    python -m dtvd.thesis --results results --data data/processed --out report

Writes ``report/tables/*.tex`` and ``report/figures/*.pdf``. Missing results produce a visible
"pending" placeholder so the document always compiles.

Inputs (all produced by the pipeline):
    data/processed/<ds>/stats.json                 -> tables/datasets.tex
    results/<ds>/dataset_stats.json                -> the same, for datasets converted on another machine
    results/<ds>/comparison.csv   (dtvd.report)    -> tables/main_<ds>.tex, tables/occlusion_<ds>.tex,
                                                      figures/pareto_<ds>.pdf
    results/<ds>/robustness.csv / _summary.csv     -> tables/robustness_<ds>.tex, figures/robustness_<ds>.pdf
    results/<ds>_counting/<model>.csv (dtvd.app.count_eval) -> tables/counting_<ds>.tex
    results/<ds>/export_int8.json  (dtvd.export)   -> tables/quantization_<ds>.tex
    results/**/overhead*.csv       (dtvd.eval.overhead) -> tables/overhead.tex
    results/<ds>/curves/<model>.csv (a run's results.csv) -> tables/training_<ds>.tex
    results/<ds>/gates/<model>.csv  (a run's gates.csv)   -> tables/gates_<ds>.tex
    results/<ds>/gates_off/<model>.csv (dtvd.eval.gates_off) -> tables/gates_off_<ds>.tex
    results/<ds>/sizes/<model>.csv (dtvd.eval.sizes) + results/<ds>/speed/*.csv (dtvd.eval.profile)
                                                   -> tables/sizes_<ds>.tex, figures/sizes_<ds>.pdf
    results/<ds>/ (seed 0) + results/<ds>_seed<k>/ (seed k, scripts/run_phase3b.sh) -> tables/seeds_<ds>.tex
Folders named pilot* hold short pilot runs: they get no main table. Folders named *_seed<k> only feed the seeds table.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
from pathlib import Path

import pandas as pd

from .viz import SERIES, TEXT_2

PROPOSED_KEYS = ("hybrid",)  # model names containing these are "ours" in tables and figures
EXCLUDE = ("smoke", "tiny", "mini", "sanity", "overfit", "_seed")  # result folders without tables of their own
DATASETS = {  # result folder -> dataset and split, as written in the captions
    "visdrone": ("VisDrone", " val"),
    "visdrone_testdev": ("VisDrone", " test-dev"),
    "pilot_visdrone": ("VisDrone, 10-epoch pilot", ""),
    "uadetrac": ("UA-DETRAC", " test"),
}


# ----------------------------------------------------------------------------------------------------------------------
# LaTeX helpers
# ----------------------------------------------------------------------------------------------------------------------
def tex_escape(s) -> str:
    s = str(s)
    for a, b in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("%", r"\%"), ("&", r"\&"), ("#", r"\#"), ("$", r"\$")):
        s = s.replace(a, b)
    return s


def _ds_title(ds: str, split: bool = True) -> str:
    name, part = DATASETS.get(ds, (tex_escape(ds), ""))
    return name + (part if split else "")


def _is_ours(name: str) -> bool:
    return any(k in str(name) for k in PROPOSED_KEYS)


def _fmt(v, kind: str) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "--"
    if kind == "pct":  # AP stored as a fraction -> percent with one decimal
        return f"{100 * float(v):.1f}"
    if kind == "f1":
        return f"{float(v):.1f}"
    if kind == "f2":
        return f"{float(v):.2f}"
    if kind == "f3":
        return f"{float(v):.3f}"
    if kind == "points":  # difference of two fractions -> signed percentage points
        return f"{100 * float(v):+.1f}"
    if kind == "int":
        return f"{int(v):,}".replace(",", "\\,")
    return tex_escape(v)


def latex_table(df: pd.DataFrame, cols: list[tuple], caption: str, label: str, note: str = "") -> str:
    """cols: (column, header, kind, best) with best in {'max', 'min', None} -> bold best value per column.

    Columns without any value are left out. A table wider than the text is scaled down to its width.
    """
    cols = cols[:1] + [c for c in cols[1:] if c[0] in df and df[c[0]].notna().any()]
    best = {}  # compared on the displayed (rounded) values, so visible ties are all bold
    for col, _, kind, b in cols:
        if b and col in df and df[col].notna().any():
            shown = df[col].dropna().map(lambda v, k=kind: float(_fmt(v, k).replace("\\,", "")))
            best[col] = shown.max() if b == "max" else shown.min()
    lines = [
        r"\begin{table}[htbp]",
        r"\centering\small",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%",
        r"\begin{tabular}{l" + "r" * (len(cols) - 1) + "}",
        r"\toprule",
        " & ".join(h for _, h, _, _ in cols) + r" \\",
        r"\midrule",
    ]
    for _, row in df.iterrows():
        cells = []
        for col, _, kind, _ in cols:
            v = row.get(col)
            s = _fmt(v, kind)
            if col in best and s != "--" and float(s.replace("\\,", "")) == best[col]:
                s = rf"\textbf{{{s}}}"
            cells.append(s)
        if _is_ours(row.get(cols[0][0], "")):
            cells[0] = rf"{cells[0]} (ours)"
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}"]
    if note:
        lines.append(rf"\par\smallskip\footnotesize {note}")
    lines.append(r"\end{table}")
    return "\n".join(lines) + "\n"


def pending(caption: str, label: str, how: str) -> str:
    return (
        "\\begin{table}[htbp]\\centering\\small\n"
        f"\\caption{{{caption}}}\\label{{{label}}}\n"
        f"\\fbox{{\\parbox{{0.85\\linewidth}}{{\\centering\\textit{{Pending -- {tex_escape(how)}}}}}}}\n"
        "\\end{table}\n"
    )


def pending_figure(path: Path, caption: str, how: str) -> None:
    from .viz import setup

    plt = setup()
    fig, ax = plt.subplots(figsize=(6, 2.2))
    ax.axis("off")
    ax.text(0.5, 0.55, caption, ha="center", va="center", fontsize=11, fontweight="bold")
    ax.text(0.5, 0.3, f"pending - {how}", ha="center", va="center", color=TEXT_2)
    fig.savefig(path)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------------------------------
# tables
# ----------------------------------------------------------------------------------------------------------------------
def datasets_table(data_root: Path, results: Path) -> str:
    rows = []
    stats = [json.loads(f.read_text()) | {"folder": f.parent.name} for f in sorted(data_root.glob("*/stats.json"))]
    stats = [d for d in stats if not any(t in d["folder"] for t in ("tiny", "mini", "overfit"))]
    here = {d.get("dataset") for d in stats}
    committed = [json.loads(f.read_text()) for f in sorted(results.glob("*/dataset_stats.json"))]
    stats += [d for d in committed if d["dataset"] not in here]  # converted on another machine
    for d in stats:
        order = {"train": 0, "val": 1, "test": 2}
        for split, s in sorted(d["splits"].items(), key=lambda kv: order.get(kv[0], 9)):
            n = max(s["boxes"], 1)
            rows.append({"dataset": d.get("dataset") or d["folder"], "split": split, "images": s["images"],
                         "boxes": s["boxes"], "bpi": s["boxes_per_image"], "classes": len(d["classes"]),
                         "small": s["per_scale"].get("small", 0) / n})  # fmt: skip
    if not rows:
        return pending("Dataset statistics.", "tab:datasets", "run python -m dtvd.data.convert ...")
    df = pd.DataFrame(rows)
    cols = [("dataset", "Dataset", "str", None), ("split", "Split", "str", None), ("classes", "Classes", "int", None),
            ("images", "Images", "int", None), ("boxes", "Boxes", "int", None), ("bpi", "Boxes/img", "f1", None),
            ("small", r"Small (\%)", "pct", None)]  # fmt: skip
    return latex_table(df, cols, "Dataset statistics after conversion, vehicle classes only (small: box area $<32^2$ px).", "tab:datasets")  # fmt: skip


def main_table(df: pd.DataFrame, ds: str) -> str:
    lat = next((c for c in df.columns if c.startswith("latency_ms_cpu")), None)
    fps = next((c for c in df.columns if c.startswith("FPS_gpu")), None) or next(
        (c for c in df.columns if c.startswith("FPS_")), None
    )
    cols = [("model", "Model", "str", None), ("params_M", "Params (M)", "f2", "min"), ("GFLOPs", "GFLOPs", "f1", "min"),
            ("AP", "AP", "pct", "max"), ("AP50", "AP$_{50}$", "pct", "max"), ("AP_small", "AP$_S$", "pct", "max")]  # fmt: skip
    if lat:
        cols.append((lat, f"CPU-{lat.split('cpu')[-1]} (ms)", "f1", "min"))
    if fps:
        cols.append((fps, "FPS" + (" (GPU)" if "gpu" in fps else ""), "f1", "max"))
    return latex_table(
        df, cols, f"Accuracy and efficiency on {_ds_title(ds)} (COCO AP in \\%, 640$\\times$640, batch 1).",
        f"tab:main_{ds}", "AP: COCO AP@[.5:.95], up to 100 detections per image and class (500 for the other columns). Best value per column in bold.",
    )  # fmt: skip


def occlusion_table(df: pd.DataFrame, ds: str) -> str | None:
    occ = [c for c in ("AP_occ_none", "AP_occ_partial", "AP_occ_heavy", "AP_occ_occluded") if c in df.columns]
    if not occ:
        return None
    cols = [("model", "Model", "str", None)] + [(c, c.split("_")[-1].capitalize(), "pct", "max") for c in occ]
    cols += [
        ("AP_small", "AP$_S$", "pct", "max"),
        ("AP_medium", "AP$_M$", "pct", "max"),
        ("AP_large", "AP$_L$", "pct", "max"),
    ]
    return latex_table(df, cols, f"AP (\\%) by occlusion level and object scale on {_ds_title(ds)}.", f"tab:occ_{ds}")


def robustness_table(summary: pd.DataFrame, ds: str) -> str:
    summary = summary.copy()
    summary["model"] = summary["model"].map(_model_name)
    syn = [c for c in summary.columns if c.startswith("AP_")]
    real = [c for c in summary.columns if c.startswith("real:")]
    cols = [("model", "Model", "str", None), ("clean_AP", "Clean", "pct", "max"), ("mPC", "mPC", "pct", "max"),
            ("rPC", "rPC (\\%)", "pct", "max")]  # fmt: skip
    cols += [(c, tex_escape(c[3:].replace("_", " ")), "pct", "max") for c in syn]
    cols += [(c, tex_escape(c.split(":", 1)[1].split("_")[-1]) + "$^{r}$", "pct", "max") for c in real]
    if not syn:
        cols[1] = ("clean_AP", "All", "pct", "max")
        return latex_table(summary, cols, f"AP (\\%) on {_ds_title(ds)} for the test images of each weather.", f"tab:rob_{ds}")
    return latex_table(
        summary, cols, f"Robustness on {_ds_title(ds)}: AP (\\%) under synthetic corruptions (mean over severities) "
        "and on real adverse-condition subsets ($^{r}$).", f"tab:rob_{ds}",
        "mPC: mean AP over corruptions and severities; rPC = mPC / clean AP (Michaelis et al.).",
    )  # fmt: skip


def quant_table(rows: list[dict], ds: str) -> str:
    """Every model, format and input size of dtvd.export --eval."""
    df = pd.DataFrame(rows)
    df["name"] = df["model"].map(_model_name)
    cols = [("name", "Model", "str", None), ("format", "Format", "str", None), ("imgsz", "Input", "int", None),
            ("size_MB", "Size (MB)", "f1", "min"), ("AP", "AP", "pct", "max"), ("AP50", "AP$_{50}$", "pct", "max"),
            ("AP_small", "AP$_S$", "pct", "max"), ("latency_ms", "Latency (ms)", "f1", "min"),
            ("FPS", "FPS", "f1", "max")]  # fmt: skip
    return latex_table(df, cols, f"Post-training quantization on {_ds_title(ds)} (ONNX Runtime; latency at batch 1 on "
                       f"{int(df['threads'].iloc[0])} CPU threads).", f"tab:quant_{ds}")  # fmt: skip


def counting_table(runs: dict[str, pd.DataFrame], ds: str) -> str:
    """Line counts of the prototype against the true tracks (dtvd.app.count_eval), over all sequences and per weather."""
    from .app.count_eval import summary

    rows = []
    for model, df in runs.items():
        parts = [("all", df)] + list(df.groupby("weather"))
        for weather, part in parts:
            s = summary(part.to_dict("records"))
            rows.append({"model": model, "weather": weather} | {k: s[k] for k in ("sequences", "true", "counted", "error")})
    cols = [("model", "Model", "str", None), ("weather", "Weather", "str", None), ("sequences", "Sequences", "int", None),
            ("true", "True", "int", None), ("counted", "Counted", "int", None), ("error", "Error (\\%)", "pct", None)]  # fmt: skip
    return latex_table(pd.DataFrame(rows), cols, f"Vehicles crossing the line in the {ds} test sequences, and vehicles "
                       "counted by the prototype.", "tab:counting", "Error: sum over sequences and directions of the absolute "
                       "difference between the two counts, divided by the true count.")  # fmt: skip


def overhead_table(df: pd.DataFrame) -> str:
    df = df.copy()
    df["variant"] = df["variant"].map(_model_name)
    df["iqr"] = df.apply(lambda r: f"[{r.iqr_low_ms:+.1f}, {r.iqr_high_ms:+.1f}]", axis=1)
    base = _model_name(df["baseline"].iloc[0])
    cols = [("variant", "Variant", "str", None), ("overhead_ms", "Overhead (ms)", "f1", None),
            ("overhead_pct", "Overhead (\\%)", "f1", None), ("iqr", "IQR (ms)", "str", None)]  # fmt: skip
    return latex_table(df, cols, f"Paired CPU latency overhead of inserted modules relative to {tex_escape(base)} "
                       f"({df['baseline_ms'].iloc[0]:.1f} ms; {int(df['threads'].iloc[0] or 0)} threads, 640$\\times$640).",
                       "tab:overhead")  # fmt: skip


def training_table(curves: dict[str, pd.DataFrame], ds: str) -> str:
    """Validation mAP during training, from each run's Ultralytics results.csv: last epoch and best epoch."""
    rows = []
    for model, c in curves.items():
        c = c.rename(columns=lambda s: s.strip())
        best = c["metrics/mAP50-95(B)"].idxmax()
        rows.append({"model": model, "epochs": int(c["epoch"].iloc[-1]), "last": c["metrics/mAP50-95(B)"].iloc[-1],
                     "last50": c["metrics/mAP50(B)"].iloc[-1], "best": c["metrics/mAP50-95(B)"][best],
                     "best_epoch": int(c["epoch"][best])})  # fmt: skip
    cols = [("model", "Model", "str", None), ("epochs", "Epochs", "int", None),
            ("last", "mAP$_{50:95}$ last", "pct", "max"), ("last50", "mAP$_{50}$ last", "pct", None),
            ("best", "mAP$_{50:95}$ best", "pct", None), ("best_epoch", "Best epoch", "int", None)]  # fmt: skip
    return latex_table(
        pd.DataFrame(rows), cols, f"Validation mAP (\\%) during training on {_ds_title(ds, split=False)}.", f"tab:training_{ds}",
        "Ultralytics validation metrics on the validation split, as logged after each epoch (not the COCO evaluation).",
    )  # fmt: skip


def gates_table(gates: dict[str, pd.DataFrame], ds: str) -> str:
    """Mean |gamma| of every inserted block after the last epoch, from each run's gates.csv."""
    blocks = list(dict.fromkeys(c for g in gates.values() for c in g.columns if c != "epoch"))
    rows = [{"model": m, "epoch": int(g["epoch"].iloc[-1]), **g.iloc[-1][[c for c in blocks if c in g]].to_dict()}
            for m, g in gates.items()]  # fmt: skip
    cols = [("model", "Model", "str", None), ("epoch", "Epoch", "int", None)]
    cols += [(b, tex_escape(b.split("#")[0].replace(".", " ")), "f3", None) for b in blocks]
    return latex_table(
        pd.DataFrame(rows), cols, f"Mean $|\\gamma|$ of each inserted block after the last epoch on {_ds_title(ds, split=False)}.",
        f"tab:gates_{ds}", "L$k$: layer index the block is attached to (9: backbone end, 15/18/21: P3/P4/P5).",
    )  # fmt: skip


def gates_off_table(runs: dict[str, pd.DataFrame], ds: str) -> str:
    """AP of a trained hybrid with inserted blocks switched off (gamma = 0), from dtvd.eval.gates_off."""
    frames = []
    for model, g in runs.items():
        g = g.copy()
        ref = g.loc[g["off"] == "none", "AP"]
        g["delta"] = (100 * (g["AP"] - (ref.iloc[0] if len(ref) else float("nan")))).round(1) + 0.0  # no "-0.0"
        g["block"] = g["off"].map(lambda s: s.split("#")[0].replace(".", " "))
        g.insert(0, "model", model)
        frames.append(g)
    cols = [("model", "Model", "str", None), ("block", "Switched off", "str", None), ("AP", "AP", "pct", None),
            ("AP50", "AP$_{50}$", "pct", None), ("AP_small", "AP$_S$", "pct", None),
            ("delta", "$\\Delta$AP (points)", "f1", None)]  # fmt: skip
    return latex_table(
        pd.concat(frames, ignore_index=True), cols,
        f"Accuracy of the trained hybrid on {_ds_title(ds)} with inserted blocks switched off ($\\gamma = 0$).",
        f"tab:gates_off_{ds}", "none: all blocks on (the trained model); all: every block off. L$k$: layer index.",
    )  # fmt: skip


SIZE_LATENCY = (("t4_ms", "cuda", "T4 GPU, FP16"), ("cpu4_ms", "cpu/4thr", "4 CPU threads, FP32"))


def sizes_frame(acc: dict[str, pd.DataFrame], speed: pd.DataFrame | None) -> pd.DataFrame:
    """AP at several input sizes (dtvd.eval.sizes) joined with batch-1 latency (dtvd.eval.profile) on model and size."""
    df = pd.concat(acc.values(), ignore_index=True)
    for col, device, _ in SIZE_LATENCY:
        lat = {}
        if speed is not None and not speed.empty:
            s = speed[speed["device"].astype(str).str.startswith(device)]
            s = s.sort_values("backend", key=lambda b: b.ne("torch-fp16"), kind="stable")  # FP16 first on the GPU
            lat = s.drop_duplicates(["model", "imgsz"]).set_index(["model", "imgsz"])["latency_ms"].to_dict()
        df[col] = [lat.get((m, int(i)), float("nan")) for m, i in zip(df["model"], df["imgsz"])]
    return df.sort_values(["model", "imgsz"])


def sizes_table(df: pd.DataFrame, ds: str) -> str:
    cols = [("model", "Model", "str", None), ("imgsz", "Input (px)", "str", None), ("AP", "AP", "pct", None),
            ("AP_small", "AP$_S$", "pct", None), ("AR_small", "AR$_S$", "f3", None),
            ("t4_ms", "T4 (ms)", "f1", None), ("cpu4_ms", "CPU-4 (ms)", "f1", None)]  # fmt: skip
    return latex_table(
        df, cols, f"AP on {_ds_title(ds)} and latency at batch 1 for several input sizes.", f"tab:sizes_{ds}",
        "Models trained at 640 px. Latency: T4 GPU in FP16, 4 CPU threads in FP32. yolov8n-hybrid-core is the trained "
        "yolov8n-hybrid with its P4 and P5 GCBlocks switched off.",
    )  # fmt: skip


def seeds_frame(results: Path, ds: str) -> pd.DataFrame:
    """AP per model and input size (rows) and training seed (columns); only rows scored for at least two seeds.

    Seed 0 is results/<ds>, seed k is results/<ds>_seed<k>. Scores come from dtvd.eval.sizes (sizes/*.csv) and, for
    models scored only once, from dtvd.eval.coco (*_coco.json, without the last checkpoints).
    """
    found = ((re.fullmatch(re.escape(ds) + r"_seed(\d+)", d.name), d) for d in sorted(results.iterdir()) if d.is_dir())
    seeds = {int(m[1]): d for m, d in found if m}
    if not seeds:
        return pd.DataFrame()
    rows = []
    for seed, d in {0: results / ds, **seeds}.items():
        for f in sorted((d / "sizes").glob("*.csv")):
            rows += [(r.model, int(r.imgsz), seed, r.AP) for r in pd.read_csv(f).itertuples()]
        for f in sorted(d.glob("*_coco.json")):
            if not f.name.endswith("_last_coco.json"):
                r = json.loads(f.read_text())
                rows.append((_model_name(r["model"]), int(r.get("imgsz", 640)), seed, r["AP"]))
    df = pd.DataFrame(rows, columns=["model", "imgsz", "seed", "AP"]).drop_duplicates(["model", "imgsz", "seed"])
    piv = df.pivot(index=["model", "imgsz"], columns="seed", values="AP")
    return piv[piv.notna().sum(axis=1) >= 2]


def seeds_table(piv: pd.DataFrame, ds: str) -> str:
    """Mean and spread of AP over training seeds, and the gain of our models over the plain one with the same seed."""
    models = piv.index.get_level_values("model").unique()
    rows = []
    for (m, size), ap in piv.iterrows():
        plain = next((b for b in models if not _is_ours(b) and m.startswith(f"{b}-")), None)
        has_plain = _is_ours(m) and (plain, size) in piv.index
        gain = (ap - piv.loc[(plain, size)]).dropna() if has_plain else pd.Series(dtype=float)
        rows.append({"model": m, "imgsz": size, **{f"seed{k}": v for k, v in ap.items()}, "mean": ap.mean(),
                     "std": ap.std(), "gain": gain.mean(), "gain_std": gain.std()})  # fmt: skip
    cols = [("model", "Model", "str", None), ("imgsz", "Input (px)", "str", None)]
    cols += [(f"seed{k}", f"Seed {k}", "pct", None) for k in piv.columns]
    cols += [("mean", "Mean", "pct", None), ("std", "Std", "pct", None), ("gain", "Gain", "points", None),
             ("gain_std", "Gain std", "pct", None)]  # fmt: skip
    return latex_table(
        pd.DataFrame(rows), cols, f"AP (\\%) on {_ds_title(ds)} over training seeds.", f"tab:seeds_{ds}",
        "Std: sample standard deviation over the seeds. Gain: difference to the plain model trained with the same "
        "seed, in points (mean and standard deviation over the seeds).",
    )  # fmt: skip


def _model_name(s) -> str:
    p = Path(str(s))
    if p.suffix in {".pt", ".onnx"} and p.parent.name == "weights":
        return p.parent.parent.name
    return p.stem if p.suffix in {".yaml", ".pt", ".onnx"} else str(s)


# ----------------------------------------------------------------------------------------------------------------------
# figures
# ----------------------------------------------------------------------------------------------------------------------
def pareto_figure(df: pd.DataFrame, ds: str, path: Path) -> bool:
    lat = next((c for c in df.columns if c.startswith("latency_ms_cpu")), None)
    panels = [("GFLOPs", "GFLOPs (640$\\times$640)")] + (
        [(lat, f"CPU latency, {lat.split('cpu')[-1]} threads (ms)")] if lat else []
    )
    d = df.dropna(subset=["AP"])
    if d.empty or "GFLOPs" not in d:
        return False
    from .viz import setup

    plt = setup()
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.4), squeeze=False)
    for ax, (col, xlabel) in zip(axes[0], panels):
        for ours, color, label in ((False, SERIES[0], "baselines"), (True, SERIES[1], "proposed")):
            g = d[d["model"].map(_is_ours) == ours].dropna(subset=[col])
            if g.empty:
                continue
            ax.scatter(
                g[col], 100 * g["AP"], s=36, color=color, edgecolor="white", linewidth=1.5, zorder=3, label=label
            )
            for _, r in g.iterrows():
                ax.annotate(r["model"], (r[col], 100 * r["AP"]), xytext=(4, 4), textcoords="offset points",
                            fontsize=7, color=TEXT_2)  # fmt: skip
        ax.set_xlabel(xlabel)
        ax.set_ylabel("AP (%)")
        ax.margins(x=0.25, y=0.12)  # room for the direct labels
    axes[0][0].set_title(f"Accuracy vs cost - {_ds_title(ds)}")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.tight_layout()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    fig.savefig(path)
    plt.close(fig)
    return True


def sizes_figure(df: pd.DataFrame, path: Path, max_models: int = 3) -> list[str]:
    """AP against batch-1 latency, one line per model through its input sizes. Returns the models drawn.

    At most three models: with four, two of the series colours are too close when any two lines can cross. Models
    with the most timed sizes come first; the rest stay in the table.
    """
    panels = [(col, title) for col, _, title in SIZE_LATENCY if df[col].notna().any()]
    if not panels:
        return []
    timed = df[df[[c for c, _ in panels]].notna().any(axis=1)]
    n = timed.groupby("model")["imgsz"].nunique()
    models = sorted(sorted(n.index, key=lambda m: (-n[m], m))[:max_models])  # colour slot follows the name
    from .viz import setup

    plt = setup()
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.4), sharey=True, squeeze=False)
    handles = {}
    for ax, (col, title) in zip(axes[0], panels):
        for i, m in enumerate(models):
            g = df[(df["model"] == m) & df[col].notna()]
            if g.empty:
                continue
            (line,) = ax.plot(g[col], 100 * g["AP"], marker="o", color=SERIES[i], markeredgecolor="white",
                              markeredgewidth=1.5, label=m + (" (ours)" if _is_ours(m) else ""))  # fmt: skip
            handles.setdefault(line.get_label(), line)  # no size labels: they collide; the caption gives the order
        ax.set_title(title)
        ax.set_xlabel("latency at batch 1 (ms)")
        ax.margins(x=0.15, y=0.08)
        ax.set_xlim(left=0)  # from zero, so a flat GPU time looks flat and ratios read true
    axes[0][0].set_ylabel("AP (%)")
    fig.tight_layout()
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=len(handles), bbox_to_anchor=(0.5, 1.0))
    fig.savefig(path)
    plt.close(fig)
    return models


def robustness_figure(rob: pd.DataFrame, ds: str, path: Path) -> bool:
    syn = rob[~rob.condition.str.startswith("real:")]
    conds = [c for c in syn.condition.unique() if c != "clean"]
    if not conds:
        return False
    from .viz import setup

    plt = setup()
    models = list(dict.fromkeys(syn.model))[:4]  # colour follows the model, fixed order; cap at 4 series
    fig, axes = plt.subplots(1, len(conds), figsize=(2.6 * len(conds), 2.8), sharey=True, squeeze=False)
    for ax, cond in zip(axes[0], conds):
        for i, m in enumerate(models):
            g = syn[(syn.model == m) & (syn.condition.isin([cond, "clean"]))].sort_values("severity")
            ax.plot(g.severity, 100 * g.AP, marker="o", color=SERIES[i], label=_model_name(m))
        ax.set_title(cond.replace("_", " "))
        ax.set_xlabel("severity (0 = clean)")
        ax.set_xticks(sorted(syn.severity.unique()))
    axes[0][0].set_ylabel("AP (%)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.tight_layout()
    fig.legend(handles, labels, loc="lower center", ncol=len(models), bbox_to_anchor=(0.5, 1.0))
    fig.savefig(path)
    plt.close(fig)
    return True


# ----------------------------------------------------------------------------------------------------------------------
def generate(results: Path, data_root: Path, out: Path, datasets: list[str] | None = None) -> list[str]:
    tdir, fdir = out / "tables", out / "figures"
    tdir.mkdir(parents=True, exist_ok=True)
    fdir.mkdir(parents=True, exist_ok=True)
    written = []

    def w(name: str, text: str):
        if "Pending --" in text and (tdir / name).exists():
            return  # the source data is not on this machine: keep the table made earlier
        (tdir / name).write_text(text)
        written.append(f"tables/{name}")

    w("datasets.tex", datasets_table(data_root, results))
    ds_dirs = [d for d in sorted(results.iterdir()) if d.is_dir()] if results.exists() else []
    ds_dirs = [d for d in ds_dirs if not any(t in d.name for t in EXCLUDE)]  # never put smoke-test numbers in
    if datasets is not None:
        ds_dirs = [results / d for d in datasets if (results / d).exists()]
    for d in ds_dirs:
        ds = d.name
        if ds.endswith("_counting"):
            if runs := {p.stem: pd.read_csv(p) for p in sorted(d.glob("*.csv"))}:
                ds = ds.removesuffix("_counting")
                w(f"counting_{ds}.tex", counting_table(runs, _ds_title(ds, split=False)))
            continue
        comp = d / "comparison.csv"
        if comp.exists():
            df = pd.read_csv(comp)
            w(f"main_{ds}.tex", main_table(df, ds))
            if (t := occlusion_table(df, ds)) is not None:
                w(f"occlusion_{ds}.tex", t)
            if pareto_figure(df, ds, fdir / f"pareto_{ds}.pdf"):
                written.append(f"figures/pareto_{ds}.pdf")
        elif not ds.startswith("pilot"):  # pilots only have training curves
            w(f"main_{ds}.tex", pending(f"Accuracy and efficiency on {_ds_title(ds)}.", f"tab:main_{ds}",
                                        "run scripts/run_benchmark.sh then python -m dtvd.report"))  # fmt: skip
        for sub, name, table in (
            ("curves", "training", training_table),
            ("gates", "gates", gates_table),
            ("gates_off", "gates_off", gates_off_table),
        ):
            if runs := {p.stem: pd.read_csv(p) for p in sorted((d / sub).glob("*.csv"))}:
                w(f"{name}_{ds}.tex", table(runs, ds))
        if acc := {p.stem: pd.read_csv(p) for p in sorted((d / "sizes").glob("*.csv"))}:
            speed = [pd.read_csv(p) for p in sorted((d / "speed").glob("*.csv"))]
            sz = sizes_frame(acc, pd.concat(speed, ignore_index=True) if speed else None)
            w(f"sizes_{ds}.tex", sizes_table(sz, ds))
            if sizes_figure(sz, fdir / f"sizes_{ds}.pdf"):
                written.append(f"figures/sizes_{ds}.pdf")
        if not (piv := seeds_frame(results, ds)).empty:
            w(f"seeds_{ds}.tex", seeds_table(piv, ds))
        if (d / "robustness_summary.csv").exists():
            w(f"robustness_{ds}.tex", robustness_table(pd.read_csv(d / "robustness_summary.csv"), ds))
        if (d / "robustness.csv").exists() and robustness_figure(
            pd.read_csv(d / "robustness.csv"), ds, fdir / f"robustness_{ds}.pdf"
        ):
            written.append(f"figures/robustness_{ds}.pdf")
        if (d / "export_int8.json").exists():
            w(f"quantization_{ds}.tex", quant_table(json.loads((d / "export_int8.json").read_text()), ds))
        if (d / "corruptions.jpg").exists():
            shutil.copy(d / "corruptions.jpg", fdir / f"corruptions_{ds}.jpg")
            written.append(f"figures/corruptions_{ds}.jpg")
    ovh = [p for p in sorted(results.rglob("overhead*.csv")) if not any(t in str(p) for t in EXCLUDE)]
    if ovh:
        w("overhead.tex", overhead_table(pd.read_csv(ovh[-1])))
    else:
        w("overhead.tex", pending("Latency overhead of inserted modules.", "tab:overhead",
                                  "python -m dtvd.eval.overhead ... --out results/overhead_cpu4.csv"))  # fmt: skip
    return written


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", default="report")
    ap.add_argument("--datasets", nargs="*", help="result sub-folders to include (default: all)")
    a = ap.parse_args()
    files = generate(Path(a.results), Path(a.data), Path(a.out), a.datasets)
    print("\n".join(files))
    print(f"\n{len(files)} files written under {a.out}/")


if __name__ == "__main__":
    main()
