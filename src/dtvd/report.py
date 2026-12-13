"""Merge accuracy / efficiency / robustness results into one comparison table (Markdown + CSV).

Reads from a results folder written by ``scripts/run_benchmark.sh``::

    results/<dataset>/<model>_coco.json      (python -m dtvd.eval.coco --out ...)
    results/<dataset>/profile*.csv           (python -m dtvd.eval.profile --out ...)
    results/<dataset>/robustness_summary.csv (python -m dtvd.eval.robustness --out .../robustness.csv)
    runs/<dataset>/<model>/dtvd_spec.json    (trainable-parameter counts, written during training)

    python -m dtvd.report --results results/visdrone --runs runs/visdrone
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def _model_key(s: str) -> str:
    p = Path(str(s))
    if p.name == "last.pt":  # final checkpoint, kept apart from best.pt of the same run
        return f"{p.parent.parent.name} (last)"
    if p.name in {"best.pt", "last.pt", "best.onnx"} or p.suffix in {".pt", ".onnx"} and p.parent.name == "weights":
        return p.parent.parent.name
    return p.stem


def build_table(results: Path, runs: Path | None = None) -> pd.DataFrame:
    rows = {}
    for f in sorted(results.glob("*_coco.json")):
        r = json.loads(f.read_text())
        k = _model_key(r["model"])
        row = rows.setdefault(k, {"model": k})
        row.update({m: r.get(m) for m in ("AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large")})
        for lvl, v in (r.get("occlusion") or {}).items():
            row[f"AP_occ_{lvl}"] = v["AP"]
    for f in sorted(results.glob("profile*.csv")):
        for _, p in pd.read_csv(f).iterrows():
            k = _model_key(p["model"])
            row = rows.setdefault(k, {"model": k})
            tag = f.stem.replace("profile", "").strip("_") or "default"
            row.update({"params_M": p.get("params_M"), "GFLOPs": p.get("GFLOPs")})
            row[f"FPS_{tag}"] = p.get("FPS")
            row[f"latency_ms_{tag}"] = p.get("latency_ms")
            row[f"mem_MB_{tag}"] = p.get("peak_mem_MB")
    rob = results / "robustness_summary.csv"
    if rob.exists():
        for _, p in pd.read_csv(rob).iterrows():
            row = rows.setdefault(_model_key(p["model"]), {"model": _model_key(p["model"])})
            row.update({c: p[c] for c in p.index if c not in ("model", "clean_AP")})
    if runs and runs.exists():
        for spec in runs.glob("*/dtvd_spec.json"):
            k = spec.parent.name
            if k in rows:
                d = json.loads(spec.read_text())
                rows[k]["trainable_%"] = round(100 * d["trainable_params"] / max(d["total_params"], 1), 2)
    return pd.DataFrame(list(rows.values()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--runs")
    ap.add_argument("--out", help="output prefix (default: <results>/comparison)")
    a = ap.parse_args()
    df = build_table(Path(a.results), Path(a.runs) if a.runs else None)
    if df.empty:
        print("no results found")
        return
    out = Path(a.out) if a.out else Path(a.results) / "comparison"
    df.to_csv(out.with_suffix(".csv"), index=False)
    md = df.to_markdown(index=False, floatfmt=".4g") if hasattr(df, "to_markdown") else df.to_string(index=False)
    out.with_suffix(".md").write_text(md + "\n")
    print(md)
    print(f"\nsaved {out.with_suffix('.csv')} and {out.with_suffix('.md')}")


if __name__ == "__main__":
    main()
