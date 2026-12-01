"""Paired latency overhead of model variants against a baseline (robust on noisy / shared machines).

In ONE process, every iteration runs the baseline then the variant back to back, and the per-iteration
difference is recorded. Machine drift (other processes, CPU boost/throttling) hits both runs of a pair
almost equally and cancels, so the median difference is far more stable than comparing two
separately measured latencies.

    python -m dtvd.eval.overhead configs/models/yolov8n.yaml configs/models/yolov8n-ssm.yaml \
        configs/models/yolov8n-hybrid.yaml --threads 4 --out results/overhead_cpu4.csv
"""

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

import torch

from .profile import load_torch_model


def _prepare(model: str, nc: int, device: torch.device) -> torch.nn.Module:
    from ..models.peft import merge_lora

    m = load_torch_model(model, nc)
    merge_lora(m)
    return m.fuse().to(device)


def paired_overhead(base: str, variants: list[str], imgsz=640, iters=60, warmup=5, threads=None, nc=7, device="cpu"):
    if threads:
        torch.set_num_threads(int(threads))
    dev = torch.device(device)
    sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)
    mb = _prepare(base, nc, dev)
    mv = {v: _prepare(v, nc, dev) for v in variants}
    x = torch.rand(1, 3, imgsz, imgsz, device=dev)

    def timed(m):
        sync()
        t = time.perf_counter()
        m(x)
        sync()
        return (time.perf_counter() - t) * 1000

    rows, base_t, diffs = [], [], {v: [] for v in variants}
    with torch.inference_mode():
        for m in [mb, *mv.values()]:
            for _ in range(warmup):
                m(x)
        for _ in range(iters):
            for v, m in mv.items():
                t0 = timed(mb)
                diffs[v].append(timed(m) - t0)
                base_t.append(t0)
    tb = statistics.median(base_t)
    for v, d in diffs.items():
        q1, _, q3 = statistics.quantiles(d, n=4)
        med = statistics.median(d)
        rows.append(
            {
                "baseline": base,
                "variant": v,
                "baseline_ms": round(tb, 2),
                "overhead_ms": round(med, 2),
                "overhead_pct": round(100 * med / tb, 1),
                "iqr_low_ms": round(q1, 2),
                "iqr_high_ms": round(q3, 2),
                "imgsz": imgsz,
                "threads": torch.get_num_threads() if dev.type == "cpu" else None,
                "device": str(dev),
            }
        )
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("baseline")
    ap.add_argument("variants", nargs="+")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--threads", type=int)
    ap.add_argument("--nc", type=int, default=7)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out")
    a = ap.parse_args()
    rows = paired_overhead(a.baseline, a.variants, a.imgsz, a.iters, threads=a.threads, nc=a.nc, device=a.device)
    print(f"baseline {a.baseline}: {rows[0]['baseline_ms']} ms")
    for r in rows:
        print(
            f"  {Path(r['variant']).stem:28s} {r['overhead_ms']:+7.2f} ms ({r['overhead_pct']:+.1f} %)"
            f"  IQR [{r['iqr_low_ms']:+.1f}, {r['iqr_high_ms']:+.1f}]"
        )
    if a.out:
        import pandas as pd

        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(a.out, index=False)
        print(f"saved {a.out}")


if __name__ == "__main__":
    main()
