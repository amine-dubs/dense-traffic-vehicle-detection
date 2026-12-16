"""Efficiency profiling: parameters, GFLOPs, latency / FPS and memory footprint.

* **FLOPs** are counted with ``torch.utils.flop_counter.FlopCounterMode`` at the ATen-op level, so
  matmul/einsum inside SSM and linear-attention blocks are counted (``thop``-based counters miss them).
  Reported as GFLOPs = 2 x MACs, matching the convention used by Ultralytics / most YOLO papers.
  The share of FLOPs spent in inserted modules is reported separately (overhead analysis).
* **Latency** = model forward at batch 1 after warm-up (mean / p50 / p90 over ``--runs``), FPS = 1000 / mean.
  ``--threads N`` limits intra-op threads to emulate an N-core edge CPU (e.g. 4 for a Raspberry Pi 5 /
  Jetson CPU class device). ``--half`` profiles FP16 on GPU.
* **Memory**: weights size (MB) and peak memory during inference: ``torch.cuda.max_memory_allocated``
  on GPU; on CPU the peak resident set size of a *fresh subprocess* (so models do not pollute each other).
* ONNX files (FP32 or INT8) are profiled with ONNX Runtime (latency, file size, peak RSS).

    python -m dtvd.eval.profile configs/models/yolov8n.yaml configs/models/yolov8n-hybrid.yaml \
        --imgsz 640 --threads 4 --out results/profile_cpu4.csv
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import torch


def _peak_rss_mb() -> float:
    """Peak resident memory of this process."""
    if os.name == "nt":
        return psutil.Process().memory_info().peak_wset / 2**20
    import resource  # not available on Windows

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (2**20 if sys.platform == "darwin" else 1024)  # macOS counts bytes, Linux KB


def load_torch_model(model: str, nc: int | None = None):
    """Spec yaml (random/pretrained init - fine for speed) or trained .pt -> DetectionModel (eval, fused)."""
    from ..models.builder import build_hybrid

    if model.endswith(".pt"):
        from ultralytics.nn.tasks import load_checkpoint

        m, _ = load_checkpoint(model)
    else:
        # load pretrained weights when available: Ultralytics widens the class branch to the source head width
        # on load, so this matches the architecture that is actually trained
        try:
            m, _ = build_hybrid(model, nc=nc, load_pretrained=True, verbose=False)
        except Exception:
            m, _ = build_hybrid(model, nc=nc, load_pretrained=False, verbose=False)
    return m.float().eval()


def count_flops(model: torch.nn.Module, imgsz: int) -> tuple[float, float]:
    """Return (total GFLOPs, GFLOPs inside inserted dtvd modules)."""
    from torch.utils.flop_counter import FlopCounterMode

    p = next(model.parameters())
    x = torch.zeros(1, 3, imgsz, imgsz, device=p.device, dtype=p.dtype)
    fc = FlopCounterMode(display=False)
    with torch.no_grad(), fc:
        model(x)
    total = fc.get_total_flops()
    inserted = 0
    for name, counts in fc.get_flop_counts().items():
        # top-most module names that are inserted blocks, e.g. "DetectionModel.model.9.dtvd_post.0"
        if name.endswith(tuple(f"dtvd_post.{i}" for i in range(16))):
            inserted += sum(counts.values())
    return total / 1e9, inserted / 1e9


def profile_torch(model_path: str, imgsz=640, device="cpu", runs=50, warmup=10, half=False, threads=None, nc=None):
    if threads:
        torch.set_num_threads(int(threads))
    rss0 = _peak_rss_mb()
    model = load_torch_model(model_path, nc)
    from ..models.peft import merge_lora

    merge_lora(model)  # deployment form: LoRA folded into fused conv weights (no-op without LoRA)
    if hasattr(model, "fuse"):
        model = model.fuse(verbose=False) if "verbose" in model.fuse.__code__.co_varnames else model.fuse()
    n_params = sum(p.numel() for p in model.parameters())
    inserted_params = sum(p.numel() for n, p in model.named_parameters() if ".dtvd_post." in n)
    gflops, gflops_ins = count_flops(model, imgsz)
    dev = torch.device("cuda:0" if device not in ("cpu", "mps") and torch.cuda.is_available() else device)
    model = model.to(dev)
    if half and dev.type == "cuda":
        model = model.half()
    x = torch.rand(1, 3, imgsz, imgsz, device=dev, dtype=torch.half if (half and dev.type == "cuda") else torch.float)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    times = []
    with torch.inference_mode():
        for i in range(warmup + runs):
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t = time.perf_counter()
            model(x)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            if i >= warmup:
                times.append((time.perf_counter() - t) * 1000)
    mem = torch.cuda.max_memory_allocated() / 2**20 if dev.type == "cuda" else _peak_rss_mb() - rss0
    t = np.array(times)
    return {
        "model": Path(model_path).stem if not model_path.endswith(".pt") else model_path,
        "backend": f"torch-{'fp16' if half else 'fp32'}",
        "device": str(dev) + (f"/{torch.get_num_threads()}thr" if dev.type == "cpu" else ""),
        "imgsz": imgsz,
        "params_M": round(n_params / 1e6, 3),
        "inserted_params_M": round(inserted_params / 1e6, 3),
        "GFLOPs": round(gflops, 2),
        "inserted_GFLOPs": round(gflops_ins, 3),
        "weights_MB": round(n_params * (2 if half else 4) / 2**20, 2),
        "latency_ms": round(float(t.mean()), 2),
        "latency_p50_ms": round(float(np.percentile(t, 50)), 2),
        "latency_p90_ms": round(float(np.percentile(t, 90)), 2),
        "FPS": round(1000 / float(t.mean()), 1),
        "peak_mem_MB": round(mem, 1),
        "mem_kind": "cuda_max_allocated" if dev.type == "cuda" else "cpu_rss_increase",
    }


def profile_onnx(path: str, imgsz=640, runs=50, warmup=10, threads=None, device="cuda"):
    import onnxruntime as ort

    rss0 = _peak_rss_mb()
    so = ort.SessionOptions()
    if threads:
        so.intra_op_num_threads = int(threads)
    wanted = ("CPUExecutionProvider",) if device == "cpu" else ("CUDAExecutionProvider", "CPUExecutionProvider")
    providers = [p for p in wanted if p in ort.get_available_providers()]
    sess = ort.InferenceSession(path, so, providers=providers)
    inp = sess.get_inputs()[0]
    x = np.random.rand(1, 3, imgsz, imgsz).astype(np.float32)
    times = []
    for i in range(warmup + runs):
        t = time.perf_counter()
        sess.run(None, {inp.name: x})
        if i >= warmup:
            times.append((time.perf_counter() - t) * 1000)
    t = np.array(times)
    return {
        "model": path,
        "backend": "onnxruntime-" + ("int8" if "int8" in Path(path).stem else "fp32"),
        "device": providers[0].replace("ExecutionProvider", "") + (f"/{threads}thr" if threads else ""),
        "imgsz": imgsz,
        "weights_MB": round(os.path.getsize(path) / 2**20, 2),
        "latency_ms": round(float(t.mean()), 2),
        "latency_p50_ms": round(float(np.percentile(t, 50)), 2),
        "latency_p90_ms": round(float(np.percentile(t, 90)), 2),
        "FPS": round(1000 / float(t.mean()), 1),
        "peak_mem_MB": round(_peak_rss_mb() - rss0, 1),
        "mem_kind": "cpu_rss_increase",
    }


def profile_one(model: str, **kw) -> dict:
    if model.endswith(".onnx"):
        return profile_onnx(model, kw["imgsz"], kw["runs"], kw["warmup"], kw["threads"], kw["device"])
    return profile_torch(model, **kw)


def profile_many(
    models: list[str], imgsz=640, device="auto", runs=50, warmup=10, repeats=3, threads=None, half=False, nc=7
) -> list[dict]:
    """One row per model, each measured in a fresh process (clean memory measurement).

    The models are measured in turns and the median over ``repeats`` is reported, which cancels most of the drift and
    noise of shared or cloud machines.
    """
    results = {m: [] for m in models}
    for _ in range(repeats):
        for m in models:
            cmd = [sys.executable, "-m", "dtvd.eval.profile", m, "--_child", "--imgsz", str(imgsz)]
            cmd += ["--device", device, "--runs", str(runs), "--warmup", str(warmup), "--nc", str(nc)]
            cmd += (["--threads", str(threads)] if threads else []) + (["--half"] if half else [])
            out = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
            line = [x for x in out.stdout.splitlines() if x.startswith("@@")]
            if not line:
                print(f"[profile] {m} failed:\n{out.stderr[-2000:]}")
                continue
            results[m].append(json.loads(line[0][2:]))
    rows = []
    for rs in results.values():
        if not rs:
            continue
        r = dict(rs[0])
        for key in ("latency_ms", "latency_p50_ms", "latency_p90_ms", "peak_mem_MB"):
            r[key] = round(float(np.median([x[key] for x in rs])), 2)
        r["FPS"] = round(1000 / r["latency_ms"], 1)
        r["latency_spread_ms"] = round(float(np.ptp([x["latency_ms"] for x in rs])), 2)
        r["repeats"] = len(rs)
        rows.append(r)
        print(
            f"{r['model']:28s} {r['backend']:18s} params={r.get('params_M', '-')}M GFLOPs={r.get('GFLOPs', '-')} "
            f"(+{r.get('inserted_GFLOPs', '-')} inserted) {r['latency_ms']:.1f} ms (spread {r['latency_spread_ms']}) "
            f"{r['FPS']} FPS  mem={r['peak_mem_MB']} MB  size={r['weights_MB']} MB",
            flush=True,
        )
    return rows


def main():
    from ..utils import select_device

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+", help="spec yamls, trained .pt or .onnx files")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=3, help="round-robin repeats per model (median reported)")
    ap.add_argument("--threads", type=int, help="CPU threads (edge-device emulation)")
    ap.add_argument("--half", action="store_true", help="FP16 (GPU only)")
    ap.add_argument("--nc", type=int, default=7, help="classes for spec yamls (head size)")
    ap.add_argument("--out", help="csv/json output")
    ap.add_argument("--_child", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()

    if a._child:
        dev = select_device(a.device)
        dev = "cpu" if dev == "cpu" else ("mps" if dev == "mps" else "cuda")
        kw = dict(imgsz=a.imgsz, device=dev, runs=a.runs, warmup=a.warmup, half=a.half, threads=a.threads, nc=a.nc)
        print("@@" + json.dumps(profile_one(a.models[0], **kw)))
        return

    rows = profile_many(a.models, a.imgsz, a.device, a.runs, a.warmup, a.repeats, a.threads, a.half, a.nc)
    if a.out and rows:
        import pandas as pd

        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(rows)
        df.to_json(a.out, orient="records", indent=2) if a.out.endswith(".json") else df.to_csv(a.out, index=False)
        print(f"saved {a.out}")


if __name__ == "__main__":
    main()
