import json
import subprocess
import sys

import psutil

from dtvd.eval import profile
from dtvd.eval.profile import _peak_rss_mb


def test_peak_memory_is_read_on_every_system():
    """Linux, macOS and Windows report the peak in different units and places; the peak is never below the present use."""
    now = psutil.Process().memory_info().rss / 2**20
    assert 0.95 * now <= _peak_rss_mb() < 50 * now


def test_a_model_is_timed_even_when_the_child_prints_symbols(monkeypatch):
    """Ultralytics prints UTF-8 symbols (rocket, ticks) in the child process, which the Windows code page cannot read."""
    row = {"model": "m", "backend": "b", "latency_ms": 10.0, "latency_p50_ms": 10.0, "latency_p90_ms": 11.0}
    row.update(peak_mem_MB=1.0, weights_MB=1.0)
    child = f"import sys; sys.stdout.buffer.write({('🚀 ✅ ”' + chr(10) + '@@' + json.dumps(row)).encode()!r})"
    real_run = subprocess.run
    monkeypatch.setattr(profile.subprocess, "run", lambda cmd, **kw: real_run([sys.executable, "-c", child], **kw))
    (r,) = profile.profile_many(["m"], repeats=2)
    assert (r["latency_ms"], r["FPS"], r["repeats"]) == (10.0, 100.0, 2)
