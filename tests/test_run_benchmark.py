"""A benchmark list that was cut (session limit, lost kernel) must be resumed, not treated as trained."""

import os
import shutil
import subprocess
import sys

import pytest
import torch

from dtvd.models.builder import REPO_ROOT

BASH = shutil.which("bash")


def _train_calls(tmp_path, epoch):
    """Run run_benchmark.sh on a run folder whose checkpoints stop at `epoch`; return the training commands."""
    (tmp_path / "scripts").mkdir()
    shutil.copy(REPO_ROOT / "scripts" / "run_benchmark.sh", tmp_path / "scripts")
    weights = tmp_path / "runs" / "tiny" / "m" / "weights"
    weights.mkdir(parents=True)
    for name in ("best.pt", "last.pt"):  # Ultralytics writes both from the first epoch on
        torch.save({"epoch": epoch, "train_args": {"epochs": 100}}, weights / name)
    # stand-in for python: real for `-c` snippets, only records the `-m` pipeline steps
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stub = bin_dir / "python"
    stub.write_text(
        '#!/usr/bin/env bash\nif [ "$1" = "-c" ]; then exec "$REAL_PYTHON" "$@"; fi\necho "$@" >> "$CALLS"\n',
        encoding="utf-8",
        newline="\n",
    )
    stub.chmod(0o755)
    calls = tmp_path / "calls.txt"
    env = dict(os.environ, CALLS=calls.as_posix(), REAL_PYTHON=sys.executable.replace("\\", "/"))
    env["PATH"] = str(bin_dir) + os.pathsep + env["PATH"]
    subprocess.run(
        [BASH, "scripts/run_benchmark.sh", "data/tiny/data.yaml", "exp.yaml", "m"], cwd=tmp_path, env=env, check=True
    )
    return [line for line in calls.read_text().splitlines() if line.startswith("-m dtvd.train")]


pytestmark = pytest.mark.skipif(BASH is None or "system32" in BASH.lower(), reason="needs a POSIX bash")


def test_cut_run_is_resumed(tmp_path):
    assert _train_calls(tmp_path, epoch=49) == ["-m dtvd.train --resume runs/tiny/m/weights/last.pt"]


@pytest.mark.parametrize("epoch", [-1, 99])  # -1: Ultralytics finished the run; 99: cut after the last epoch
def test_finished_run_is_not_trained_again(tmp_path, epoch):
    assert _train_calls(tmp_path, epoch=epoch) == []
