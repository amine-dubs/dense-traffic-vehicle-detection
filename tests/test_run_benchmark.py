"""A benchmark list that was cut (session limit, lost kernel) must be resumed, not treated as trained."""

import os
import shutil
import subprocess
import sys

import pytest
import torch

from dtvd.models.builder import REPO_ROOT

BASH = shutil.which("bash")


def _stub_env(tmp_path, gpus=0, **extra_env):
    """Copy the scripts and put a stand-in `python` first on PATH: real for `-c`, only records `-m` pipeline steps.

    Every recorded line starts with the GPU the step was given ($CUDA_VISIBLE_DEVICES, "-" if unset). With `gpus`,
    a stand-in `nvidia-smi` lists that many.
    """
    shutil.copytree(REPO_ROOT / "scripts", tmp_path / "scripts")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stubs = {
        "python": 'if [ "$1" = "-c" ]; then exec "$REAL_PYTHON" "$@"; fi\n'
        'echo "${CUDA_VISIBLE_DEVICES:--} $@" >> "$CALLS"\n',
        "nvidia-smi": "".join(f"echo GPU {i}\n" for i in range(gpus)),
    }
    for name, body in stubs.items():
        (bin_dir / name).write_text("#!/usr/bin/env bash\n" + body, encoding="utf-8", newline="\n")
        (bin_dir / name).chmod(0o755)
    env = dict(os.environ, CALLS=(tmp_path / "calls.txt").as_posix(), REAL_PYTHON=sys.executable.replace("\\", "/"))
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env["PATH"] = str(bin_dir) + os.pathsep + env["PATH"]
    return env | extra_env


def _recorded(tmp_path):
    """[(gpu, command)] in the order the steps ran."""
    return [tuple(line.split(" ", 1)) for line in (tmp_path / "calls.txt").read_text().splitlines()]


def _calls(tmp_path, epoch, run_dir="tiny", **extra_env):
    """Run run_benchmark.sh on one model and return the `-m` pipeline commands.

    `epoch`: the epoch stored in the run's checkpoints; None for a model that was never trained.
    """
    env = _stub_env(tmp_path, **extra_env)
    if epoch is not None:
        weights = tmp_path / "runs" / run_dir / "m" / "weights"
        weights.mkdir(parents=True)
        for name in ("best.pt", "last.pt"):  # Ultralytics writes both from the first epoch on
            torch.save({"epoch": epoch, "train_args": {"epochs": 100}}, weights / name)
    subprocess.run(
        [BASH, "scripts/run_benchmark.sh", "data/tiny/data.yaml", "exp.yaml", "m"], cwd=tmp_path, env=env, check=True
    )
    return [cmd for _, cmd in _recorded(tmp_path)]


def _train_calls(tmp_path, epoch):
    return [line for line in _calls(tmp_path, epoch) if line.startswith("-m dtvd.train")]


pytestmark = pytest.mark.skipif(BASH is None or "system32" in BASH.lower(), reason="needs a POSIX bash")


def test_cut_run_is_resumed(tmp_path):
    assert _train_calls(tmp_path, epoch=49) == ["-m dtvd.train --resume runs/tiny/m/weights/last.pt"]


@pytest.mark.parametrize("epoch", [-1, 99])  # -1: Ultralytics finished the run; 99: cut after the last epoch
def test_finished_run_is_not_trained_again(tmp_path, epoch):
    assert _train_calls(tmp_path, epoch=epoch) == []


def test_tag_and_accuracy_only(tmp_path):
    """TAG keeps runs at another input size apart; ACCURACY_ONLY skips the speed and weather steps."""
    calls = _calls(tmp_path, epoch=-1, run_dir="tiny_1024", TAG="_1024", IMGSZ="1024", ACCURACY_ONLY="1")
    assert not any(c.startswith("-m dtvd.train") for c in calls)  # finished run found in runs/tiny_1024
    coco = [c for c in calls if c.startswith("-m dtvd.eval.coco")]
    assert coco == [
        "-m dtvd.eval.coco --model runs/tiny_1024/m/weights/best.pt --data data/tiny/data.yaml --imgsz 1024 "
        "--out results/tiny_1024/m_coco.json"
    ]
    assert not any("eval.profile" in c or "eval.robustness" in c for c in calls)
    assert any(c.startswith("-m dtvd.report --results results/tiny_1024") for c in calls)


TRAIN_M = "-m dtvd.train --model configs/models/m.yaml --data data/tiny/data.yaml --exp exp.yaml --set name=m "


def test_seed_run_trains_with_that_seed_in_its_own_folders(tmp_path):
    calls = _calls(tmp_path, epoch=None, SEED="1", ACCURACY_ONLY="1")
    assert calls == [
        TRAIN_M + "project=runs/tiny_seed1 exist_ok=True seed=1",
        "-m dtvd.eval.coco --model runs/tiny_seed1/m/weights/best.pt --data data/tiny/data.yaml --imgsz 640 "
        "--out results/tiny_seed1/m_coco.json",
        "-m dtvd.report --results results/tiny_seed1 --runs runs/tiny_seed1",
    ]


def test_without_seed_the_config_seed_and_plain_folders_are_used(tmp_path):
    assert _train_calls(tmp_path, epoch=None) == [TRAIN_M + "project=runs/tiny exist_ok=True"]


SIZES = "--data data/processed/visdrone/data.yaml --split test --sizes"
CORE_OFF = "--off L18.GCBlock#0 L21.GCBlock#0"


def _seed_lane(model, gpu, seeds=(1, 2)):
    """The steps one model goes through in `run_phase3b.sh seeds`."""
    steps = []
    for k in seeds:
        run, res, dev = f"runs/visdrone_seed{k}", f"results/visdrone_seed{k}", f"results/visdrone_testdev_seed{k}/sizes"
        best = f"{run}/{model}/weights/best.pt"
        steps += [
            f"-m dtvd.train --model configs/models/{model}.yaml --data data/processed/visdrone/data.yaml "
            f"--exp configs/experiments/gpu_t4.yaml --set name={model} project={run} exist_ok=True seed={k}",
            f"-m dtvd.eval.coco --model {best} --data data/processed/visdrone/data.yaml --imgsz 640 "
            f"--out {res}/{model}_coco.json",
            f"-m dtvd.report --results {res} --runs {run}",
        ]
        if model == "yolov8n":
            steps += [
                f"-m dtvd.eval.sizes --model {best} --name yolov8n {SIZES} 640 1024 1152 1280 --out {dev}/yolov8n.csv"
            ]
        else:
            steps += [
                f"-m dtvd.eval.sizes --model {best} --name yolov8n-hybrid-core {SIZES} 640 1024 1152 1280 {CORE_OFF} "
                f"--out {dev}/yolov8n-hybrid-core.csv",
                f"-m dtvd.eval.sizes --model {best} --name yolov8n-hybrid {SIZES} 640 --out {dev}/yolov8n-hybrid.csv",
            ]
    return [(gpu, c) for c in steps]


def test_phase3b_seeds_trains_one_model_per_gpu(tmp_path):
    env = _stub_env(tmp_path, gpus=2)
    subprocess.run([BASH, "scripts/run_phase3b.sh", "seeds"], cwd=tmp_path, env=env, check=True)
    calls = _recorded(tmp_path)
    assert [c for c in calls if c[0] == "0"] == _seed_lane("yolov8n", "0")
    assert [c for c in calls if c[0] == "1"] == _seed_lane("yolov8n-hybrid", "1")
    assert len(calls) == len(_seed_lane("yolov8n", "0")) + len(_seed_lane("yolov8n-hybrid", "1"))


def test_phase3b_trains_only_the_seeds_asked_for(tmp_path):
    env = _stub_env(tmp_path, SEEDS="2")
    subprocess.run([BASH, "scripts/run_phase3b.sh", "seeds"], cwd=tmp_path, env=env, check=True)
    assert _recorded(tmp_path) == _seed_lane("yolov8n", "-", (2,)) + _seed_lane("yolov8n-hybrid", "-", (2,))


def _model_lane(models, gpu, sizes):
    """Seed-0 training, val score, test-dev score at 640 px and at every size, for each model of one GPU."""
    steps, data = [], "--data data/processed/visdrone/data.yaml"
    for m in models:
        best = f"runs/visdrone/{m}/weights/best.pt"
        steps += [
            f"-m dtvd.train --model configs/models/{m}.yaml {data} --exp configs/experiments/gpu_t4.yaml "
            f"--set name={m} project=runs/visdrone exist_ok=True",
            f"-m dtvd.eval.coco --model {best} {data} --imgsz 640 --out results/visdrone/{m}_coco.json",
            "-m dtvd.report --results results/visdrone --runs runs/visdrone",
            f"-m dtvd.eval.coco --model {best} {data} --split test --out results/visdrone_testdev/{m}_coco.json",
            f"-m dtvd.eval.sizes --model {best} --name {m} {data} --split test --sizes {sizes} "
            f"--out results/visdrone_testdev/sizes/{m}.csv",
        ]
    return [(gpu, c) for c in steps]


@pytest.mark.parametrize(
    ("step", "lanes"),
    [
        ("ablations", (["yolov8n-eca", "yolov8n-gc"], ["yolov8n-linattn", "yolov8n-ssm"])),
        ("peft", (["yolov8n-hybrid-lora"], ["yolov8n-hybrid-freeze"])),
        ("yolov8s", (["yolov8s"], ["yolov8s-hybrid-core"])),
    ],
)
def test_phase3b_trains_and_scores_the_models_of_a_step(tmp_path, step, lanes):
    env = _stub_env(tmp_path, gpus=2)
    subprocess.run([BASH, "scripts/run_phase3b.sh", step], cwd=tmp_path, env=env, check=True)
    calls = _recorded(tmp_path)
    for gpu, models in enumerate(lanes):
        assert [c for c in calls if c[0] == str(gpu)] == _model_lane(models, str(gpu), "640 1024 1152 1280")
    assert calls[-1][0] == "-" and calls[-1][1].startswith("-m dtvd.report --results results/visdrone_testdev")


def test_phase3b_times_the_tier_models_in_one_session_after_the_yolov8s_runs(tmp_path):
    """Times of different sessions differ by 10 to 20 %, so all the models compared are timed again together."""
    env = _stub_env(tmp_path, gpus=2, SPEED_SIZES="640 1024")
    subprocess.run([BASH, "scripts/run_phase3b.sh", "yolov8s"], cwd=tmp_path, env=env, check=True)
    calls = _recorded(tmp_path)
    timed = [c for c in calls if "dtvd.eval.profile" in c[1]]
    names = ("yolov8n", "yolov8n-hybrid", "yolov8n-hybrid-core", "yolov8s", "yolov8s-hybrid-core")
    models, out = " ".join(f"configs/models/{n}.yaml" for n in names), "--out results/visdrone_testdev/speed"
    assert timed == [
        ("-", f"-m dtvd.eval.profile {models} --imgsz 640 {out}/t4fp32_640.csv"),
        ("-", f"-m dtvd.eval.profile {models} --imgsz 640 --half {out}/t4fp16_640.csv"),
        ("-", f"-m dtvd.eval.profile {models} --imgsz 640 --device cpu --threads 4 --runs 20 {out}/cpu4_640.csv"),
        ("-", f"-m dtvd.eval.profile {models} --imgsz 1024 --half {out}/t4fp16_1024.csv"),
        ("-", f"-m dtvd.eval.profile {models} --imgsz 1024 --device cpu --threads 4 --runs 20 {out}/cpu4_1024.csv"),
    ]
    assert calls.index(timed[0]) > max(i for i, c in enumerate(calls) if c[0] != "-")  # nothing else is running


def test_phase3b_uadetrac_scores_the_test_split_and_runs_in_turn_on_one_gpu(tmp_path):
    env = _stub_env(tmp_path, gpus=1)
    subprocess.run([BASH, "scripts/run_phase3b.sh", "uadetrac"], cwd=tmp_path, env=env, check=True)
    expected = []
    for m in ("yolov8n", "yolov8n-hybrid"):
        run, data = f"runs/uadetrac_val/{m}/weights", "--data data/processed/uadetrac_val/data.yaml"
        expected += [
            f"-m dtvd.train --model configs/models/{m}.yaml {data} --exp configs/experiments/gpu_t4.yaml "
            f"--set name={m} project=runs/uadetrac_val exist_ok=True",
            f"-m dtvd.eval.coco --model {run}/best.pt {data} --imgsz 640 --out results/uadetrac_val/{m}_coco.json",
            "-m dtvd.report --results results/uadetrac_val --runs runs/uadetrac_val",
            f"-m dtvd.eval.coco --model {run}/best.pt {data} --split test --out results/uadetrac/{m}_coco.json",
            f"-m dtvd.eval.coco --model {run}/last.pt {data} --split test --out results/uadetrac/{m}_last_coco.json",
            "-m dtvd.report --results results/uadetrac --runs runs/uadetrac_val",
        ]
    best = " ".join(f"runs/uadetrac_val/{m}/weights/best.pt" for m in ("yolov8n", "yolov8n-hybrid"))
    expected.append(  # real weather: the test images of each weather, no simulated ones
        f"-m dtvd.eval.robustness --models {best} --data data/processed/uadetrac_val/data.yaml --split test "
        "--corruptions --out results/uadetrac/robustness.csv"
    )
    assert [c for _, c in _recorded(tmp_path)] == expected


def test_phase3b_keeps_curves_and_gates_next_to_the_scores(tmp_path):
    env = _stub_env(tmp_path)
    run = tmp_path / "runs" / "visdrone_seed2" / "yolov8n-hybrid"
    run.mkdir(parents=True)
    (run / "results.csv").write_text("epoch\n1\n")
    (run / "gates.csv").write_text("epoch\n1\n")
    subprocess.run([BASH, "scripts/run_phase3b.sh", "seeds"], cwd=tmp_path, env=env, check=True)
    out = tmp_path / "results" / "visdrone_seed2"
    assert (out / "curves" / "yolov8n-hybrid.csv").exists() and (out / "gates" / "yolov8n-hybrid.csv").exists()
    assert not (out / "gates" / "yolov8n.csv").exists()  # nothing to copy for a run without gates


def test_phase3b_refuses_an_unknown_step(tmp_path):
    env = _stub_env(tmp_path)
    r = subprocess.run([BASH, "scripts/run_phase3b.sh", "sedes"], cwd=tmp_path, env=env, capture_output=True)
    assert r.returncode != 0 and b"uadetrac" in r.stdout + r.stderr  # shows the usage
    assert not (tmp_path / "calls.txt").exists()


def test_a_score_older_than_the_checkpoint_is_redone(tmp_path):
    """results/ is versioned, so a clone already holds scores of earlier runs: a new checkpoint must be scored again."""
    score = tmp_path / "results" / "tiny" / "m_coco.json"
    score.parent.mkdir(parents=True)
    score.write_text("{}")
    os.utime(score, (1, 1))
    assert any(c.startswith("-m dtvd.eval.coco") for c in _calls(tmp_path, epoch=-1))


def test_a_score_newer_than_the_checkpoint_is_kept(tmp_path):
    score = tmp_path / "results" / "tiny" / "m_coco.json"
    score.parent.mkdir(parents=True)
    score.write_text("{}")
    os.utime(score, (4e9, 4e9))
    assert not any(c.startswith("-m dtvd.eval.coco") for c in _calls(tmp_path, epoch=-1))


def test_phase3b_replaces_older_uadetrac_test_scores(tmp_path):
    env = _stub_env(tmp_path)
    old, weights = tmp_path / "results" / "uadetrac", tmp_path / "runs" / "uadetrac_val" / "yolov8n" / "weights"
    old.mkdir(parents=True)
    weights.mkdir(parents=True)
    for k, name in (("best", "yolov8n"), ("last", "yolov8n_last")):
        torch.save({"epoch": -1, "train_args": {"epochs": 100}}, weights / f"{k}.pt")
        (old / f"{name}_coco.json").write_text("{}")
        os.utime(old / f"{name}_coco.json", (1, 1))
    subprocess.run([BASH, "scripts/run_phase3b.sh", "uadetrac"], cwd=tmp_path, env=env, check=True)
    calls = [c for _, c in _recorded(tmp_path)]
    for name in ("yolov8n", "yolov8n_last"):
        assert any(c.endswith(f"--split test --out results/uadetrac/{name}_coco.json") for c in calls)
