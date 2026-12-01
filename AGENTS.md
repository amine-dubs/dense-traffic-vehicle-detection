# AGENTS.md — context for any AI coding agent (Claude Code, Antigravity/Gemini, opencode, ...)

Read this file and `PLAN.md` before doing anything. Pick up the **first unchecked task in PLAN.md**
unless the human gives you a specific task.

## Project
Final-year (PFE) startup project: *Advanced Deep Learning Models for Real-Time Vehicle Detection in Dense
Urban Traffic*. Python package `dtvd` (in `src/dtvd`): hybrid YOLO detectors with linear-cost global context
(`SS2D` selective state space model, `LinearAttention2D`, `GCBlock`, ECA/SE/CBAM), PEFT (LoRA), INT8
quantization, COCO/efficiency/robustness evaluation on VisDrone, UA-DETRAC, BDD100K and AI City.
No local GPU. Development happens on CPU, training on Kaggle/Colab (`notebooks/`), and a dedicated GPU may come later.

## Setup and checks
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # CPU machines only
pip install -e ".[deploy,dev]"
pytest -q                          # must pass before every commit (≈5 s)
bash scripts/smoke_test.sh         # full pipeline on CPU (≈15 min); run after changes to train/eval/export
ruff check src tests --select E,F,W,B --ignore E501,B905,B008,E731
black -l 120 src tests
```

## Map
| Path | What |
|---|---|
| `src/dtvd/models/modules/` | plug-in modules; every module maps (B,C,H,W)->(B,C,H,W), first arg = channels |
| `src/dtvd/models/builder.py` | attaches modules to YOLO layers by forward hook, zero-init residual gate |
| `src/dtvd/models/peft.py` | LoRA (`ConvLoRA`), freezing rules, `merge_lora` |
| `src/dtvd/train.py` | `HybridTrainer` (Ultralytics subclass) + CLI |
| `src/dtvd/data/` | download, converters, `subset`, `visualize` |
| `src/dtvd/eval/` | `coco` (accuracy), `profile` (efficiency), `corruptions` + `robustness` |
| `src/dtvd/export.py`, `report.py` | ONNX/INT8, comparison tables |
| `src/dtvd/app/` | traffic prototype (tracking, counting, density, flow) |
| `src/dtvd/thesis.py`, `report/` | generated LaTeX tables/figures + thesis skeleton (`report/README.md` rules) |
| `configs/models/*.yaml` | model specs (base + inserts + peft) |
| `configs/experiments/*.yaml` | hyper-parameters per compute tier |

## Rules
1. **Small steps.** One task = one focused change + its test + one commit. Do not refactor unrelated code.
2. **Every task has an acceptance check** (a test or a command whose output proves it works). Run it.
   Paste the real output in your summary. Never claim something works without running it.
3. **New module** → add it to `MODULES`, add it to the parametrized tests in `tests/test_modules.py`
   (shape, backward), and confirm identity-at-init through `tests/test_builder.py`.
4. **New dataset converter** → add a synthetic-fixture test in `tests/test_data.py`. Then run
   `python -m dtvd.data.visualize` on the real output and look at the images.
5. **Never write or edit experimental numbers by hand** (README, report, tables). Numbers come only from
   `results/**` produced by scripts. Tables come from `python -m dtvd.report`.
6. **Never commit** `data/`, `weights/`, `runs/`, secrets or tokens. Final result tables may be added with `git add -f`.
7. Before a long training run: overfit test (`dtvd.data.subset --overfit` + `configs/experiments/overfit50.yaml`).
8. Keep the CLI style: every tool is `python -m dtvd.<module> --help` with a usage docstring.
9. Do not add a model ID or AI attribution in code or comments.

## Known pitfalls (learned the hard way, do not reintroduce)
- Ultralytics' `_setup_train` re-enables `requires_grad` on every non-`freeze` layer. PEFT freezing is
  re-applied in the `on_pretrain_routine_end` callback in `train.py`. Don't "simplify" this away.
- A relative `project=` path gets nested under `runs/detect/`. `train()` makes it absolute.
- When pretrained weights load, Ultralytics widens the Detect class branch to the source head width. For
  architecture-level numbers, build specs **with** pretrained weights (as `eval/profile.py` does).
- `DetectionModel` in train mode returns a dict. Call `.eval()` before using outputs in tests.
- `LayerNorm2d` removes a constant shift across channels. Tests that perturb one pixel must use a random vector.
- SSM / attention math runs in FP32 inside `no_autocast` (exp/cumsum/division). Keep it that way.
- LoRA lives after BN, before the activation (`ConvLoRA`). This is what makes `merge_lora` exact after BN fusion.
- Latency on shared/cloud CPUs drifts ±10-20 % between runs. Compare variants with `dtvd.eval.overhead`
  (paired) or `dtvd.eval.profile --repeats 3`, never with two separate single runs.
- Inserted blocks expose `delta(x)` (residual blocks) or `gate(x)` (channel gates) so `InsertedBlock` avoids
  extra full-resolution passes. New modules should provide one of them (a test checks equivalence).
- SS2D defaults (`head_dim=64`, `chunk=32`) and `downsample: 2` on P3 were chosen by CPU benchmarks.
- Ultralytics is AGPL-3.0. A commercial product needs an Enterprise licence or an AGPL release.

## Handing a task to another agent
Use this template (in PLAN.md or the prompt):
```
Task: <one sentence>
Files: <files allowed to change>
Acceptance: <exact command(s) + expected result>
Out of scope: <what not to touch>
```
