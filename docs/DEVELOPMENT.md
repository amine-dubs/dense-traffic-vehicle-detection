# Development notes

Current state and next steps: `docs/CONTINUE.md`. Task list: `PLAN.md`. Project brief and objectives: `docs/PROJECT.md`. Pick up the first unchecked task unless you are given a specific one.

## Project
Final-year (PFE) startup project: *Advanced Deep Learning Models for Real-Time Vehicle Detection in Dense
Urban Traffic*. Python package `dtvd` (in `src/dtvd`): hybrid YOLO detectors with low-cost global context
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
| `src/dtvd/train.py` | `HybridTrainer` (Ultralytics subclass), optimizer groups of the inserted blocks, CLI |
| `src/dtvd/data/` | download, converters, `subset`, `visualize` |
| `src/dtvd/eval/` | `coco` (accuracy), `profile` (efficiency), `corruptions` + `robustness`, `gates_off` (switch inserted blocks off), `sizes` (AP at several input sizes) |
| `src/dtvd/export.py`, `report.py` | ONNX/INT8, comparison tables |
| `src/dtvd/app/` | traffic prototype (tracking, counting, density, flow); `count_eval`: its counting error on UA-DETRAC |
| `notebooks/deploy_cpu.ipynb` | INT8 exports and example detections on a free CPU session |
| `notebooks/count_cpu.ipynb` | counting error and demo of the prototype on UA-DETRAC, on a free CPU session |
| `src/dtvd/thesis.py`, `report/` | generated LaTeX tables/figures + thesis skeleton (`report/README.md` rules) |
| `scripts/run_benchmark.sh` | train and score a list of specs on one dataset (`SEED=1`: with another training seed) |
| `scripts/run_phase3b.sh`, `notebooks/run_phase3b.ipynb` | the seed runs and the UA-DETRAC runs on Kaggle, one model per GPU |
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
6. **Never commit** `data/`, `weights/`, `runs/`, secrets or tokens. `results/` is committed: scores, curves and timings only.
7. Before a long training run: overfit test (`dtvd.data.subset --overfit` + `configs/experiments/overfit50.yaml`).
8. Keep the CLI style: every tool is `python -m dtvd.<module> --help` with a usage docstring.
9. **Commits**: a plain description of the change (what and why), no trailers, and the name of the person who commits.
   Never bypass a git hook with `--no-verify`.

## Writing the report
- Plain, simple English in the first person plural ("we trained", "we measured"). Short, direct sentences, common words.
- Say what we did, what we measured and what we concluded. Keep to the important results; failed runs stay in the log of
  `PLAN.md`. Results that show no gain are important results and are reported.
- Every number comes from `results/`, every reference is a paper we have read. Never invent either.
- No filler, no hype words, no em dashes, no rhetorical questions. "Significantly" only with a statistical test.
- Use the notation of `report/chapters/04_method.tex`.

## Known pitfalls (learned the hard way, do not reintroduce)
- INT8 (`export.py`): keep `reduce_range=True`. On CPUs without VNNI (Kaggle, many laptops), 8-bit weights overflow inside
  ONNX Runtime and the AP drops without an error. Keep `CalibStridedMinMax: 1` too, and do not use
  `CalibMaxIntermediateOutputs`: with MinMax it drops calibration images without using them (tests for both).
- Ultralytics stops non-maximum suppression after 2 s + 0.05 s per image of the batch. On a slow CPU a large batch loses
  detections without an error, so score on the CPU with batch 1.
- In a notebook, `!command {NAME}` is filled in only if every brace of the line can be filled in. One other brace (for
  example in a grep pattern) leaves the whole line as it is.
- Ultralytics' `_setup_train` re-enables `requires_grad` on every non-`freeze` layer. PEFT freezing is
  re-applied in the `on_pretrain_routine_end` callback in `train.py`. Don't "simplify" this away.
- Multi-GPU (DDP) rebuilds the trainer in new processes and `hybrid_spec` is not passed on, so the hybrid silently
  trains as the plain baseline. Train on one GPU; `train()` refuses hybrid and PEFT specs on several.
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
- `dtvd.thesis` makes tables for every folder in `results/`, so copies kept there end up in the report. The
  exception is `results/<ds>_seed<k>`: it only adds training seed k to `tables/seeds_<ds>.tex` (seed 0 is
  `results/<ds>`).
- `results/` is committed, so a clone already holds the scores of earlier runs. The runners score a model again when its
  checkpoint is newer than the score file. Do not go back to a plain "file exists" check: it would keep old scores.
- `dtvd.thesis` keeps an existing table when its source data is not on this machine (dataset statistics, overhead timings).
  With only some datasets converted, `datasets.tex` gets only those rows: check its diff before committing. The figures
  (PDF) change at every run because of their date: commit them only when the data changed.
- `.gitignore` patterns for data/outputs must be anchored (`/data/`, not `data/`): the unanchored form once
  hid the whole `src/dtvd/data/` package from git. After touching `.gitignore`, run
  `git ls-files --others --ignored --exclude-standard -- src tests configs scripts` (must list nothing).
- Before telling anyone "it works", test a **fresh clone** (`git clone <repo> /tmp/x`, then `pytest` and the smoke
  test with `PYTHONPATH=/tmp/x/src`): local working copies hide missing files.
- Pretrained weights come from `python -m dtvd.data.download weights` (into `weights/`). Do not rely on
  Ultralytics auto-download: its online check uses DNS lookups that fail behind some proxies.
- With `optimizer: auto`, Ultralytics picks MuSGD above 10,000 iterations (100 epochs on VisDrone or UA-DETRAC) and
  AdamW below. MuSGD sends every 2-D or 4-D tensor to Muon and decays every weight that is not a bias or a torch norm
  weight, so the (1, C, 1, 1) gates and the (directions, heads) SSM rates of the inserted blocks were orthogonalised
  and decayed. An `optim:` section in the model spec gives the inserted blocks their own groups (`regroup_inserted`
  in `train.py`); specs without it keep the Ultralytics groups, so earlier runs stay reproducible. A short run that
  must behave like the 100-epoch runs has to name `optimizer: MuSGD` (see `gpu_t4_pilot10.yaml`).
- Ultralytics starts the bias learning rate at `warmup_bias_lr` (default 0.1) and sets it to 0 only with
  `optimizer: auto`. A config that names an optimizer must set `warmup_bias_lr: 0.0`: with AdamW, lr 0.1 on the biases
  of newly inserted blocks broke the blocks-only fine-tuning in its first epoch (a test checks every config).
- Inserted blocks start with gamma = 0 (ReZero), so their weights get no gradient until gamma moves.
  `runs/.../gates.csv` logs mean |gamma| per block per epoch: if the hybrid matches the baseline, check it first.
- Ultralytics is AGPL-3.0, so the repository carries the AGPL-3.0 `LICENSE`. A commercial product needs an Enterprise
  licence or an AGPL release. If we ever drop Ultralytics, delete or replace `LICENSE` (see D8 in `PLAN.md`).
