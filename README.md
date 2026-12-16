# Advanced Deep Learning Models for Real-Time Vehicle Detection in Dense Urban Traffic

Final-year (PFE) startup project. `dtvd` is a reproducible pipeline that combines **lightweight YOLO
detectors** with **low-cost global-context modules** (2-D selective state space models, efficient
attention, context-aware channel modules). It adds **parameter-efficient fine-tuning**, **INT8
quantization** and **multi-metric + robustness evaluation** on dense-traffic benchmarks (VisDrone,
UA-DETRAC, BDD100K, AI City Challenge).

---

## Compute strategy: no GPU now, GPU-ready later

The code is device-agnostic. The same commands run on all three tiers, and only the experiment config changes:

| Tier | Hardware | Used for | Config |
|---|---|---|---|
| 0 | **Laptop / CPU** | development, unit tests, smoke tests, small-subset ablations, **edge-device emulation** (CPU thread limits, ONNX/INT8 latency) | `cpu_smoke.yaml`, `cpu_dev.yaml` |
| 1 | **Free cloud GPU**: Kaggle (30 GPU-h/week, T4×2/P100) or Colab (T4) | real training runs, via `notebooks/train_kaggle_colab.ipynb` | `gpu_t4.yaml`, `peft_finetune.yaml` |
| 2 | **Dedicated GPU** (later) | full-length schedules for the final thesis tables | `gpu_full.yaml` |

Simulation replaces hardware we do not have:

* **Weather simulator**: rain, fog, night, motion blur, noise and JPEG at 5 severities, generated
  deterministically from the clean benchmarks (`dtvd.eval.corruptions`). Real rainy, foggy and night
  subsets of BDD100K and UA-DETRAC are added automatically. A driving simulator such as CARLA would need a
  GPU itself, so it is left as optional future work.
* **Edge-device emulation**: latency is measured with a fixed number of CPU threads (`--threads 4`)
  on PyTorch FP32 and ONNX Runtime FP32/INT8, which stands in for embedded targets such as a Raspberry Pi 5 or Jetson CPU.
* **Cheap training**: inserted modules start as exact identities, so a COCO-pretrained YOLO is not
  disturbed. LoRA fine-tuning trains about 12 % of the weights. Both make short free-GPU sessions productive.

---

## Method overview

```
image ─► YOLO backbone ─► [SS2D ×4-dir scan] ─► FPN/PAN neck ─► P3 ─► [SS2D ×2-dir] ─► [GC] ─┐
                         (global context,                       P4 ─────────────────► [GC] ─┼─► Detect
                          occlusion reasoning)                  P5 ─────────────────► [GC] ─┘
```

| Module (`src/dtvd/models/modules`) | Idea | Cost |
|---|---|---|
| `SS2D` | 2-D selective SSM: Mamba-2 SSD core, chunked scan in pure PyTorch (CPU + ONNX friendly), VMamba-style multi-direction cross scan | O(L·Q + (L/Q)²), L = HW tokens, chunks of Q = 32: close to linear at our sizes |
| `LinearAttention2D` | ReLU linear attention (EfficientViT-style) + depthwise token aggregation | O(HW·d²) |
| `GCBlock` | Global Context block: context-aware channel transform | O(HW) |
| `SE`, `ECA`, `CBAM` | channel / spatial recalibration baselines | ≈0 |

How modules are inserted (`dtvd.models.builder`):

* Modules attach through forward hooks on chosen layers (`backbone_end`, `neck_outputs`, `p3`, `p4`, `p5`, or an index).
* No pretrained parameter is renamed, so `yolov8n.pt`, `yolo11n.pt` and others load 1:1.
* Each block is wrapped as `y = x + γ·(block(x) − x)` with `γ = 0` at init, so the hybrid model is exactly the pretrained detector at step 0.

PEFT modes (`dtvd.models.peft`): `none`, `freeze_backbone`, or `lora`. LoRA for convolutions is applied after BatchNorm, so it
**merges exactly** into the fused inference weights (no runtime overhead after `merge_lora`).

### Model specs (`configs/models/`)

| Spec | Description |
|---|---|
| `yolov8n`, `yolo11n`, `yolo11s`, `rtdetr-l` | baselines (CNN and transformer SOTA) |
| `yolov8n-eca`, `-gc`, `-linattn`, `-ssm` | single-mechanism ablations |
| `yolov8n-hybrid` | **proposed**: SS2D (backbone end + P3) + GC (all scales) |
| `yolov8n-hybrid-g001` | proposed, residual gates started at 0.01 instead of 0 |
| `yolov8n-hybrid-groups`, `-groups-lr3`, `-groups-lr10` | proposed, inserted blocks in optimizer groups of their own (no weight decay and no Muon on gates and SSM rates; ×1, ×3 or ×10 learning rate) |
| `yolov8n-hybrid-lora` | proposed + LoRA PEFT (≈12 % trainable parameters) |
| `yolov8n-hybrid-core` | proposed without the GCBlocks on P4 and P5, which the trained hybrid does not use |
| `yolov8n-hybrid-on-trained` | blocks added to an already trained yolov8n, only the blocks train |
| `yolov8n-p2`, `yolov8n-p2-hybrid` | extra stride-4 head for tiny vehicles, plain and with the blocks |
| `yolov8s`, `yolov8s-hybrid-core` | next model size up, plain and with the blocks |
| `yolo11n-hybrid` | hybrid modules on YOLO11n |

Reference cost at 640×640, 7 classes. Params and GFLOPs come from `dtvd.eval.profile`. The latency overhead
was measured with `dtvd.eval.overhead` (paired, CPU, 4 threads, PyTorch FP32) against yolov8n at ≈73 ms per image:

| Model | Params (M) | GFLOPs | CPU latency overhead |
|---|---|---|---|
| yolov8n | 3.13 | 8.65 | — |
| yolov8n-gc | 3.18 | 8.65 | +2 to +4 % |
| yolov8n-ssm | 3.37 | 8.90 | +9 to +12 % |
| yolov8n-linattn | 3.42 | 9.16 | +18 to +20 % |
| yolov8n-hybrid | 3.43 | 8.99 | +15 to +24 % over repeated runs (was +64 % before the SS2D CPU optimisation) |

---

## Quick start

```bash
# 1. install (CPU-only machine: install the CPU build of torch first)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # skip on GPU machines
pip install -e ".[deploy,dev]"

# 2. check everything works (~15 min on a 4-core CPU, downloads VisDrone-val ≈ 80 MB)
pytest -q
bash scripts/smoke_test.sh
```

### Data

```bash
python -m dtvd.data.download weights                                     # COCO checkpoints -> weights/
python -m dtvd.data.download visdrone --out data/raw/visdrone            # direct download
python -m dtvd.data.download uadetrac                                    # prints Kaggle instructions (also bdd100k, aicity)

python -m dtvd.data.convert visdrone --src data/raw/visdrone --out data/processed/visdrone --classes vehicles
python -m dtvd.data.convert uadetrac --src data/raw/ua-detrac --out data/processed/uadetrac --stride 10
python -m dtvd.data.convert bdd100k  --src data/raw/bdd100k  --out data/processed/bdd100k
python -m dtvd.data.convert aicity   --src data/raw/aicity   --out data/processed/aicity

# small subsets for CPU work
python -m dtvd.data.subset --data data/processed/visdrone/data.yaml --out data/processed/visdrone-mini --train 500 --val 200
```

Each converted dataset contains YOLO labels, `data.yaml`, `stats.json` (thesis dataset table) and
`meta/*_boxes.csv` (per-box occlusion level and scale). It also contains `splits/val_weather_*.txt` and
`val_timeofday_*.txt` (real adverse-condition subsets). Class presets are `all` (official label set, for
comparison with published results), `vehicles`, or `single`. Ignored regions are greyed out.

| Dataset | Access | Notes |
|---|---|---|
| VisDrone2019-DET | direct download | drone view, ~43 vehicles/img on val, 56 % small |
| UA-DETRAC | Kaggle mirror | 25 fps CCTV video, frame stride 10, weather + occlusion ratio |
| BDD100K | free registration | weather and time-of-day labels give real rain, fog and night subsets |
| AI City Challenge | request form | CityFlow MTMC (MOT gt; only multi-camera vehicles labelled) or FishEye8K via `convert coco` |

### Train / evaluate

```bash
# train (any Ultralytics arg via --set; resume with --resume .../last.pt)
python -m dtvd.train --model configs/models/yolov8n-hybrid.yaml --data data/processed/visdrone/data.yaml \
    --exp configs/experiments/gpu_t4.yaml

# accuracy: AP (100 detections per image and class, COCO default), AP@500, AP50, AP75, AP_S/M/L, per class, per occlusion level
python -m dtvd.eval.coco --model runs/visdrone/yolov8n-hybrid/weights/best.pt --data data/processed/visdrone/data.yaml

# efficiency: params, GFLOPs (incl. SSM/attention matmuls), latency/FPS, memory, edge emulation
python -m dtvd.eval.profile configs/models/yolov8n.yaml configs/models/yolov8n-hybrid.yaml --threads 4 --repeats 3
# latency overhead of variants vs a baseline, paired in one process (robust on noisy machines)
python -m dtvd.eval.overhead configs/models/yolov8n.yaml configs/models/yolov8n-hybrid.yaml --threads 4

# robustness: synthetic rain/fog/night × severities + real adverse subsets -> mPC, rPC
python -m dtvd.eval.robustness --models runs/visdrone/*/weights/best.pt --data data/processed/visdrone/data.yaml \
    --out results/visdrone/robustness.csv

# deployment: merge LoRA -> ONNX -> static INT8 (ORT, QDQ) + accuracy/latency comparison
python -m dtvd.export --weights runs/visdrone/yolov8n-hybrid/weights/best.pt --int8 \
    --calib-data data/processed/visdrone/data.yaml --eval --threads 4

# everything for a list of models + comparison table (resumable across Kaggle sessions)
bash scripts/run_benchmark.sh data/processed/visdrone/data.yaml configs/experiments/gpu_t4.yaml \
    yolov8n yolov8n-eca yolov8n-gc yolov8n-linattn yolov8n-ssm yolov8n-hybrid yolo11n
```

### Prototype: traffic monitoring (counting, density, flow)

```bash
python -m dtvd.app.traffic --model runs/visdrone/yolov8n-hybrid/weights/best.pt --source traffic.mp4 \
    --line 0,0.6,1,0.6 --roi "0.05,0.35;0.95,0.35;0.95,0.95;0.05,0.95" --out runs/app/demo
```

The prototype tracks vehicles (ByteTrack) in a video file, RTSP stream, webcam or frame folder (e.g. a
UA-DETRAC sequence). It counts line crossings per class and direction. It also measures density as
occupancy inside an ROI, with free / moderate / dense / congested levels to calibrate per camera, and
flow in vehicles per minute. Outputs are `annotated.mp4`, `frames.csv`, `events.csv`, `summary.json` and `timeline.png`.
It works with `.pt` and ONNX FP32/INT8 models. COCO weights also work, since vehicle classes are selected by name. With no
traffic video at hand, `python -m dtvd.app.demo_video` makes a panning test clip from a still image.

### Thesis

```bash
python -m dtvd.thesis                         # results/ -> report/tables/*.tex, report/figures/*.pdf
cd report && latexmk -pdf main.tex            # or Overleaf (pdfLaTeX)
```

See `report/README.md` for the rules: numbers only from generated tables, and verified citations.

---

## Repository layout

```
configs/models/        hybrid model specs (base YOLO + inserted modules + PEFT)
configs/experiments/   training hyper-parameters per compute tier
src/dtvd/models/       SS2D, linear attention, channel modules, builder (hooks), PEFT / LoRA
src/dtvd/data/         download, converters (VisDrone, UA-DETRAC, BDD100K, AI City, COCO), subsets
src/dtvd/eval/         COCO metrics, profiling, corruptions, robustness
src/dtvd/train.py      Ultralytics trainer with hybrid models + PEFT
src/dtvd/export.py     LoRA merge, ONNX, INT8 quantization
src/dtvd/report.py     comparison tables
src/dtvd/app/          traffic-monitoring prototype (tracking, counting, density, flow)
src/dtvd/thesis.py     generates the thesis tables (LaTeX) and figures (PDF) from results/
report/                LaTeX thesis skeleton (chapters, bibliography, generated tables/figures)
notebooks/             Kaggle / Colab training notebook
scripts/               smoke test, benchmark runner
docs/CONTINUE.md       current state, next steps and how to run them (start here)
docs/EXPERIMENTS.md    research plan, ablations, thesis tables, timeline
docs/DEVELOPMENT.md      developer notes (setup, checks, pitfalls); PLAN.md = task list
tests/                 unit tests (SSD scan vs recurrence, identity-at-init, LoRA merge, converters, ...)
```

`data/`, `weights/` and `runs/` are git-ignored. `results/` holds the scores, curves and timings of every run.

## License

Copyright (C) 2026 Bellatreche Mohamed Amine and Cherif Imane Ghizlane.

This project is released under the **GNU Affero General Public License v3.0** (see `LICENSE`), because it builds on
[Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0). A commercial product that ships Ultralytics code
or weights needs an Ultralytics Enterprise licence, or must be released under AGPL-3.0.

If we stop using Ultralytics (for example by switching to a permissively licensed detector) or buy a commercial
licence, the `LICENSE` file, this section and the `pyproject.toml` classifier must be reviewed: delete or replace
them. See decision D8 in `PLAN.md`.
