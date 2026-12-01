# PLAN.md — living plan (update the checkboxes and the log as work progresses)

Research plan and experiment definitions: `docs/EXPERIMENTS.md`. Developer notes: `docs/DEVELOPMENT.md`.

## Decisions (D) and assumptions (A) — pending supervisor confirmation where marked ⏳
- D1 Compute: CPU for development, free cloud GPU (Kaggle/Colab) for training, dedicated GPU later. "Simulators" =
  cloud notebooks + synthetic weather corruptions + CPU/ONNX edge emulation. ⏳
- D2 Base detectors: YOLOv8n / YOLO11n (nano scale) + COCO-pretrained weights; RT-DETR-L as transformer reference.
- D3 Proposed model: SS2D after backbone + SS2D on P3 + GCBlock on P3/P4/P5 (`yolov8n-hybrid`).
- D4 Main datasets: VisDrone (direct download) and UA-DETRAC (Kaggle mirror). BDD100K for real-weather robustness.
  AI City only for cross-domain tests (access request, incomplete MTMC labels). ⏳
- D5 Classes: vehicle classes only (`--classes vehicles`), plus the official full label set on VisDrone for SOTA comparison. ⏳
- D6 Input 640 px, UA-DETRAC frame stride 10, maxDets 500, seed 0 (3 seeds for final table if GPU time allows).
- D7 Embedded proxy: latency on 4 CPU threads + ONNX Runtime INT8 (no physical Jetson / Raspberry Pi). ⏳

## Phase 0: Setup ✅
- [x] Package, configs, converters, training, eval, export, report, tests, smoke test
- [x] Kaggle/Colab notebook
- [x] Developer notes / PLAN.md
- [ ] Supervisor approval of D1–D7 (email sent: yes/no, date)

## Phase 1: Data
- [ ] Download VisDrone train/val/test-dev, convert (`vehicles` and `all`), `visualize` 20 images per split
- [ ] UA-DETRAC from Kaggle: convert with stride 10, visualize, check weather/occlusion subsets in `stats.json`
- [ ] BDD100K registration → convert → check `splits/val_weather_*.txt`
- [ ] AI City access request
- [ ] Dataset statistics table (from `stats.json`) → thesis chapter 3

## Phase 2: Baselines (E1) on Kaggle
- [x] Overfit-50 test yolov8n-hybrid on CPU (mAP50 0.04 → 0.65 @ epoch 114, 416 px): learning works
- [ ] Overfit-50 test for yolov8n (baseline) at 640 px on Kaggle
- [ ] yolov8n, yolo11n on VisDrone (`gpu_t4.yaml`) and record GPU-hours per run
- [ ] yolo11s, rtdetr-l on VisDrone
- [ ] same on UA-DETRAC

## Phase 3: Hybrid + ablations (E2, E3)
- [ ] yolov8n-hybrid on VisDrone, compare with E1
- [ ] eca / gc / linattn / ssm ablations
- [ ] directions, d_state, insertion point sensitivity
- [ ] p2 variant, yolo11n-hybrid
- [ ] PEFT: full vs freeze_backbone vs LoRA r4/8/16
- [x] Speed up the SS2D CPU path: hybrid overhead +64 % → +24 % (paired, CPU-4); SS2D +17 % → +9 %

## Phase 4: Deployment + robustness (E4–E6)
- [ ] INT8 mixed vs full, FP16 GPU: AP / size / latency
- [ ] Robustness: synthetic (rain/fog/night × 5) + real BDD/DETRAC subsets
- [ ] Occlusion & scale analysis, qualitative figures
- [x] Prototype `dtvd.app.traffic`: tracking, line counting, occupancy density, flow; CSV/JSON/video/chart
- [ ] Record a real demo on a traffic video / UA-DETRAC sequence with the best trained model; calibrate density levels

## Phase 5: Report and defense
- [ ] LaTeX report skeleton (Overleaf): figures/tables generated from `results/`
- [ ] Chapters: intro, state of the art, method, experiments, startup/business, conclusion
- [ ] Slides + demo video

## Log
- 2026-12-01: SS2D optimised (matmul SSD, batched directions, head_dim 64 / chunk 32, pooled P3 scan,
  delta/gate fast paths). Changes SS2D defaults -> applies to models trained from now on.
- 2026-12-01: scaffold pushed; CPU smoke test passes end to end; VisDrone-val conversion verified visually.
