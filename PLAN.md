# PLAN.md — living plan (update the checkboxes and the log as work progresses)

Current state and how to run the next step: `docs/CONTINUE.md`.
Research plan and experiment definitions: `docs/EXPERIMENTS.md`. Developer notes: `docs/DEVELOPMENT.md`.

## Decisions (D) and assumptions (A) — pending supervisor confirmation where marked ⏳
- D1 Compute: CPU for development. The incubator offers a GPU for training (type unknown: ask for the model and
  memory size); Kaggle/Colab free GPUs stay as the fallback. "Simulators" =
  cloud notebooks + synthetic weather corruptions + CPU/ONNX edge emulation. ⏳
- D2 Base detectors: YOLOv8n / YOLO11n (nano scale) + COCO-pretrained weights; RT-DETR-L as transformer reference.
- D3 Proposed model: SS2D after backbone + SS2D on P3 + GCBlock on P3/P4/P5 (`yolov8n-hybrid`).
- D4 Main datasets: VisDrone (direct download) and UA-DETRAC (Kaggle mirror). BDD100K for real-weather robustness.
  AI City only for cross-domain tests (access request, incomplete MTMC labels). ⏳
- D5 Classes: vehicle classes only (`--classes vehicles`), plus the official full label set on VisDrone for SOTA comparison. ⏳
- D6 Input 640 px, UA-DETRAC frame stride 10, AP with the COCO default of 100 detections per image and class (the other
  scores with 500), seed 0 (3 seeds for final table if GPU time allows).
- D7 Embedded proxy: latency on 4 CPU threads + ONNX Runtime INT8 (no physical Jetson / Raspberry Pi). ⏳
- D8 Licence: AGPL-3.0 (`LICENSE`), because we use Ultralytics. Decide the product route after the first results and
  the incubator's legal advice: open the code, buy an Ultralytics Enterprise licence (quote needed), or switch to a
  permissively licensed detector. If we stop using Ultralytics or buy a licence: delete or replace `LICENSE`, and
  update the README licence section and the `pyproject.toml` classifier.
- D9 The hybrid architecture is the research core of the thesis (see `docs/PROJECT.md`). Results are reported
  honestly, including negative ones. The product uses the best configuration found.
- D10 Storing the traffic numbers (forecasting feature): by default on the on-site computer, inside the client's network
  (counts, density, flow only; no video, no plates, no faces). The client owns the numbers and can export them at any time.
  A small forecasting model is trained and run on that same computer, using only that client's own numbers. Data is never
  pooled across clients. A central server on our side is used only with the client's written approval (what is stored, who
  owns it, how long, hosted in Algeria) and after legal advice on law 18-07 and the rule on public bodies' video systems. ⏳
- D11 Model optimisation option (client's own data only): the client can ask us to get the best possible model for their
  site. We (a) tune the model already trained on their numbers, (b) train other model types and compare them with it on
  held-out weeks, and keep the best. This runs on the site computer, so nothing leaves. If the client prefers, they send us
  an export in writing; we use it only for their model, send the model back, and delete the export after an agreed time.
  Any other use of a client's numbers (for example for other clients) needs a separate signed agreement. ⏳

- D12 Supervisor's direction (12 Dec 2026): work with the public benchmark datasets first (VisDrone, UA-DETRAC, BDD100K).
  Do not ask outside people or bodies for real-case video until we can show a promising model.
- D13 Model tiers for the product (15 Dec 2026): one model per kind of client hardware. Light = mini PC (4-core CPU,
  ONNX Runtime INT8), Normal = ordinary PC (CPU only), Ultra = PC with an NVIDIA GPU (FP16). Each tier uses the most
  accurate model that meets the tier's speed target, read from measured accuracy-speed curves (Phase 3b). Speed
  targets still to set; first guess: at least 10 frames per second per camera on that hardware. ⏳

Project brief and objective coverage: `docs/PROJECT.md`.

## Phase 0: Setup ✅
- [x] Package, configs, converters, training, eval, export, report, tests, smoke test
- [x] Kaggle/Colab notebook
- [x] Developer notes / PLAN.md
- [ ] Supervisor approval of D1–D7 (email sent; first reply 12 Dec 2026 gives D12, no answer on D1–D7 yet)

## Phase 1: Data
- [x] Download VisDrone train/val/test-dev, convert (`vehicles` 7 classes and `all` 10 classes), `visualize` 20 images per split
  (6471 / 548 / 1610 images, matches the official sizes; labels checked by eye)
- [ ] UA-DETRAC from Kaggle: convert with stride 10, visualize, check weather/occlusion subsets in `stats.json`.
  12 Dec: converted on Kaggle CPU (`notebooks/prepare_uadetrac.ipynb`): 60 train sequences / 8232 images / 62086 boxes,
  40 test sequences / 5625 images / 68401 boxes; 4 images checked by eye; weather subsets add up. Occlusion not checked yet.
- [ ] BDD100K (no sign-up needed on the official download page; a Kaggle mirror also exists) → convert → check
  `splits/val_weather_*.txt`. Licence: free for educational, research and not-for-profit use only, so check dataset
  licences before the product uses weights trained on them
- [ ] AI City: per its dataset-access page no request form is needed any more; download the tracks when we need them
- [ ] Dataset statistics table (from `stats.json`) → thesis chapter 3 (VisDrone rows generated; add UA-DETRAC, BDD100K)

## Phase 2: Baselines (E1) on Kaggle
- [x] After the first Kaggle run of `yolov8n-hybrid`, read `runs/.../gates.csv` (mean |gamma| per inserted block).
  Done with option (b), see the 2026-12-13 log: the start value did not change the result. Option (a) not tried.
  Rule: if gamma is still < ~0.05 after 20-30 epochs, the blocks are barely used. Then (a) give the inserted
  modules a higher learning rate (separate optimizer group, to implement), or (b) start gamma at a small
  nonzero value with `gamma_init: 0.01` in the model spec (already supported by the spec). Re-run and compare.
  Note: with `optimizer: auto`, Ultralytics uses AdamW below 10,000 iterations and MuSGD above (100 epochs on
  VisDrone-train is just above), and plain SGD-style steps shrink with the gradient, so gamma may move slowly.
- [x] Overfit-50 test yolov8n-hybrid on CPU (mAP50 0.04 → 0.65 @ epoch 114, 416 px): learning works
- [x] Overfit-50 test for yolov8n (baseline) at 640 px on Kaggle (mAP50 0.83 @ epoch 150; repeat for the hybrid, see log)
- [x] yolov8n, yolo11n on VisDrone (`gpu_t4.yaml`) and record GPU-hours per run (about 1.7 h each on one T4, see log)
- [ ] yolo11s, rtdetr-l on VisDrone
- [ ] same on UA-DETRAC (yolov8n and yolov8n-hybrid done, see the 2026-12-13 log; the others not yet)

## Phase 3: Hybrid + ablations (E2, E3)
- [x] yolov8n-hybrid on VisDrone, compare with E1 (no clear gain on seed 0, see log)
- [x] Optimizer groups for the inserted blocks (E2h, Phase 2 option (a)): code and specs done (see the 2026-12-13 log).
  Done: the 100-epoch x3 run gives no gain (see the 2026-12-14 log); chapter 5 updated.
  Next: 10-epoch pilot on VisDrone with `gpu_t4_pilot10.yaml` for `yolov8n-hybrid` (control), `yolov8n-hybrid-groups`
  and `yolov8n-hybrid-groups-lr10` (about 15 min each); compare mAP50-95 and `gates.csv` at epoch 10, check that the
  ×10 run is stable. Then one 100-epoch run of the better setting (about 2.3 h) and compare with yolov8n.
  Pilot done (see log): no AP difference at epoch 10, x10 opens the gates most and is stable. The 100-epoch x10 run
  diverged at epoch 15 (see the 2026-12-14 log). Next: 100-epoch run of `yolov8n-hybrid-groups-lr3` (x3), then
  fill the todo at the end of `sec:training_inserted` in chapter 5 (the failed x10 run is a result to report too).
- [ ] Why the hybrid gives no gain on VisDrone (2026-12-14): small-object recall is about 0.18 for every model and
  per-class differences are within one-seed noise, so the limit is resolution, which context blocks do not add.
  Next, in this order: (1) `dtvd.eval.gates_off` on the trained hybrid (does AP drop when a block is off?);
  (2) yolov8n vs yolov8n-p2 vs yolov8n-p2-hybrid at 640 px; (3) yolov8n vs yolov8n-hybrid at 1024 px
  (`gpu_t4_1024.yaml`, `IMGSZ=1024 TAG=_1024`); (4) UA-DETRAC again with `--val-every 6` (val from training sequences).
  Done (see the 2026-12-15 log): (1), (2) and the test-dev scores. On test-dev every hybrid is 0.4-0.7 points above
  yolov8n, and P2 lifts small-object recall (0.149 -> 0.183) but the two do not add up. The rest ((3) 1024 px,
  (4) UA-DETRAC with a proper val split, more seeds, the speed of the P2 models) is now in Phase 3b.
- [ ] eca / gc / linattn / ssm ablations
- [ ] directions, d_state, insertion point sensitivity
- [ ] p2 variant, yolo11n-hybrid
- [ ] PEFT: full vs freeze_backbone vs LoRA r4/8/16
- [x] Speed up the SS2D CPU path: hybrid overhead +64 % → +24 % (paired, CPU-4); SS2D +17 % → +9 %

## Phase 3b: Model tiers and where the hybrid wins (E8, D13)
The hybrid wins a tier if, at that tier's speed, it beats the plain model by more than the spread between seeds.
Its test-dev gain (0.4-0.7 points) comes from one seed per model, and a larger input may give yolov8n the same gain
for the same time, so both are checked before more block variants are trained. Training longer would not help:
every VisDrone run peaks between epochs 65 and 88 and then stays flat.
- [x] 1. AP on VisDrone test-dev at 512, 640, 768, 896 and 1024 px for yolov8n and yolov8n-hybrid-core (the trained
  hybrid with its P4/P5 GCBlocks off: `dtvd.eval.sizes --off L18.GCBlock#0 L21.GCBlock#0`), and latency at the same
  sizes on 4 CPU threads (FP32) and on the T4 (FP16) with `dtvd.eval.profile`, P2 specs included. No training.
  Done, with 672, 704, 1152 and 1280 px added (see the 2026-12-15 log). On the T4 the time hardly grows with the
  input size and the hybrid stays 0.4-0.6 points ahead from 640 px up (24.0 against 23.4 at 1280 px). On 4 CPU
  threads yolov8n at a slightly larger input beats the hybrid for the same time (672 px: 130 ms and 18.9, hybrid at
  640 px: 137.5 ms and 18.7). So the hybrid can only win the Ultra tier; steps 2 and 5 decide it.
- [ ] 2. Seeds 1 and 2 of yolov8n and yolov8n-hybrid at 640 px on VisDrone (about 8 GPU-hours).
  Run: `notebooks/run_phase3b.ipynb` on Kaggle (T4 x2, Save & Run All) with `STEP = "seeds"`. Scored on val and on
  test-dev at 640, 1024, 1152 and 1280 px, the hybrid with and without its P4/P5 GCBlocks. Seed k goes to
  `results/visdrone_seed<k>/` and `results/visdrone_testdev_seed<k>/`; `dtvd.thesis` then writes `seeds_<ds>.tex`
  (mean, std, and the gain over yolov8n with the same seed).
- [ ] 3. UA-DETRAC with a validation split from the training sequences (`--val-every 6`), yolov8n and yolov8n-hybrid
  (about 4 GPU-hours). Fixed street cameras are the product's setting.
  Run: the same notebook with `STEP = "uadetrac"` and the UA-DETRAC dataset as input. The test-set scores go to
  `results/uadetrac/` and replace the 2026-12-13 ones, where the test set was also used to pick the checkpoint (git
  keeps those).
- [ ] 4. yolov8s and yolov8s-hybrid-core at 640 px on VisDrone (roughly 7 GPU-hours, to measure). Weights:
  `python -m dtvd.data.download weights --names yolov8s.pt`. On the CPU, compare them with yolov8n at the larger
  input that takes the same time (step 1 showed that a larger input beats the blocks there).
- [ ] 5. Ultra tier at 1024 px (`gpu_t4_1024.yaml`), INT8 exports of the tier picks, tier table in the report.
  Models trained at 640 px peak at 1152-1280 px on test-dev. Time the hybrid in FP32 and FP16 in the same session:
  in FP16 it looked slower than in FP32 (see the 2026-12-15 log).
- [ ] 6. `yolov8n-eca`, `-gc`, `-linattn`, `-ssm` on VisDrone, seed 0, right after steps 2 and 3 (about 8 GPU-hours).
  Contribution 1 of the brief is a comparison of hybrid architectures, and these were never trained.
Step 4 must also compare plain yolov8s with yolov8n-hybrid on the GPU: at the same time per image a larger plain model
may be more accurate. Steps 2-4 and 6 run two at a time, one per T4 of a Kaggle session.

### Review of 15 December: code fixes, all done on 16 December (with tests)
- [x] `dtvd.eval.profile`, `overhead` and `export --eval` did not start on Windows (`import resource`).
- [x] Image lists were split on spaces, so a folder name with a space broke `eval/coco.py`, `eval/robustness.py` and
  `data/subset.py`. `data/subset.py` also needed the right to create symlinks.
- [x] `AP` uses 100 detections per image and class (COCO default), not 500 as the docs said. `AP` is unchanged, `AP@500`
  is now reported next to it (at most 0.13 points higher on our models), and the docs say what is what.
- [x] SS2D is close to linear, not strictly linear: the step between chunks costs O((L/Q)^2). Wording corrected.
- [x] `ultralytics==8.4.235` pinned in `pyproject.toml` and `requirements.txt`.
- [x] Prototype: the flow rate no longer jumps to hundreds of vehicles per minute in the first seconds.
- [x] `convert coco`, called once per split, reset the statistics of the splits converted before.

## Phase 4: Deployment + robustness (E4–E6)
- [ ] INT8 mixed vs full, FP16 GPU: AP / size / latency
- [ ] Robustness: synthetic (rain/fog/night × 5) + real BDD/DETRAC subsets
- [ ] Occlusion & scale analysis, qualitative figures
- [x] Prototype `dtvd.app.traffic`: tracking, line counting, occupancy density, flow; CSV/JSON/video/chart
- [ ] Record a real demo on a traffic video / UA-DETRAC sequence with the best trained model; calibrate density levels

## Phase 5: Report and defense
- [x] LaTeX report skeleton (`report/`, compiles); tables/figures generated by `python -m dtvd.thesis`
- [x] Verify every bib entry; write state of the art from papers actually read
- [ ] Fill chapters: intro (local context), state of the art, experiments analysis, startup/BMC, conclusion
- [ ] Slides + demo video

## Phase 6: Forecasting feature (product only, after the pilot; not needed for the thesis)
- [ ] Store the numbers: write counts, density level and flow per 1-minute bucket to a local SQLite file on the site
  computer (schema, retention period, backup); test with the output of `dtvd.app.traffic`
- [ ] Export tool: one command that writes the stored numbers to CSV. The client can run it at any time (data belongs to
  the client, see D10)
- [ ] Get data: forecasting needs weeks of continuous numbers from a pilot site. Until then, only test the code on
  public sequences. Do not report forecast accuracy from synthetic data
- [ ] Baselines first: same hour last week, seasonal naive, then one simple model (for example gradient boosting on
  time-of-day / day-of-week features, or SARIMA). Metric: MAE and MAPE on held-out weeks
- [ ] Small on-site model: retrain on the site computer (for example weekly) on that client's own numbers, CPU only. Keep it
  only if it beats the baselines on held-out weeks
- [ ] Optimisation option (D11): a command that tunes the current model and trains the other candidate models on the same
  client's numbers, compares them on held-out weeks, keeps the best and writes a short report for the client. Runs on
  site by default
- [ ] Contract: licence and services template with an optional annex for model optimisation on the client's own data
  (on site, or by export with deletion afterwards). Template in `docs/contracts/`. Review by the incubator's legal
  adviser before use; check the software licence terms against D8
- [ ] Client approval of where the numbers are stored before any data leaves the site network (D10)
- [ ] Cost model: decide whether optimisation is included in the licence or sold as an add-on, and add it to
  `cost_revenue_model.xlsx`
- [ ] Legal check: law 18-07 and the rule on public bodies' video systems, for exports and for any central storage

## Log
- 2026-12-16 (evening): seed 1 on Colab was lost at about epoch 50 (machine closed, no new GPU given), so both seeds are
  still to train. The INT8 models lost about 5 AP points on Kaggle (yolov8n 0.182 to 0.132 at 640 px, scores in
  `results/visdrone_testdev/export_int8_8bit_weights.json`). Cause: 8-bit weights overflow in ONNX Runtime on processors
  without VNNI, and the Kaggle one has none. Weights now use 7 bits (`reduce_range`), the calibration method is
  picked on val, and activation ranges are read one image at a time; tests for all of it. New score run started on Kaggle.
  `run_phase3b.sh` has a `peft` step, and its `uadetrac` step now also scores the test images of each weather.
  Counting error and demo of the prototype: running on a Kaggle CPU session (`notebooks/count_cpu.ipynb`). Report: startup
  chapter, conclusion, abstracts, local context and the analysis sections are written. Next steps: `docs/CONTINUE.md`.
- 2026-12-16: chapter 2 written and all references checked on the pages of the papers; chapter 4 has the architecture
  figure, the algorithm of the chunked scan and the share of trainable parameters with LoRA. Generated tables now fit the
  page. UA-DETRAC converted again with the corrected converter on a Kaggle CPU session: 60 train sequences / 8232 images /
  59,170 boxes and 40 test sequences / 5625 images / 63,184 boxes; 8,133 vehicles inside ignored regions are left out.
  Seed 1 is training on Colab and the INT8 job runs on Kaggle: see `docs/CONTINUE.md` for what to collect.
- 2026-12-15: review of the code, data, results and report. Two label errors found in the UA-DETRAC conversion, checked on
  the original annotations, and fixed with tests. (1) The hidden share of an overlap was always given to the vehicle that
  carries the record, but `occlusion_status` 1 means the other vehicle is the hidden one, so the AP per occlusion level
  was wrong. (2) Vehicles inside the ignored regions, which we paint grey, were kept as labels: 811 of 6,114 boxes in a
  sample of 18 test sequences were at least half covered. They are now left out, as in the official toolkit. The
  UA-DETRAC runs of 2026-12-13 used these labels and are no longer used in chapter 5. The image counts do not change, the
  box counts go down. VisDrone was checked too (2 of 638 vehicles half covered) and its results stand. The test-dev gain
  of the hybrids over yolov8n is 0.43 to 0.64 points, so "0.4 to 0.7" was corrected to "0.4 to 0.6".
- 2026-12-01: full VisDrone downloaded and converted; dataset table generated. Tool-specific notes kept local only,
  history cleaned.
- 2026-12-01: fixes: `.gitignore` hid `src/dtvd/data/` (fixed, fresh-clone smoke test), weights download
  command, per-epoch gate (gamma) logging, title page filled in.
- 2026-12-01: SS2D optimised (matmul SSD, batched directions, head_dim 64 / chunk 32, pooled P3 scan,
  delta/gate fast paths). Changes SS2D defaults -> applies to models trained from now on.
- 2026-12-01: scaffold pushed; CPU smoke test passes end to end; VisDrone-val conversion verified visually.
- 2026-12-12: Kaggle notebook: added an overfit-50 sanity cell (baseline and hybrid at 640 px), one model per session
  (the 10.5 h cap per run does not fit two runs in a 12 h session), and a cell that shows `gates.csv` after the hybrid run.
- 2026-12-12: first Kaggle run on two T4: the multi-GPU launcher did not pass `hybrid_spec`, so the "hybrid" sanity run
  was the plain baseline (same metrics and parameter count). Training now uses one GPU, and the notebook stops if the
  hybrid does not have more parameters than the baseline. The hybrid sanity check at 640 px still has to pass.
- 2026-12-12: overfit-50 at 640 px passed for both on one T4 (150 epochs): yolov8n mAP50 0.873 (3,139,445 parameters),
  yolov8n-hybrid 0.853 (3,439,276 parameters).
- 2026-12-12: `time: 10.5` in `gpu_t4.yaml` made Ultralytics ignore `epochs: 100` and plan 585 epochs. Removed, with a
  test. Started yolov8n, yolov8n-hybrid and yolo11n on VisDrone (100 epochs each) in an interactive Kaggle session.
- 2026-12-13: yolov8n, yolov8n-hybrid and yolo11n trained 100 epochs each on VisDrone vehicles (one T4, one seed), then
  accuracy, speed and synthetic weather runs. Weights and `results/visdrone/` are in the Kaggle notebook output
  (not yet copied into the repo). About 1.7 h, 2.3 h and 1.7 h of training (read from the session clock).
  Hybrid AP is within 0.001 of yolov8n and slower. Gates at epoch 100: P3 SS2D 0.29, backbone SS2D 0.13, P3 GCBlock
  0.13, P4 GCBlock 0.048, P5 GCBlock 0.026, so the Phase 2 gamma rule applies to the P4 and P5 blocks.
- 2026-12-13: `run_benchmark.sh` treated a cut run as finished because `best.pt` exists from the first epoch. It now
  resumes it (test added).
- 2026-12-13: the robustness step took over 2 h. It computes the per-occlusion and per-class scores for every condition
  and uses neither.
- 2026-12-13: added `yolov8n-hybrid-g001` (same modules, gates start at 0.01) to test the Phase 2 gamma rule.
- 2026-12-13: trained `yolov8n-hybrid-g001` 100 epochs on VisDrone vehicles (one T4, seed 0). The Kaggle session was
  replaced after epoch 32 and the run was resumed from `last.pt`. AP 0.2198 (hybrid started at 0: 0.2213, yolov8n:
  0.2206). Gates at epoch 100 are close to the first hybrid's: backbone SS2D 0.15, P3 SS2D 0.29, P3 GCBlock 0.13,
  P4 GCBlock 0.048, P5 GCBlock 0.025. So the start value is not why the P4 and P5 gates stay low. AP on large objects
  differs by 0.035 between the two hybrids (0.513 and 0.478), so differences of that size on one seed mean little.
  Speed and weather runs were not repeated. Results and weights are in Version 8 of the Kaggle notebook output.
- 2026-12-13: trained yolov8n and yolov8n-hybrid on UA-DETRAC (stride 10, car/bus/van/others, one T4, seed 0). Both
  stopped early (patience 30): yolov8n after 56 epochs (best 26, 1.4 h), the hybrid after 60 (best 30, 2.2 h).
  The test sequences are also the validation set, so the best checkpoint is picked on the data that is scored.
  Best checkpoint: AP 0.450 for the hybrid and 0.416 for yolov8n. This is not a real gain. It comes only from
  `others` (0.357 against 0.164; 1,701 of 68,401 test boxes). The hybrid is lower on car (0.565 / 0.575), bus
  (0.532 / 0.550) and van (0.346 / 0.374). Final checkpoint: AP 0.380 for the hybrid and 0.395 for yolov8n, with
  `others` at 0.10 for both. Ultralytics mAP50-95 averaged over epochs 10-56: 0.416 and 0.412.
  Result files and weights are in Version 9 of the Kaggle notebook output (`results/uadetrac/`, `*_last_coco.json`
  are the final checkpoints).
- 2026-12-13: after an early stop, `gates.csv` gets one extra row (epoch 61 for a 60-epoch run).
- 2026-12-13: the hybrid's optimizer settings. With `optimizer: auto`, the 100-epoch runs on VisDrone and UA-DETRAC
  use MuSGD, which sends every 2-D or 4-D tensor to Muon and decays every weight that is not a bias or a torch norm
  weight. So the (1, C, 1, 1) gates and the SSM rates A_log and dt_bias of the inserted blocks were orthogonalised
  like weight matrices and pulled towards zero, and D and the LayerNorm2d scales were decayed. For a 1 x C gate,
  the Muon step has a fixed size whatever the gradient, so the gate values may follow the learning-rate schedule more
  than the usefulness of each block. This could explain why they end at almost the same values on VisDrone and
  UA-DETRAC (P3 SS2D 0.29 and 0.28, P5 GCBlock 0.025 and 0.022); not tested. Added an optional `optim:` section to
  the model spec (`regroup_inserted` in `train.py`): gates, SSM rates, D, norms and biases of the inserted blocks get
  no weight decay and plain momentum SGD, their conv/linear weights keep Muon, and all of them get `lr_mult` times
  the learning rate. New specs `yolov8n-hybrid-groups` (x1) and `yolov8n-hybrid-groups-lr10` (x10), and the pilot
  config `gpu_t4_pilot10.yaml`. Specs without `optim:` keep the old groups. Checked on CPU with a synthetic dataset
  (48 images, no pretrained weights, 3 epochs): training and resuming work. There, the old groups opened the gates
  about twice as fast as the new ones with x10, so the new groups may open the gates more slowly on real data too;
  the pilot has to show it. CPU forward + backward, batch 4, 640 px: yolov8n 1397 ms, yolov8n-hybrid 1751 ms;
  backbone SS2D 108 ms, P3 SS2D 78 ms, the three GCBlocks 31 ms in total.
- 2026-12-13: 10-epoch pilot on VisDrone vehicles (`gpu_t4_pilot10.yaml`, one T4, seed 0, about 17 min per hybrid run).
  Validation mAP50-95 at epoch 10: yolov8n-hybrid 0.197, yolov8n-hybrid-groups 0.195, yolov8n-hybrid-groups-lr10
  0.196, yolov8n 0.196, so no difference beyond one-seed noise. Gates at epoch 10 (L9 SS2D, L15 SS2D, L15/L18/L21
  GCBlock): hybrid 0.013 / 0.017 / 0.030 / 0.011 / 0.004; groups x1 0.004 / 0.004 / 0.017 / 0.002 / 0.0001;
  groups x10 0.045 / 0.086 / 0.073 / 0.014 / 0.001. The x10 run is stable (training losses match the hybrid's).
  Results in Version 10 of the Kaggle notebook output and in `results/pilot_visdrone/` (local, not tracked).
- 2026-12-14: 100-epoch run of `yolov8n-hybrid-groups-lr10` on VisDrone (`gpu_t4.yaml`, MuSGD from `optimizer: auto`)
  failed. mAP50-95 was 0.192 at epoch 14, then the losses were NaN at epochs 15-16 and mAP stayed at 0. Stopped at
  epoch 18. The weights are finite, but the BatchNorm `running_var` of layer 12 (a neck block with no inserted module)
  is exactly 0 in the epoch-18 checkpoint, so activations grow about 30x per BN and reach 1e19 at P5 (finite in FP32,
  NaN in the FP16 validation). The SS2D rates grew large (dt_bias up to 6.8, A_log up to 2.7). The first bad step
  probably came from the x10 learning rate while it was still near its peak (the 10-epoch pilot had decayed by
  epoch 10); not proven. Checkpoints are in `runs/visdrone/yolov8n-hybrid-groups-lr10/` on Kaggle (epoch10.pt,
  epoch15.pt, last.pt). About 50 min of GPU time used.
- 2026-12-14: 100-epoch run of `yolov8n-hybrid-groups-lr3` (x3) on VisDrone vehicles (`gpu_t4.yaml`, one T4, seed 0).
  The Kaggle session was lost after epoch 27 (browser connection dropped overnight); resumed from `last.pt` in a new
  session. No NaN, all 100 epochs done. COCO AP 0.2176 (best) and 0.2163 (last), against 0.2213 for the first hybrid
  and 0.2206 for yolov8n: no gain. Gates at epoch 100 (L9 SS2D, L15 SS2D, L15/L18/L21 GCBlock): 0.168 / 0.280 / 0.175
  / 0.041 / 0.003 (first hybrid: 0.135 / 0.287 / 0.132 / 0.048 / 0.026). So the groups change where the gates end,
  but the accuracy does not follow. The yolo11n VisDrone run stopped early at epoch 95 (patience 30, best epoch 65).
  Results, curves of all VisDrone runs (including the failed x10 run) and weights are in Version 11 of the Kaggle
  notebook output; `report/tables/training_visdrone.tex` is new. Chapter 5 `sec:training_inserted` filled in.
- 2026-12-13: `dtvd.report` merged `<model>_coco.json` and `<model>_last_coco.json` into one row, and the last
  checkpoint overwrote the best. Last checkpoints now get their own row, `<model> (last)` (test added). The UA-DETRAC
  comparison table on Kaggle (Version 9) showed the last-checkpoint AP under the model name.
- 2026-12-14: why the hybrid gives no gain on VisDrone. Small-object recall is about 0.18 for every model (AR_small
  0.177-0.181) and per-class AP differs by at most about 0.01 in both directions, so one seed cannot show a difference
  and the limit looks like resolution. Gate switch-off test (`dtvd.eval.gates_off`, val, first hybrid's best.pt):
  all on 0.2213; off L9 SS2D 0.2129, L15 SS2D 0.2180, L15 GCBlock 0.2160, L18 GCBlock 0.2214, L21 GCBlock 0.2212,
  all off 0.2030. So the trained detector uses the backbone SS2D and the P3 blocks (switching all off costs 1.8 points),
  the P4/P5 GCBlocks do nothing, and the hybrid still only matches yolov8n: the rest of the network leans on the blocks
  instead of learning the same thing itself. Started on Kaggle (2026-12-14 evening): yolov8n-p2 and yolov8n-p2-hybrid
  (640 px, `cache: ram`), and yolov8n-hybrid-on-trained (blocks added to the trained yolov8n, only the blocks train,
  40 epochs `peft_finetune.yaml`). Three runs with `cache: ram` at once ran out of RAM and the kernel restarted; the
  P2 runs were resumed. The VisDrone scores so far are all on val (548 images), which is also used to pick best.pt.
- 2026-12-15: finished on Kaggle (one T4 each, seed 0, VisDrone vehicles, 640 px). yolov8n-p2 (100 epochs) and
  yolov8n-p2-hybrid (early stop at 98, best 68; resumed once after the machine ran out of RAM at epoch 80). Downloaded
  VisDrone test-dev and scored every model on it. COCO AP val / test-dev: yolov8n 0.2206 / 0.1821, yolo11n 0.2182 /
  0.1829, yolov8n-hybrid 0.2213 / 0.1879, -g001 0.2198 / 0.1864, -groups-lr3 0.2176 / 0.1885, yolov8n-p2 0.2294 /
  0.1864, yolov8n-p2-hybrid 0.2294 / 0.1873. Small-object recall on test-dev: 0.149 yolov8n, 0.148-0.150 hybrids,
  0.183 P2, 0.184 P2 hybrid. AP on large objects drops with P2 (0.384 -> 0.348 test-dev). Ultralytics GFLOPs at
  640 px: yolov8n 8.2, P2 12.4 (unfused); P2 12.2, P2 hybrid 13.6 (fused). Chapter 5 has the test-dev table and a P2
  section.
- 2026-12-15: `dtvd.eval.coco` passed 256 image paths per `predict` call, and Ultralytics takes a list as one batch,
  so P2 models ran out of GPU memory (and plain models used 11 GB). Now chunks of `batch` with `rect=False`;
  re-scoring yolov8n on test-dev gives AP 0.1820 against 0.1821, so earlier scores stay valid.
- 2026-12-15: blocks added to the trained yolov8n, only the blocks train (`yolov8n-hybrid-on-trained`, 15 epochs,
  `peft_finetune` with cache ram). First try: val mAP50-95 fell from 0.239 to 0.192 after epoch 1 (an earlier 40-epoch
  try logged NaN losses). A config that names AdamW keeps Ultralytics' bias warmup lr of 0.1, which we fixed
  (`warmup_bias_lr: 0.0`, with a test). Second try: val mAP50-95 0.239,
  0.239, 0.238, 0.238 for epochs 1-4 (yolov8n alone: about 0.235), then NaN losses again at epoch 5 and 0.222.
  Stopped. Cause not found yet; not in the report. Curves in `runs/excluded_results/visdrone/` (local).
- 2026-12-15: Kaggle quota used this week: about 28.5 of 30 h.
- 2026-12-15: Phase 3b step 1 on Kaggle (no training; one T4 session of 1 h 17 min, quota now about 29.8 of 30 h).
  VisDrone test-dev, models trained at 640 px, COCO AP at other input sizes (`dtvd.eval.sizes`), yolov8n /
  yolov8n-hybrid-core: 512 px 15.05 / 15.03, 640 18.20 / 18.69, 768 20.52 / 20.91, 896 21.89 / 22.38, 1024 22.69 /
  23.28, 1152 23.34 / 23.97, 1280 23.44 / 24.02; yolov8n also 18.90 at 672 and 19.49 at 704. With L18/L21 off the
  hybrid loses 0.1 on test-dev (18.69 against 18.79). yolov8n-p2 / -p2-hybrid: 640 px 18.64 / 18.73, 1024 px
  22.43 / 22.51 (small-object recall 0.266 / 0.263, the best of all, but AP on large objects 33.1 / 32.2).
  Batch-1 latency (`dtvd.eval.profile`, all in that session). T4 FP16 hardly depends on the size: yolov8n 7.6-8.4 ms up
  to 1152 px and 9.1 at 1280, hybrid-core 13.2-13.6, full hybrid 14.4-15.3, P2 9.6 / 10.3, P2 hybrid 17.1 / 17.2.
  4 CPU threads FP32 (Xeon 2.0 GHz): yolov8n 81.6 / 120.7 / 165.4 / 215.4 / 275.1 ms at 512-1024 px, 130.0 at 672 and
  140.1 at 704; hybrid-core 98.5 / 137.5 / 192.2 / 252.1 / 314.0 (+14-21 %); P2 161.4 / 399.2 and P2 hybrid
  202.9 / 475.9 at 640 / 1024 px. These CPU times are 14-18 % above `results/visdrone/profile*.csv` (other session).
  So on the GPU the hybrid is the most accurate model (+0.6 at 1152-1280 px, one seed), and on the CPU a slightly larger
  input for yolov8n beats the blocks for the same time. The P2 output also loses to a larger input: yolov8n at 768 px
  takes the same CPU time as P2 at 640 px (165 and 161 ms) and scores 20.5 against 18.6. The full hybrid took 14.4 ms in
  FP16 at 640 px here, against 12.0 ms in FP32 in the training session (yolov8n 7.6 and 8.1): to check in one session.
  Results in `results/visdrone_testdev/sizes/` and `speed/` (local only); report table `sizes_visdrone_testdev` and
  figure `sizes_visdrone_testdev.pdf`, new section `sec:sizes` in chapter 5. The P2 paragraph now uses the GFLOPs of
  `dtvd.eval.profile` like the other tables (Ultralytics' own count gave +1.4 GFLOPs for the blocks, ours +0.35).
- 2026-12-15: Phase 3b steps 2 and 3 are ready but **not started**: the weekly GPU quota of the first account is used up.
  They can be started from any Kaggle account, see `docs/CONTINUE.md`. Checked on free CPU sessions: the image counts
  match the earlier runs (VisDrone 6471 / 548 / 1610; UA-DETRAC 8232 training images, 1228 of them in the 10 held-out
  sequences, and 5625 test images), and the runner finished both steps on 8 real images per split (2 epochs) with all the
  expected files. Estimated GPU time: about 7 h for the seeds and 4 to 5 h for UA-DETRAC.
- 2026-12-15: `results/` is now committed. The runners score a model again when its checkpoint is newer than the score
  file (a clone already holds the old UA-DETRAC scores, which would have been kept), and `dtvd.thesis` no longer replaces
  a table by a "Pending" box when the source data is not on the machine. Tests added.
