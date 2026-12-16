# Experimental plan

This plan maps the expected contributions of the PFE onto concrete, reproducible experiments. Every
experiment is one or more commands from the README. Results go to `results/<dataset>/` and are merged
by `python -m dtvd.report`.

**Protocol (all experiments)**

* Input 640×640, seed 0, `deterministic: true`, COCO-pretrained initialisation unless stated.
* Accuracy: COCO AP@[.5:.95] with up to 100 detections per image and class (COCO default). AP@500, AP50, AP75 and
  AP_S/M/L with up to 500, for dense scenes.
  Also per-class AP and AP per occlusion level (none, partial, heavy).
* Efficiency: params, GFLOPs (operator-level FlopCounter), latency/FPS at batch 1 (GPU FP32/FP16;
  CPU 4 threads FP32; ONNX Runtime FP32/INT8), peak memory, model size.
* Report mean ± std over 3 seeds for the final table once GPU time allows (`SEED=1 scripts/run_benchmark.sh ...`,
  table `seeds_<ds>`). Use 1 seed for ablations.

## Main datasets

| Role | Dataset | Classes | Notes |
|---|---|---|---|
| main benchmark | VisDrone2019-DET | `vehicles` (7) and `all` (10, for SOTA comparison) | small objects, extreme density |
| main benchmark | UA-DETRAC | `all` (car, bus, van, others) | CCTV view, occlusion ratios, weather tags |
| robustness | BDD100K | `vehicles` (5) | real rainy, foggy, snowy and night subsets |
| generalisation | AI City (CityFlow / FishEye8K) | `single` | cross-domain test only |

## E1: Baselines (contribution i)
YOLOv8n, YOLO11n, YOLO11s and RT-DETR-L on VisDrone and UA-DETRAC.
→ Table 1: AP / AP50 / AP_S / params / GFLOPs / FPS (GPU and CPU-4).

## E2: Hybrid ablation (contributions i, ii)
| Exp | Spec | Question |
|---|---|---|
| E2a | `yolov8n-eca`, `yolov8n-gc` | Does channel / context recalibration help dense scenes? |
| E2b | `yolov8n-linattn` | Efficient attention vs ... |
| E2c | `yolov8n-ssm` | ... selective SSM for global context at equal cost? |
| E2d | `yolov8n-hybrid` | Are the mechanisms complementary? |
| E2e | vary `directions` (1/2/4), `d_state` (8/16/32), insertion point (backbone_end / p3 / all) | design sensitivity |
| E2f | `yolov8n-p2-hybrid` | stride-4 head for tiny vehicles: AP_S gain vs FLOPs |
| E2g | `yolo11n-hybrid` | Does it transfer to a newer base detector? |
| E2h | `yolov8n-hybrid-groups`, `yolov8n-hybrid-groups-lr3`, `yolov8n-hybrid-groups-lr10` | Do the inserted blocks learn more with optimizer settings of their own (no weight decay and no Muon on gates and SSM rates, ×10 learning rate)? Pilot first with `gpu_t4_pilot10.yaml` |

→ Table 2 (ablation), and Figure 1: accuracy vs. GFLOPs and accuracy vs. CPU latency (Pareto front).

## E3: Parameter-efficient fine-tuning
Full fine-tuning vs `freeze_backbone` vs LoRA (rank 4/8/16, `layers: neck|all`, `train_head: last|true`).
→ Table 3: AP vs trainable % vs GPU-hours to converge. Shows the method fits free-GPU budgets.

## E4: Quantization and deployment
For the best baseline and the proposed model, compare:

* PyTorch FP32 against ONNX FP32 (sanity check: same AP).
* ONNX INT8 with mixed precision (SSM blocks kept in FP32) against full INT8.
* FP16 on GPU.

→ Table 4: AP drop, model size, latency on CPU-4 threads and GPU.

## E5: Robustness
`dtvd.eval.robustness` with rain, fog and night at severities 1–5, plus motion blur, noise and JPEG as extras.
Add the real BDD100K and UA-DETRAC subsets.
→ Table 5: clean AP, mPC, rPC, and per-condition AP. Figure 2: AP vs severity curves, with example corruption grids (`--preview`).

## E6: Occlusion and scale analysis
From the `dtvd.eval.coco` breakdown: AP per occlusion level (VisDrone 0/1/2; UA-DETRAC overlap ratio
bins ≤0 / ≤0.5 / >0.5), and AP_S/M/L. This checks the central claim that global context helps
occluded and small vehicles. Add qualitative examples of dense scenes.

## E7: Cross-dataset generalisation (optional)
Train with `--classes single` on VisDrone or UA-DETRAC and test on the others and on AI City.

## E8: Model tiers (light / normal / ultra)
One model per kind of hardware: mini PC (4-core CPU, INT8), ordinary PC (CPU only) and PC with an NVIDIA GPU (FP16).
The candidates come from two settings, model size (yolov8n and yolov8s, plain or with the hybrid blocks) and input
size (512-1280 px). Each candidate is scored on VisDrone test-dev at each size (`dtvd.eval.sizes`) and timed at the
same sizes (`dtvd.eval.profile`). A tier's model is the most accurate candidate that meets the tier's speed target,
and the hybrid wins a tier if it beats the plain model there by more than the spread between seeds.
→ Table 6: per tier, the plain and the hybrid pick with AP, latency and FPS. Figure 1 gets one curve per model (AP
against latency as the input size grows). The curves of the models trained at 640 px are in chapter 5 (`sec:sizes`,
table `sizes_visdrone_testdev`).

## GPU budget (Kaggle: 30 h/week)

The per-epoch cost should be measured during the first run (the training logs give it). Rough planning numbers for a nano
model at 640 px on a T4 are minutes per epoch on VisDrone-train (6.5k images). Hybrids cost somewhat
more (see the CPU latency ratio in `results/*/profile*.csv`). Budget accordingly:

1. Run E1 and E2d on VisDrone first. This gives the headline result.
2. Run the remaining E2 ablations with a shorter schedule (e.g. 50 epochs) or with E3's LoRA schedule.
3. Run E1 and E2d on UA-DETRAC.
4. Run E4 and E5 (inference only). These are fine on CPU or Kaggle CPU sessions.

## Suggested timeline

| Weeks | Work |
|---|---|
| 1–2 | Literature review (YOLO family, RT-DETR, Mamba/VMamba/Mamba-YOLO, EfficientViT, GCNet/ECA, LoRA, PTQ). Data download and conversion. Smoke test. |
| 3–5 | E1 baselines, E2d hybrid on VisDrone (Kaggle) |
| 6–8 | E2 ablations, E3 PEFT |
| 9–10 | UA-DETRAC runs, E4 quantization, E5 robustness, E6 analysis |
| 11–12 | Prototype demo (video inference), thesis writing, presentation |

## Thesis tables checklist
- [ ] Dataset statistics (from `stats.json`)
- [ ] T1 baselines · [ ] T2 ablation · [ ] T3 PEFT · [ ] T4 quantization · [ ] T5 robustness · [ ] T6 tiers
- [ ] F1 Pareto plots · [ ] F2 robustness curves · [ ] F3 qualitative dense / occluded examples
