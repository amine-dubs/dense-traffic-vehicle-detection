# Continue the project from here

State on 16 December 2026, 16:45. Read this first, then `docs/PROJECT.md` (official brief), `docs/DEVELOPMENT.md` (setup, rules,
pitfalls) and `PLAN.md` (task list, decisions, log of every run).

## Where we are
- The package, the tests, the prototype and the report skeleton work. Chapter 5 of the report is written for the runs so far.
- Trained on VisDrone (vehicle classes, 640 px, seed 0): yolov8n, yolo11n, the hybrid and three variants, and the P2 models.
  Trained on UA-DETRAC: yolov8n and the hybrid, but with the test set used to pick the checkpoint, so it has to be redone.
- All scores, curves and timings are in `results/`. The numbers behind each conclusion are in the log of `PLAN.md`.

What we found:
- On VisDrone val the hybrid matches yolov8n (AP 0.2213 against 0.2206). On test-dev it is 0.4 to 0.6 points higher
  depending on the variant, with one seed per model.
- On the T4 the hybrid stays 0.4 to 0.6 points ahead from 640 px up (24.0 against 23.4 at 1280 px), and it is slower
  (about 13 ms against 8 to 9 ms per image). On 4 CPU threads, yolov8n at a slightly larger input beats it for the same time.
- So the hybrid can only win the GPU ("Ultra") tier, and only if the gain is larger than the spread between seeds and a
  larger plain model (yolov8s) is not better at the same time per image. That comparison is not done yet.

Review of 15 December 2026 (details in the log of `PLAN.md`):
- The direction is right: a fair benchmark and a trade-off study are the contributions of the brief, whatever the hybrid
  scores. The VisDrone results stand. The old UA-DETRAC scores in `results/uadetrac/` must not be used
  (`dataset_stats.json` there is new, from the corrected converter).
- The UA-DETRAC converter had two label errors, now fixed. Convert the data again before any training (the notebook does).
- Order of the next runs: (1) seeds, (2) UA-DETRAC, (3) the four single-mechanism models `yolov8n-eca`, `-gc`, `-linattn`
  and `-ssm` on VisDrone (contribution 1 needs them; about 8 GPU hours), (4) yolov8s against the hybrid on GPU and CPU,
  (5) INT8, LoRA and real weather. All these steps are choices in the first cell of `notebooks/run_phase3b.ipynb`.
- Chapter 2 (state of the art) and chapter 4 (method, with the architecture figure and the algorithm) are written. Both
  authors should read the cited papers before the defense.

## Jobs that were running on 16 December (collect these first)
1. **Seed 1 on Colab** (VisDrone, yolov8n then yolov8n-hybrid, then the test-dev scores at several input sizes). At 16:34
   yolov8n was at epoch 44 of 100; everything should be done around 21:45. The files are on the Colab machine only and
   **disappear with the session**: `/content/dtvd/results/visdrone_seed1/`, `/content/dtvd/results/visdrone_testdev_seed1/`
   and the curves and weights in `/content/dtvd/runs/visdrone_seed1/`. If they are lost, the `seeds` step below trains
   seed 1 again. Seed 2 comes after seed 1 in the same chain and will probably not finish.
2. **INT8 on a Kaggle CPU session** (notebook `deploy-cpu`, Version 2; from `notebooks/deploy_cpu.ipynb`). Expected in its
   output: `results/visdrone_testdev/export_int8.json`, `results/visdrone_testdev/figures/examples_visdrone.jpg` and the
   `.json` next to it. Version 1 failed (fixed); check the log of Version 2 before using it.
3. **Counting error of the prototype: not started.** It needs the raw UA-DETRAC videos and the trained weights, no GPU,
   and takes roughly one hour per model on 4 CPU threads:
   `python -m dtvd.app.count_eval --model <best.pt> --src <raw UA-DETRAC> --step 2 --out results/uadetrac_counting/<model>.csv`

After copying the files into `results/`, run `python -m dtvd.thesis`. Chapter 6 still inputs `quantization_visdrone`; the
table of the INT8 job is `quantization_visdrone_testdev`. The last paragraph of chapter 2 says that the main comparison is
repeated with several seeds: keep it only when the seed results are in.

## Next: the two training jobs of Phase 3b (steps 2 and 3)
**On Kaggle they have not been started** (the GPU quota comes back on 19 December, 01:00). They need a Kaggle account with a verified phone number (for the GPU and Internet access)
and about 12 of its 30 weekly GPU hours. Any account works: the notebook clones this public repository.

1. On Kaggle: new notebook, File > Import Notebook > Link, with
   `https://raw.githubusercontent.com/amine-dubs/dense-traffic-vehicle-detection/main/notebooks/run_phase3b.ipynb`
2. Session options: Accelerator **GPU T4 x2**, Internet **on**.
3. First code cell: `STEP = "seeds"` (about 7 h) or `STEP = "uadetrac"` (4 to 5 h). For `uadetrac`, also add the Kaggle
   dataset `bratjay/ua-detrac-orig` as input. Use one notebook per step; importing again resets `STEP` to `"seeds"`.
4. Save Version > Save & Run All (Commit). The run goes on without a browser.
5. After 30 to 40 minutes, read the Logs of that version. The image counts must be 6471 / 548 / 1610 for VisDrone, or 8232
   (train + val) and 5625 (test) for UA-DETRAC; the notebook stops if they are not. Then one line every 10 minutes gives
   the epochs done and the use of both GPUs. The epochs must grow.

Both steps were tested on Kaggle CPU sessions with 8 real images per split. The runner ends with `exit 0` even if one
model failed, so check `logs/*.log` and the result files listed below.

## When the runs are done
1. Copy `dtvd/results/` from the output of each version into `results/` (or use the text block at the end of the log).
   Expected for `seeds`: `results/visdrone_seed{1,2}/` and `results/visdrone_testdev_seed{1,2}/sizes/`, both models.
   Expected for `uadetrac`: `results/uadetrac_val/` and new `results/uadetrac/*_coco.json` (best and last checkpoint),
   which replace the old ones; git keeps those.
2. Keep the weights (`dtvd/runs/*/*/weights/best.pt`) in the Kaggle output. They are never committed.
3. `python -m dtvd.thesis` rebuilds the tables and figures. `tables/seeds_visdrone_testdev.tex` is new: mean, standard
   deviation and gain over yolov8n with the same seed.
4. Apply the rule: the hybrid wins only if its gain is larger than the spread between seeds. Report the answer either way.
5. Update `report/chapters/05_experiments.tex`: the "seed 0" and one-seed remarks, the UA-DETRAC paragraphs and the gate
   values, `sec:sizes`, and the limits at the end. Add the `seeds` table with `\gentable`.
6. Tick steps 2 and 3 in `PLAN.md`, add a log entry with the numbers, then go on with steps 4 and 5 of Phase 3b.

## After that
Phase 3b steps 4 and 5 (yolov8s, 1024 px, INT8, tier table), then Phase 4 (quantization, robustness on real weather,
occlusion) and the open chapters of the report. `grep -rn "todo{" report/chapters` lists what is still to write.
The supervisor has not yet confirmed decisions D1 to D7 (see `PLAN.md`).

## What is not in the repository
- **Trained weights** of the runs so far: in the output of the private Kaggle notebook `train-kaggle-colab` of
  aminebellatreche (Versions 9 to 12; ask for access). Steps 2 to 4 do not need them: they start from the COCO weights.
  Timing, INT8, robustness and the demo video do.
- **Datasets**: `python -m dtvd.data.download visdrone`, and the Kaggle dataset above for UA-DETRAC.
- **Pitch files**: shared privately between the authors.

## Kaggle notes
- Test setup and data cells in a CPU session first: it uses no GPU hours.
- Keep datasets under `/kaggle/temp`. Saving a 6 GB output failed twice.
- An interactive session can be lost when the browser disconnects. Use Save & Run All for long runs. A cut run continues:
  add the output of that version as an input and run the notebook again.
- Two trainings with `cache: ram` at the same time is the limit; a third one gets killed without an error message.
- The exact quota and its reset time are in Session options. Stop a session from the three-dot menu next to its status.
