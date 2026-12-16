# Continue the project from here

State on 16 December 2026, end of the day. Read this first, then `docs/PROJECT.md` (official brief), `docs/DEVELOPMENT.md` (setup, rules,
pitfalls) and `PLAN.md` (task list, decisions, log of every run).

## Where we are
- The package, the tests and the prototype work. Every chapter of the report is written for the results we have.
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
- Both authors should read the report and the cited papers before the defense.

## Results to collect (CPU jobs of 16 December, on Kaggle)
1. **INT8** (notebook `deploy-cpu`, newest version; from `notebooks/deploy_cpu.ipynb`). Output:
   `results/visdrone/calibration/*.json`, `results/visdrone_testdev/export_int8.json` and
   `results/visdrone_testdev/figures/examples_visdrone.jpg`. The scores of Version 2 used 8-bit weights, which overflow on
   that processor; they are kept in `export_int8_8bit_weights.json` for comparison. Version 3 failed and has no scores.
2. **Counting error and demo of the prototype** (notebook `uadetrac-cpu`, Version 1; from `notebooks/count_cpu.ipynb`).
   Output: `results/uadetrac_counting/<model>.csv` and the demo files next to them. `dtvd.thesis` makes the table
   `counting_uadetrac`.

After copying the files into `results/`, run `python -m dtvd.thesis` and fill the open places of chapter 6.

Seed 1 was started on Colab on 16 December and was lost at about epoch 50 when Colab closed the machine. Nothing of it can be
used: run `seeds` below. Free Colab is too unreliable for runs of several hours.

## Next: the training runs, in this order
Every run is one Kaggle session with the same notebook. Only the word in the first code cell changes.

| Order | `STEP` | What it trains | Time (estimate) | Fills |
|---|---|---|---|---|
| 1 | `seeds` | yolov8n and the hybrid with seeds 1 and 2 | 7 h | is the gain real? (chapter 5, conclusion, abstracts) |
| 2 | `uadetrac` | both models on UA-DETRAC, corrected labels | 4 to 5 h | second dataset (chapter 5) |
| 3 | `ablations` | yolov8n with one kind of block: ECA, GC, linear attention, SS2D | 4 to 5 h | ablation section |
| 4 | `yolov8s` | the plain larger model, and with blocks | 7 h | is a larger plain model better on the GPU? |
| 5 | `peft` | the hybrid with LoRA and with a frozen backbone | 3 h | fine-tuning section |

Kaggle gives 30 GPU hours a week per account, so this is about one week. You need an account with a verified phone number
(for the GPU and Internet access). Any account works: the notebook clones this public repository.

1. On Kaggle: new notebook, File > Import Notebook > Link, with
   `https://raw.githubusercontent.com/amine-dubs/dense-traffic-vehicle-detection/main/notebooks/run_phase3b.ipynb`
2. Session options: Accelerator **GPU T4 x2**, Internet **on**.
3. First code cell: set `STEP`. For `uadetrac`, also add the Kaggle dataset `bratjay/ua-detrac-orig` as input. Use one
   notebook per step; importing again resets `STEP` to `"seeds"`.
4. Save Version > Save & Run All (Commit). The run goes on without a browser.
5. After 30 to 40 minutes, read the Logs of that version. The image counts must be 6471 / 548 / 1610 for VisDrone, or 8232
   (train + val) and 5625 (test) for UA-DETRAC; the notebook stops if they are not. Then one line every 10 minutes gives
   the epochs done and the use of both GPUs. The epochs must grow.

`seeds` and `uadetrac` were tested on Kaggle CPU sessions with 8 real images per split, and the two models of `peft` with a
short training on made-up images. The runner ends with `exit 0` even if one model failed, so check `logs/*.log` and the
result files.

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

## What is still open in the report
`grep -rn "todo{" report` lists every place. On 16 December these were left:
- Title page: the jury. Acknowledgements.
- Chapter 5: UA-DETRAC and real weather (run 2, which also writes `results/uadetrac/robustness_summary.csv` with the AP for
  sunny, cloudy, rainy and night images; table `robustness_uadetrac`), ablations (run 3), fine-tuning (run 5). UA-DETRAC
  has no fog; BDD100K has some foggy images.
- Chapter 6: see "Results to collect" above.
- Chapter 2, last paragraph: it says that the main comparison is repeated with several seeds. Keep it only when run 1 is in.
- After run 1, update the sentences about one training run per model: abstracts, chapter 5 (comparison, input size, limits)
  and chapter 8.
- Chapter 7: the prices, growth and salaries are assumptions. The preference margin in tenders, the rule on Internet
  connections and the licences must be checked by the incubator's legal adviser.

The supervisor has not yet confirmed decisions D1 to D7 (see `PLAN.md`).

## What is not in the repository
- **Trained weights** of the runs so far: in the output of the private Kaggle notebook `train-kaggle-colab` of
  aminebellatreche (Versions 9 to 12; ask for access). The training runs do not need them: they start from the COCO weights.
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
