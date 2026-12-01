#!/usr/bin/env bash
# End-to-end CPU smoke test (~10-15 min on 4 cores): download VisDrone-val, convert, make a tiny
# train/val subset, train baseline + hybrid (+LoRA), evaluate, profile, export INT8, robustness.
# Numbers are NOT meaningful (96 training images, 2 epochs) - this only proves the pipeline works.
set -euo pipefail
cd "$(dirname "$0")/.."
DATA=data/processed/visdrone-tiny/data.yaml
OUT=results/smoke

python -m dtvd.data.download weights
python -m dtvd.data.download visdrone --out data/raw/visdrone --splits val
python -m dtvd.data.convert visdrone --src data/raw/visdrone --out data/processed/visdrone
python -m dtvd.data.subset --data data/processed/visdrone/data.yaml --out data/processed/visdrone-tiny \
    --source-split val --train 96 --val 48

for M in yolov8n yolov8n-hybrid yolov8n-hybrid-lora; do
    python -m dtvd.train --model configs/models/$M.yaml --data $DATA --exp configs/experiments/cpu_smoke.yaml \
        --set name=$M exist_ok=True project=runs/smoke
    python -m dtvd.eval.coco --model runs/smoke/$M/weights/best.pt --data $DATA --imgsz 320 --out $OUT/${M}_coco.json
done

python -m dtvd.eval.profile runs/smoke/*/weights/best.pt --imgsz 640 --threads 4 --runs 20 --out $OUT/profile_cpu4.csv
python -m dtvd.export --weights runs/smoke/yolov8n-hybrid/weights/best.pt --imgsz 320 --int8 \
    --calib-data $DATA --calib-n 32 --eval --out $OUT/export_int8.json
python -m dtvd.eval.robustness --models runs/smoke/yolov8n/weights/best.pt runs/smoke/yolov8n-hybrid/weights/best.pt \
    --data $DATA --corruptions rain fog night --severities 1 3 5 --imgsz 320 \
    --preview $OUT/corruptions.jpg --out $OUT/robustness.csv
python -m dtvd.report --results $OUT --runs runs/smoke
echo "smoke test OK -> $OUT"
