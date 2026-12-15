#!/usr/bin/env bash
# Phase 3b, steps 2 and 3 (PLAN.md), on a Kaggle T4 x2 session: one model per GPU, both at the same time.
#
#   scripts/run_phase3b.sh seeds      # yolov8n and yolov8n-hybrid on VisDrone with training seeds 1 and 2
#   scripts/run_phase3b.sh uadetrac   # both on UA-DETRAC, 10 of the 60 training sequences held out as val
#
# Needs data/processed/visdrone with train, val and test-dev, or data/processed/uadetrac_val (--val-every 6).
# Can be run again after a cut session: finished runs and scores are skipped, cut runs are resumed. With one GPU
# the two models run one after the other. Each model writes its output to logs/<step>_<model>.log.
# Environment: EXP (training config), SIZES (input sizes to score on VisDrone test-dev).
set -uo pipefail
cd "$(dirname "$0")/.."
STEP=${1:-}
EXP=${EXP:-configs/experiments/gpu_t4.yaml}
SIZES=${SIZES:-640 1024 1152 1280}
export ACCURACY_ONLY=1

keep() {  # keep <run folder> <results folder> <model>: the training curve and gate values, read by dtvd.thesis
    local RUN=$1 OUT=$2 M=$3
    if [ -f "$RUN/results.csv" ]; then mkdir -p "$OUT/curves" && cp "$RUN/results.csv" "$OUT/curves/$M.csv"; fi
    if [ -f "$RUN/gates.csv" ]; then mkdir -p "$OUT/gates" && cp "$RUN/gates.csv" "$OUT/gates/$M.csv"; fi
}

testdev() {  # testdev <run folder> <row name> <out.csv> <sizes> [gates to switch off]
    python -m dtvd.eval.sizes --model "$1/weights/best.pt" --name "$2" --data data/processed/visdrone/data.yaml \
        --split test --sizes $4 ${5:+--off $5} --out "$3"
}

seeds() {
    local M=$1 S RUN OUT
    for S in 1 2; do
        SEED=$S bash scripts/run_benchmark.sh data/processed/visdrone/data.yaml "$EXP" "$M"
        RUN=runs/visdrone_seed$S/$M OUT=results/visdrone_testdev_seed$S/sizes
        keep "$RUN" "results/visdrone_seed$S" "$M"
        case $M in
            *hybrid)  # also with the P4 and P5 GCBlocks off, the version compared in the speed tiers
                testdev "$RUN" "$M-core" "$OUT/$M-core.csv" "$SIZES" "L18.GCBlock#0 L21.GCBlock#0"
                testdev "$RUN" "$M" "$OUT/$M.csv" 640
                ;;
            *) testdev "$RUN" "$M" "$OUT/$M.csv" "$SIZES" ;;
        esac
    done
}

uadetrac() {  # best.pt is picked on the held-out training sequences, then scored on the official test sequences
    local M=$1 K OUT
    bash scripts/run_benchmark.sh data/processed/uadetrac_val/data.yaml "$EXP" "$M"
    for K in best last; do
        OUT=results/uadetrac/$M
        [ $K = last ] && OUT=${OUT}_last
        [ "${OUT}_coco.json" -nt "runs/uadetrac_val/$M/weights/$K.pt" ] || python -m dtvd.eval.coco --model "runs/uadetrac_val/$M/weights/$K.pt" \
            --data data/processed/uadetrac_val/data.yaml --split test --out "${OUT}_coco.json"
    done
    keep "runs/uadetrac_val/$M" results/uadetrac "$M"
    python -m dtvd.report --results results/uadetrac --runs runs/uadetrac_val
}

case $STEP in
    seeds | uadetrac) ;;
    *) sed -n '2,11p' "$0"; exit 1 ;;
esac
mkdir -p logs
GPUS=$(nvidia-smi -L 2>/dev/null | wc -l)
G=0
for M in yolov8n yolov8n-hybrid; do
    LOG=logs/${STEP}_$M.log
    if [ "$GPUS" -ge 2 ]; then
        (export CUDA_VISIBLE_DEVICES=$G; "$STEP" "$M" > "$LOG" 2>&1) &
        G=$((G + 1))
    else
        "$STEP" "$M" > "$LOG" 2>&1
    fi
done
wait
echo "$STEP: done. Logs in logs/"
