#!/usr/bin/env bash
# The training runs of Phase 3b (PLAN.md) on a Kaggle T4 x2 session: one model per GPU, two at the same time.
#
#   scripts/run_phase3b.sh seeds      # yolov8n and yolov8n-hybrid on VisDrone with training seeds 1 and 2
#   scripts/run_phase3b.sh uadetrac   # both on UA-DETRAC, 10 of the 60 training sequences held out as val
#   scripts/run_phase3b.sh ablations  # yolov8n with one kind of block on VisDrone: eca, gc, linattn, ssm (seed 0)
#   scripts/run_phase3b.sh peft       # the hybrid with LoRA and with a frozen backbone on VisDrone (seed 0)
#   scripts/run_phase3b.sh yolov8s    # yolov8s and yolov8s-hybrid-core on VisDrone (seed 0), then all tier models timed
#
# Needs data/processed/visdrone with train, val and test-dev, or data/processed/uadetrac_val (--val-every 6).
# Can be run again after a cut session: finished runs and scores are skipped, cut runs are resumed. With one GPU
# the models run one after the other. Each model writes its output to logs/<step>_<model>.log.
# Environment: EXP (training config), SIZES (input sizes to score on VisDrone test-dev), SPEED_SIZES (input sizes to
# time), SEEDS (for seeds: "1 2").
set -uo pipefail
cd "$(dirname "$0")/.."
STEP=${1:-}
EXP=${EXP:-configs/experiments/gpu_t4.yaml}
SIZES=${SIZES:-640 1024 1152 1280}
SPEED_SIZES=${SPEED_SIZES:-512 640 768 896 1024 1152 1280}
SEEDS=${SEEDS:-1 2}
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
    for S in $SEEDS; do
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

on_visdrone() {  # seed 0, so the scores go next to those of the earlier models
    local M=$1 RUN=runs/visdrone/$1 OUT=results/visdrone_testdev
    bash scripts/run_benchmark.sh data/processed/visdrone/data.yaml "$EXP" "$M"
    keep "$RUN" results/visdrone "$M"
    [ "$OUT/${M}_coco.json" -nt "$RUN/weights/best.pt" ] || python -m dtvd.eval.coco --model "$RUN/weights/best.pt" \
        --data data/processed/visdrone/data.yaml --split test --out "$OUT/${M}_coco.json"
    testdev "$RUN" "$M" "$OUT/sizes/$M.csv" "$SIZES"
}

speed() {  # batch-1 latency; times of different sessions differ by 10 to 20 %, so every model compared is timed here
    local S M="" N OUT=results/visdrone_testdev/speed
    for N in yolov8n yolov8n-hybrid yolov8n-hybrid-core yolov8s yolov8s-hybrid-core; do M+=" configs/models/$N.yaml"; done
    for S in $SPEED_SIZES; do
        if [ "$GPUS" -ge 1 ]; then
            [ "$S" != 640 ] || python -m dtvd.eval.profile $M --imgsz $S --out $OUT/t4fp32_$S.csv
            python -m dtvd.eval.profile $M --imgsz $S --half --out $OUT/t4fp16_$S.csv
        fi
        python -m dtvd.eval.profile $M --imgsz $S --device cpu --threads 4 --runs 20 --out $OUT/cpu4_$S.csv
    done
}

JOB=$STEP
case $STEP in  # the models of each GPU
    seeds | uadetrac) LANES=("yolov8n" "yolov8n-hybrid") ;;
    ablations) JOB=on_visdrone LANES=("yolov8n-eca yolov8n-gc" "yolov8n-linattn yolov8n-ssm") ;;
    peft) JOB=on_visdrone LANES=("yolov8n-hybrid-lora" "yolov8n-hybrid-freeze") ;;
    yolov8s) JOB=on_visdrone LANES=("yolov8s" "yolov8s-hybrid-core") ;;
    *) sed -n '2,14p' "$0"; exit 1 ;;
esac
lane() { local M; for M in $1; do "$JOB" "$M" > "logs/${STEP}_$M.log" 2>&1; done; }

mkdir -p logs
GPUS=$(nvidia-smi -L 2>/dev/null | wc -l)
for G in 0 1; do
    if [ "$GPUS" -ge 2 ]; then
        (export CUDA_VISIBLE_DEVICES=$G; lane "${LANES[$G]}") &
    else
        lane "${LANES[$G]}"
    fi
done
wait
if [ "$STEP" = uadetrac ]; then  # AP for the test images of each weather
    python -m dtvd.eval.robustness --models runs/uadetrac_val/{yolov8n,yolov8n-hybrid}/weights/best.pt \
        --data data/processed/uadetrac_val/data.yaml --split test --corruptions --out results/uadetrac/robustness.csv \
        > logs/uadetrac_weather.log 2>&1
fi
[ "$STEP" != yolov8s ] || speed > logs/yolov8s_speed.log 2>&1
[ $JOB != on_visdrone ] || python -m dtvd.report --results results/visdrone_testdev --runs runs/visdrone
echo "$STEP: done. Logs in logs/"
