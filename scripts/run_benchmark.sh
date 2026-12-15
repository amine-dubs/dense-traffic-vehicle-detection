#!/usr/bin/env bash
# Train + evaluate a list of model specs on one dataset and build the comparison table.
#
#   scripts/run_benchmark.sh <data.yaml> <experiment.yaml> <model-spec> [<model-spec> ...]
#   scripts/run_benchmark.sh data/processed/visdrone/data.yaml configs/experiments/gpu_t4.yaml \
#       yolov8n yolov8n-eca yolov8n-gc yolov8n-linattn yolov8n-ssm yolov8n-hybrid yolo11n
#
# The script can be re-run in a new Kaggle/Colab session to continue where the last one stopped: finished
# models are skipped and a cut one (last.pt with epochs left) is resumed.
# Environment: IMGSZ (640), THREADS (CPU threads for edge-emulation profiling, 4), SEVERITIES ("1 3 5"),
# TAG (suffix for the runs/ and results/ folders, e.g. _1024 for runs at another input size),
# SEED (training seed instead of the config's; runs and results go to <ds>_seed<n>, which dtvd.thesis reads as seed n
# of <ds>), ACCURACY_ONLY (1: skip the speed and weather steps, which take hours).
set -euo pipefail
cd "$(dirname "$0")/.."
DATA=$1; EXP=$2; shift 2
DS=$(basename "$(dirname "$DATA")")${TAG:-}${SEED:+_seed$SEED}
IMGSZ=${IMGSZ:-640}; THREADS=${THREADS:-4}; SEVERITIES=${SEVERITIES:-"1 3 5"}
RUNS=runs/$DS; OUT=results/$DS; mkdir -p "$OUT"

W=()
for M in "$@"; do
    SPEC=configs/models/$M.yaml
    BEST=$RUNS/$M/weights/best.pt
    LAST=$RUNS/$M/weights/last.pt
    STATE=new
    if [ -f "$LAST" ]; then  # a cut run has a best.pt too, so ask the checkpoint whether epochs are left
        STATE=$(python -c 'import sys; from dtvd.train import unfinished; print("cut" if unfinished(sys.argv[1]) else "done")' "$LAST" | tail -n 1)
    elif [ -f "$BEST" ]; then
        STATE=done
    fi
    case $STATE in
        cut*) python -m dtvd.train --resume "$LAST" ;;
        new*) python -m dtvd.train --model "$SPEC" --data "$DATA" --exp "$EXP" --set name=$M project=$RUNS exist_ok=True ${SEED:+seed=$SEED} ;;
    esac
    # a score older than the checkpoint belongs to an earlier run (results/ is versioned)
    [ "$OUT/${M}_coco.json" -nt "$BEST" ] || python -m dtvd.eval.coco --model "$BEST" --data "$DATA" --imgsz $IMGSZ --out "$OUT/${M}_coco.json"
    W+=("$BEST")
done

if [ "${ACCURACY_ONLY:-0}" != 1 ]; then
python -m dtvd.eval.profile "${W[@]}" --imgsz $IMGSZ --out "$OUT/profile_gpu.csv" || true          # GPU if present
python -m dtvd.eval.profile "${W[@]}" --imgsz $IMGSZ --device cpu --threads $THREADS --out "$OUT/profile_cpu${THREADS}.csv"
python -m dtvd.eval.robustness --models "${W[@]}" --data "$DATA" --severities $SEVERITIES --imgsz $IMGSZ \
    --out "$OUT/robustness.csv"
fi
python -m dtvd.report --results "$OUT" --runs "$RUNS"
