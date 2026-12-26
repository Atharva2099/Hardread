#!/bin/bash
# (HR_SEED must be set) qwen4s.slurm <G> <RUN> <data> <name> <base> <pairs> <nets> <train args...>
set -euo pipefail
: "${HR_SEED:?}"
source "$1/VGC/gpu_selfplay/jobenv.sh" "$1"; RUN=$2; DATA=$3; NAME=$4; BASE=$5; PAIRS=$6; NETS=$7; shift 7
PYTHONPATH=$OP OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=true RAYON_NUM_THREADS=8 "$PY" "$L/VGC/gpu_selfplay/train_qw4s.py" "$DATA" "$RUN" "$NAME" "$BASE" "$@"
export HR_SHORT=$NAME=$BASE; sed -e 's/^  stall_timeout_s: 60 /  stall_timeout_s: 180 /' -e 's/^  game_timeout_s: 300 /  game_timeout_s: 1800 /' "$L/VGC/benchmarks/smogon_bench/configs/v1.yaml" > "$RUN/config.yaml"
PYTHONPATH=$OP "$PY" "$L/VGC/gpu_selfplay/play4.py" --config "$RUN/config.yaml" --run-id bench --ours "$NAME:short" --opponents "$NETS" --pairs $PAIRS --concurrency 16 --out-root "$RUN"
sed -i 's/^import play2$/import play4 as play2/' "$L/VGC/gpu_selfplay/arena.py"; PYTHONPATH=$OP "$PY" "$L/VGC/gpu_selfplay/arena.py" "$RUN" $((PAIRS * 2)) 16 100 "$NAME:short"
echo ALL_DONE