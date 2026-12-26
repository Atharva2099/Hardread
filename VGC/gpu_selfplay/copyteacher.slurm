#!/bin/bash
# copyteacher.slurm <G> <RUN> <teacher.npz> <name> <base> <pairs> <nets> <train args...>  (HR_SEED must be set)
# Same positions as every other arm: rate them with <teacher.npz>, raise the ratings to the RL policy's sharpness, then train and test qwen.
set -euo pipefail
: "${HR_SEED:?}"
G=$1; RUN=$2; T=$3; shift 3; S=$(mktemp -d /tmp/hardread_rate_XXXXXX); cp "$G/VGC/gpu_selfplay/gen4sim/"{jnet.py,belief.py,sets.npz} "$G/VGC/gpu_selfplay/rate.py" "$S/"
(cd "$S" && "$G/jaxenv/bin/python" rate.py "$G/runs/bc_full1/data" "$RUN/raw" "$T"); rm -rf -- "$S"
"$G/env2/bin/python" "$G/VGC/gpu_selfplay/sharpen.py" "$RUN/raw" "$RUN/data" "$G/runs/qw5_06b_relabel/data"
exec bash "$G/VGC/gpu_selfplay/qwen4s.slurm" "$G" "$RUN" "$RUN/data" "$@"