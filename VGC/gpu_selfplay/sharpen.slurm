#!/bin/bash
# sharpen.slurm <G> <RUN> <name> <base> <pairs> <nets> <train args...>
set -euo pipefail
G=$1; RUN=$2; shift 2
[ -d "$RUN/data" ] || "$G/env2/bin/python" "$G/VGC/gpu_selfplay/sharpen.py" "$G/runs/bc_full1/data" "$RUN/data" "$G/runs/qw5_06b_relabel/data"
exec bash "$G/VGC/gpu_selfplay/qwen4.slurm" "$G" "$RUN" "$RUN/data" "$@"