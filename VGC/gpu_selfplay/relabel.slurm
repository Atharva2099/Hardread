#!/bin/bash
# relabel.slurm <G> <RUN> <name> <base> <pairs> <nets> <train args...>
set -euo pipefail
G=$1; RUN=$2; shift 2; S=$(mktemp -d /tmp/hardread_rate_XXXXXX); cp "$G/VGC/gpu_selfplay/gen4sim/"{jnet.py,belief.py,sets.npz} "$G/VGC/gpu_selfplay/rate.py" "$S/"
(cd "$S" && "$G/jaxenv/bin/python" rate.py "$G/runs/bc_full1/data" "$RUN/data" "$G/runs/sim_M_ctl500/net/net.npz"); rm -rf -- "$S"
exec bash "$G/VGC/gpu_selfplay/qwen4.slurm" "$G" "$RUN" "$RUN/data" "$@"