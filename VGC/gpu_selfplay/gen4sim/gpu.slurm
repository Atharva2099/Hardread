#!/bin/bash
# gpu.slurm <G> <RUN> <cmd...>   ("RUN/" and "PREP/" expand)
set -euo pipefail
G=$1; RUN=$2; shift 2; L=$(mktemp -d /tmp/hardread_gpu_XXXXXX); trap 'rm -rf -- "$L"' EXIT; cp -r "$G/VGC/gpu_selfplay/gen4sim" "$L/sim"; cd "$L/sim"; export PYTHONUNBUFFERED=1
IFS=';' read -ra C <<< "$*"; for c in "${C[@]}"; do c=${c//PREP\//$G/runs/sim_prep1/}; c=${c//RUN\//$RUN/}; echo "+ $c"; "$G/jaxenv/bin/python" sp.py $c; done; echo ALL_DONE
