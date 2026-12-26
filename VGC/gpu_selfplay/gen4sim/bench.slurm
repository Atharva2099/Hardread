#!/bin/bash
# bench.slurm <G> <RUN> <trace.jsonl>
set -euo pipefail
cd "$1/VGC/gpu_selfplay/gen4sim"; nvidia-smi -L; PYTHONUNBUFFERED=1 "$1/jaxenv/bin/python" bench.py "$3"; echo ALL_DONE