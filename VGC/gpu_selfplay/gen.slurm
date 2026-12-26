#!/bin/bash
set -euo pipefail
source "$1/VGC/gpu_selfplay/jobenv.sh" "$1"; RUN=$2; shift 2
PYTHONPATH=$OP "$PY" "$L/VGC/gpu_selfplay/fp_selfgen.py" "$RUN" "$@"
echo ALL_DONE