#!/bin/bash
set -euo pipefail
source "$1/VGC/gpu_selfplay/jobenv.sh" "$1"; RUN=$2; shift 2
sed -i 's/^import play2$/import play3 as play2/' "$L/VGC/gpu_selfplay/arena.py"; PYTHONPATH=$OP "$PY" "$L/VGC/gpu_selfplay/arena.py" "$RUN" "$@"
echo ALL_DONE