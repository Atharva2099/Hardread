#!/bin/bash
set -euo pipefail
source "$1/VGC/gpu_selfplay/jobenv.sh" "$1"; RUN=$2; RAW=$3; NG=$4; NT=$5; shift 5
[ -d "$RUN/data" ] || PYTHONPATH=$OP "$PY" "$L/VGC/gpu_selfplay/fp_replay.py" "$RAW" "$RUN/data" "${SLURM_CPUS_PER_TASK:-16}" $NG $NT
PYTHONPATH=$OP OMP_NUM_THREADS=4 "$PY" "$L/VGC/gpu_selfplay/net_bc.py" "$RUN/data" "$RUN" "$@"
O=""; for s in "$@"; do O="$O,tok:$RUN/${s%%:*}.pt"; done
PYTHONPATH=$OP "$PY" "$L/VGC/gpu_selfplay/play3.py" --run-id bench --ours "${O#,}" --opponents "MaxBasePowerPlayer,SimpleHeuristicsPlayer,ckpt:$G/runs/net_sp2/net/latest.pt:greedy" --pairs 100 --concurrency 16 --out-root "$RUN"
sed -i 's/^import play2$/import play3 as play2/' "$L/VGC/gpu_selfplay/arena.py"; IFS=, read -r -a W <<< "${O#,}"
PYTHONPATH=$OP "$PY" "$L/VGC/gpu_selfplay/arena.py" "$RUN" 200 12 100 "${W[@]}"
echo ALL_DONE