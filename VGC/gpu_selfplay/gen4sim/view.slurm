#!/bin/bash
# view.slurm <G> <RUN> <games> <seed>   net's view: simulator vs real poke-env
set -euo pipefail
G=$1; RUN=$2; L=$(mktemp -d /tmp/hardread_view_XXXXXX); trap 'rm -rf -- "$L"' EXIT
cp -r "$G/VGC/benchmarks/smogon_bench/.showdown" "$L/sd"; cp -r "$G/VGC" "$L/VGC"; cp -r "$G/VGC/gpu_selfplay/gen4sim" "$L/sim"; cp "$G/VGC/gpu_selfplay/tokens.py" "$L/VGC/tokens.py"; export PATH="$G/node/bin:$PATH" OMP_NUM_THREADS=1; (cd "$L/sd" && node build >/dev/null 2>&1)
PP="$L/VGC:$L/VGC/src:$L/VGC/gpu_selfplay/knowledge"; PYTHONPATH=$PP "$G/env2/bin/python" "$L/sim/obs_tables.py" "$L/sim/gen4.json" "$L/sim/obs_tables.json"; cp "$L/sim/obs_tables.json" "$RUN/"
N=$(( SLURM_CPUS_PER_TASK - 2 )); for k in $(seq 1 $N); do (node "$L/sim/trace.js" "$L/sd" "$L/t$k.jsonl" $(( $3 / N )) $(( $4 + k )) "$L/v$k.jsonl" > "$L/log$k"; PYTHONPATH=$PP "$G/env2/bin/python" "$L/sim/views.py" "$L/v$k.jsonl" "$L/v$k.npz" >> "$L/log$k" 2>&1) & done; wait
grep -h -v "bad 0 unknown {}" "$L"/log* | sort | sed 's/VIEWS [0-9]*/VIEWS/' | uniq -c | sort -rn | head -12; cat "$L"/t*.jsonl > "$L/trace.jsonl"; cd "$L/sim"; OMP_NUM_THREADS=$N JAX_PLATFORMS=cpu "$G/jaxenv/bin/python" check_view.py "$L/trace.jsonl" "$L"/v*.npz; echo ALL_DONE
