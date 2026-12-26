#!/bin/bash
# check.slurm <G> <RUN> <games> <seed>
set -euo pipefail
G=$1; RUN=$2; L=$(mktemp -d /tmp/hardread_sim_XXXXXX); trap 'rm -rf -- "$L"' EXIT
cp -r "$G/VGC/benchmarks/smogon_bench/.showdown" "$L/sd"; cp -r "$G/VGC/gpu_selfplay/gen4sim" "$L/sim"; export PATH="$G/node/bin:$PATH"; (cd "$L/sd" && node build >/dev/null 2>&1)
N=${SLURM_CPUS_PER_TASK:-16}; for k in $(seq 1 $N); do node "$L/sim/trace.js" "$L/sd" "$L/t$k.jsonl" $(( $3 / N )) $(( $4 + k )) > "$L/log$k" & done; wait; cat "$L"/log* | sort | uniq -c | sort -rn | head -12
cat "$L"/t*.jsonl > "$RUN/trace.jsonl"; ls -la "$RUN/trace.jsonl"; cd "$L/sim"; JAX_PLATFORMS=cpu "$G/jaxenv/bin/python" check.py "$RUN/trace.jsonl"; echo ALL_DONE