#!/bin/bash
# prep.slurm <G> <RUN> <battles> : team pool + converted nets
set -euo pipefail
G=$1; RUN=$2; L=$(mktemp -d /tmp/hardread_prep_XXXXXX); trap 'rm -rf -- "$L"' EXIT
cp -r "$G/VGC/benchmarks/smogon_bench/.showdown" "$L/sd"; cp -r "$G/VGC" "$L/VGC"; cp -r "$G/VGC/gpu_selfplay/gen4sim" "$L/sim"; export PATH="$G/node/bin:$PATH" OMP_NUM_THREADS=1; (cd "$L/sd" && node build >/dev/null 2>&1)
N=$(( SLURM_CPUS_PER_TASK - 1 )); node "$L/sim/trace.js" "$L/sd" "$L/t.jsonl" 12 77 "$L/v.jsonl"; for k in $(seq 1 $N); do node "$L/sim/teams.js" "$L/sd" "$L/teams$k.jsonl" $(( $3 / N )) $(( 500 + k )) > "$L/tl$k" & done; wait; cat "$L"/tl* | sort | uniq -c
export PYTHONPATH="$L/VGC:$L/VGC/src:$L/VGC/gpu_selfplay"; PY="$G/env2/bin/python"; "$PY" "$L/sim/views.py" "$L/v.jsonl" "$L/v.npz"
"$PY" -c "import json,sys,glob,numpy as np; t=np.array([json.loads(l) for f in sorted(glob.glob(sys.argv[1])) for l in open(f)],np.int32); print('POOL',t.shape); np.save(sys.argv[2],t)" "$L/teams*.jsonl" "$RUN/teams.npy"
for n in net1200 netS netM; do "$PY" "$L/sim/convert.py" to "$G/runs/bc_full1/$n.pt" "$RUN/$n.npz" "$L/v.npz"; done; "$PY" "$L/sim/convert.py" to "$G/runs/sp2_full1/net/net.pt" "$RUN/sp2.npz" "$L/v.npz"; echo ALL_DONE