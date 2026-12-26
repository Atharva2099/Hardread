#!/bin/bash
# fparena.slurm <G> <RUN> <games> <conc> <in.npz> <like.pt> <other players...> : convert a simulator-trained net, then real games vs Foul Play
set -euo pipefail
source "$1/VGC/gpu_selfplay/jobenv.sh" "$1"; RUN=$2; N=$3; CC=$4; IN=$5; LIKE=$6; shift 6
PYTHONPATH=$OP "$PY" "$L/VGC/gpu_selfplay/gen4sim/convert.py" back "$IN" "$LIKE" "$RUN/net.pt"
sed -i 's/^import play2$/import play3 as play2/' "$L/VGC/gpu_selfplay/arena.py"; PYTHONPATH=$OP "$PY" "$L/VGC/gpu_selfplay/arena.py" "$RUN" "$N" "$CC" 100 "tok:$RUN/net.pt" "$@"
echo ALL_DONE