# source jobenv.sh <G>  -> private local copy in $L with everything set up
G=$1; L=$(mktemp -d /tmp/hardread_job_XXXXXX); trap 'rm -rf -- "$L"' EXIT
cp -r "$G/VGC" "$L/"; ln -s "$G/models" "$L/models"; mkdir "$L/logs"
export HR_ROOT=$L TMP_LOGS=$L/logs FP_SRC=$G/foulplay/src FP_PY=$G/foulplay/env/bin/python FP_LAUNCH=$L/VGC/gpu_selfplay/fp_local.py FP_REC=$L/VGC/gpu_selfplay/fp_rec.py PY=$G/env2/bin/python
export HF_HOME=$G/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PATH="$G/node/bin:$PATH" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 MPLCONFIGDIR=$L/mpl
(cd "$L/VGC/benchmarks/smogon_bench/.showdown" && node build)
sed -i 's/"start", "--no-security"/"start", "--skip-build", "--no-security"/' "$L/VGC/benchmarks/smogon_bench/server.py"
OP="$L/VGC:$L/VGC/src:$L/VGC/gpu_selfplay:$L/VGC/gpu_selfplay/gen4sim"