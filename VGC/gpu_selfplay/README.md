# Gen 4 random battles on a GPU

This is a JAX simulator for `gen4randombattle` singles, a policy trained by
playing against itself, and tools for comparing or copying policies. The
simulator runs many games together. Live evaluation uses a separate, local
Pokémon Showdown server, not the simulator.

## Recorded results

These are historical measurements, not results from the CPU tests here.

- **Replay:** matched Showdown on every turn in 15,908 of 15,936 test games (99.8%).
- **Full training on one A100:** about 124,000 decisions/s for the small
  policy and 56,000–83,000 for the 1.4M-parameter policy. The earlier run
  on 32 CPU cores managed about 2,600 decisions/s. This is an approximate
  comparison: the small networks and hardware differed.
- **Simulator only:** about 309,000 games/s with random moves and 65,536
  parallel battles on one A100. This excludes policy inference and training.
- **1.4M policy against Foul Play:** 60.4% (58.2–62.5) at 0.1 s per move and
  56.9% (54.7–59.0) at 1 s, over 2,000 games each, pooled from two jobs
  (61.0% and 59.8%; 55.2% and 58.5%). The likely-moves version won 62.2%
  (59.1–65.1) and 59.4% (56.3–62.4) over 1,000 games each. The gains over
  the former policy in the same jobs, 2.4 and 0.9 points, are within noise.
- **Qwen3-0.6B against Foul Play:** 55.7% at 0.1 s per move, the average of
  three training runs (55.3%, 56.1%, 55.5%) with 2,000 games each. All
  weights trained on 3.0M self-play positions labeled by the 1.4M policy,
  from text that shows only what a player sees. It chose the policy's top
  move on about 75% of test positions. Not tested at 1 s.
- **Earlier LoRA version,** whose text includes damage estimates: 52.6%
  (48.2–56.9) over 500 games and 51.7% (49.5–53.9) over 2,000 new ones at
  0.1 s; 52.2% (45.4–59.1) over 200 games at 1 s. One training run.

Every run, including failed ones, is in the [run log](../../docs/run_log.md).
More: [pretrained against blank models](../../docs/why_qwen_learns.md) and
[speed measurements](../../docs/performance.md).

PokeJAX (Karten et al., COLM 2026, “Automatic Generation of High-Performance
RL Environments”) is prior GPU work reporting higher throughput. See
[Equal teachers](../../docs/equal_teachers.md) for the distillation experiment.

## Layout and requirements

- `gen4sim/`: battle rules, observations, policy, self-play, team generation,
  Showdown replay, benchmarks and conversion between PyTorch and JAX.
  The base runs (`lam`/`ctl`) used the original network. `bel1500` added
  estimates of unseen moves, items and abilities. This tree uses the later
  scripts for both: `jnet.py` checks for `bel.weight`, `convert.py` detects
  `p.bel.weight`, and `netv2.py` defaults to the base architecture.
- Here: `fp_*.py` record and replay Foul Play, `net_bc.py` fits a policy,
  `play2.py` through `play4.py` register players, and `arena.py` runs live
  matches. `tokens.py` and `text_short.py` encode positions. `rate.py`,
  `sharpen.py` and `train_qw4*.py` prepare labels and train Qwen.
- `knowledge/`: the pretrained-against-blank experiments, with their own
  [README](knowledge/README.md).
- `tests/`: CPU checks. `.slurm` files are Bash launchers, not resource
  requests. Supply scheduling options separately, with the absolute
  experiment root as the first script argument and an existing fresh run
  directory as the second. They have not been tested on a cluster after
  this move.

Run from the repository root. For CPU tests use Python 3.12, NumPy, JAX and
pytest; include `poke-env==0.8.4` for the text test. No server or models needed.

```bash
JAX_PLATFORMS=cpu python -m pytest -q -rs VGC/gpu_selfplay/tests
```

For the remaining examples, use a separate experiment root with a copy of
`VGC/` and keep outputs outside the source tree. Set `ROOT` to that absolute
path, and `RUN` to a fresh directory below `ROOT/runs`. Use absolute paths
without spaces. The examples use Bash variables for your data and settings.

```bash
cd "$ROOT"
S="$ROOT/VGC/gpu_selfplay"
D="$S/gen4sim"
SD="$ROOT/VGC/benchmarks/smogon_bench/.showdown"
J="$ROOT/jaxenv/bin/python"
P="$ROOT/env2/bin/python"
export PYTHONPATH="$ROOT/VGC:$ROOT/VGC/src:$S:$D" HR_ROOT="$ROOT"
```

`jaxenv` needs NumPy and JAX with the appropriate accelerator backend.
`env2` needs NumPy, poke-env 0.8.4, the VGC benchmark dependencies (including
PyYAML), PyTorch and Transformers; for Qwen add PEFT and safetensors. Use
CUDA for training and a GPU with bfloat16 support for Qwen. Only load trusted
checkpoints. Live jobs expect Linux, GNU sed, Node.js and npm, `models/`
under the root and a working pinned Showdown installation. The launchers
look in `node/bin` before the system PATH. They stage disposable copies
in local scratch; the models directory is linked, not copied.

## Record and check games

Set `GAMES` and `SEED` to integers. The setup script fetches and builds the
benchmark's pinned Showdown in a dedicated checkout. `trace.js` instruments
Showdown to record decisions and random draws. The optional final argument
records each player's messages for the observation check.

```bash
bash VGC/benchmarks/smogon_bench/setup_showdown.sh
node "$D/trace.js" "$SD" "$RUN/trace.jsonl" "$GAMES" "$SEED" "$RUN/views.jsonl"
JAX_PLATFORMS=cpu "$J" "$D/check.py" "$RUN/trace.jsonl"
PYTHONPATH="$PYTHONPATH:$S/knowledge" "$P" "$D/views.py" "$RUN/views.jsonl" "$RUN/views.npz"
"$J" "$D/check_view.py" "$RUN/trace.jsonl" "$RUN/views.npz"
# Random legal moves, large batches: use a GPU.
"$J" "$D/bench.py" "$RUN/trace.jsonl"
```

Inspect trace errors and `GAMES_OK`, not just the exit status. The original
traces are not included. Replay is not exact for every game: the engine
notes speed ties and Color Change between hits of Rock Blast as known gaps.
The trace labels depend on Showdown internals.

## Record Foul Play and fit a starting policy

`setup_fp.sh` downloads Rust tooling, checks out the pinned Foul Play source
and builds its Gen 4 engine in a separate environment on x86-64 Linux.
It requires `uv`, curl and a compiler. Keep the no-security server private.
`gen.slurm` takes the first game index, game count, concurrency and search
time in milliseconds. Replay takes the raw directory, output, worker count,
game index cutoff and text cutoff.

```bash
bash "$S/setup_fp.sh" "$ROOT"
bash "$S/gen.slurm" "$ROOT" "$RUN" 0 "$GAMES" "$CONCURRENCY" "$MS"
"$P" "$S/fp_replay.py" "$RUN/raw" "$RUN/data" "$WORKERS" "$GAMES" "$TEXT_GAMES"
"$P" "$S/net_bc.py" "$RUN/data" "$RUN" "base:$TRAIN_GAMES:$WIDTH:$LAYERS:$EPOCHS"
```

Use enough games for the validation and test splits (`net_bc.py` reserves
the last 200 game indices). `bc.slurm` also benchmarks against an older
checkpoint under `runs/net_sp2`; use the individual commands if unavailable.

## Prepare teams, train and play

`teams.js` writes one six-member team per line. Convert the pool to an
integer array. Start with a compatible PyTorch policy such as `base.pt`
above. The optional views file embeds reference outputs for `sp.py parity`,
which checks network conversion, not battle rules.

```bash
node "$D/teams.js" "$SD" "$RUN/teams.jsonl" "$GAMES" "$SEED"
"$J" -c 'import json,numpy as np,sys; np.save(sys.argv[2],np.array([json.loads(l) for l in open(sys.argv[1])],np.int32))' "$RUN/teams.jsonl" "$RUN/teams.npy"
"$P" "$D/convert.py" to "$RUN/base.pt" "$RUN/base.npz" "$RUN/views.npz"
"$J" "$D/sp.py" parity "$RUN/base.npz"
"$J" "$D/sp.py" train "$RUN/teams.npy" "$RUN/base.npz" "$RUN/net" "$MILLION_DECISIONS" "$LR"
"$J" "$D/sp.py" arena "$RUN/teams.npy" "$GAMES" "base=$RUN/base.npz" "trained=$RUN/net/net.npz"
```

For likely moves, run `"$J" "$D/sp.py" grow "$RUN/net/net.npz" "$RUN/grown.npz"`
and repeat `train` with the grown input and a fresh output directory. The
new weights start at zero. For synthetic labels use `sp.py gen TEAMS.npy
NEW_OUT ROWS TEACHER.npz OTHER.npz`. It also writes `own.npy`: our own
stats and PP, which `x.npy` does not hold. `gen4sim/gpu.slurm` accepts the same
subcommands and expands `RUN/` and `PREP/` (the latter is `runs/sim_prep1/`).
`prep.slurm` assumes the historical `bc_full1` and `sp2_full1` checkpoints.

For live games convert back using a matching PyTorch architecture as the
template. `arena.slurm` accepts comma-separated search times in milliseconds.

```bash
"$P" "$D/convert.py" back "$RUN/net/net.npz" "$RUN/base.pt" "$RUN/trained.pt"
bash "$S/arena.slurm" "$ROOT" "$RUN" "$GAMES" "$CONCURRENCY" 100,1000 "tok:$RUN/trained.pt"
```

## Relabel and train Qwen

`rate.py` replaces the move labels on recorded positions. `sharpen.py`
instead raises the original probabilities to one common power to match the
mean top probability on non-forced decisions. Both link unchanged files
from their source directory; keep it in place.

```bash
"$J" "$S/rate.py" "$RUN/data" "$RUN/rated" "$RUN/net/net.npz"
"$P" "$S/sharpen.py" "$RUN/data" "$RUN/sharp" "$RUN/rated"
"$P" "$S/train_qw4.py" "$RUN/rated" "$RUN" "$NAME" "$BASE" "$G0" "$G1" "$V0" "$V1" "$T1" "$LR"
```

Use a local base model in `models/$BASE` and a new adapter name in
`models/$NAME`. Game ranges are `[G0,G1)` for training, `[V0,V1)` for
validation and `[V1,T1)` for testing. Use the splits in the experiment
note and enough held-out examples for the final timing batches. Substitute
`data` or `sharp` for `rated` to change teachers. `train_qw4s.py` requires
`HR_SEED`. The `qwen4*.slurm` wrappers add benchmark pairs and live games;
`relabel.slurm`, `sharpen.slurm` and `copyteacher.slurm` assume historical
run names. No models, logs, team pools or training datasets are bundled.

## Table provenance and credits

- `gen4.json` contains Showdown-derived Gen 4 rules and IDs. The source
  collection's `dump.js` extracts raw dex information, but does not assemble
  this file. The final generator was not identified.
- `obs_tables.json` maps those IDs into poke-env features. Rebuild with
  `"$P" "$D/obs_tables.py" "$D/gen4.json" "$RUN/obs_tables.json"`.
- `sets.npz` aggregates generated Showdown teams for likely moves. Rebuild
  with `"$P" "$D/belief.py" build "$RUN/teams.npy" "$D/obs_tables.json" "$RUN/sets.npz"`.
  The original team pool is unavailable, so new counts may differ.

[Pokémon Showdown](https://github.com/smogon/pokemon-showdown) supplies the
rules, team generator and replay reference. [Foul Play](https://github.com/pmariglia/foul-play)
is the external search bot. [poke-env](https://github.com/hsahovic/poke-env)
provides battle parsing and game data. The live wrappers import Foul Play
from a separate checkout. Review upstream licensing and attribution before
redistributing derived tables or code.
