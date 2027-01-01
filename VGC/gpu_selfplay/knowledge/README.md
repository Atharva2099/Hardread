# Pretrained against blank models

Code for [Why does a pretrained language model learn this game so well?](../../../docs/why_qwen_learns.md) Results, limits and corrections are there; speed is in [performance.md](../../../docs/performance.md).

## Files

| File | Purpose |
|---|---|
| `train.py` | Trains one model (A–E) on teacher-rated positions, or B on facts |
| `models.py` | The five models and how each one reads a position |
| `screen.py` | The player's view: text, the blanked number vector, the fuller texts and the swapped names |
| `sheet.py` | Our own stats and PP in a live game; the simulator version is `gen4sim/obs.py:sheet` |
| `positions.py` | Training, validation and test split by game |
| `live.py` | Plays trained checkpoints against Foul Play through `../arena.py` |
| `swaps.json` | The fixed name replacements used by `know_swap1` |
| `facts.py`, `rules.py`, `dex.js` | Pokémon facts and quizzes for B, from Showdown's Gen 4 data |
| `probe.py`, `probe2.py`, `probe3.py`, `edits.py` | Tests that change one fact in a position and watch the choice |
| `speed.py`, `parity.py` | Speed benchmark, and the check that the fast path gives the same answers |
| `visible.py`, `test_inputs.py` | The first, names-only inputs and their tests |
| `test_screen.py` | Checks that the number vector hides exactly the intended values |

## Views (`train.py --full --view ...`)

| View | What the model gets |
|---|---|
| `calc` | Text with damage estimates, or the net's full vector (round 1) |
| `screen` | Only what a player sees. The main setting |
| `swap` | `screen` with every name consistently replaced. Text only |
| `sheet` | `screen` plus our active Pokémon's stats, PP and status turns. Text only |
| `sheet6` | `sheet` plus stats for the whole team. Text only |

Without `--full`, the models use the names-only inputs in `visible.py`.

`sheet` and `sheet6` need data with `own.npy`, which `gen4sim/sp.py gen` now writes next to `x.npy`. With the same seed it produced the same games as the older data set.

## Tests (CPU, no models)

From `VGC/gpu_selfplay`, with the VGC environment and the built Showdown checkout:

```sh
export PYTHONPATH=.:..:../src
python knowledge/test_screen.py
python knowledge/test_inputs.py
```

## Training one model

```sh
python knowledge/train.py A OUT --full --view screen --fast --size 3000000 --lr 1e-5 --seed 0 \
    --batch 32 --micro 32 --base models/Qwen3-0.6B --teacher net.npz --data DATA --facts FACTS
```

- Needs an NVIDIA GPU with bf16. `--fast` adds compiled layers and similar-length batches, for text models only.
- `--size` picks whole games in a fixed order, so a smaller set is always part of a larger one, apart from a random sample of the last group. All seeds use the same positions.
- `OUT` must not exist. The checkpoint with the lowest validation loss is kept and tested once.
- C at 3M used `--lr 1e-4 --head --value-weight 0 --warmup 500`. D used `--lr 1e-3 --warmup 500`. E used `--lr 3e-4`.

## Cluster jobs

The job scripts for our cluster are not in the repository. The settings of every run are in the results document and the [run log](../../../docs/run_log.md).

## Facts and quizzes

`dex.js` reads Gen 4 data at the pinned Showdown version `5c28e341ef9f9730a35874390cc3bc2aead7a16e`. `items.json` and `samples.txt` are generated snapshots. Quiz questions are four-way with a balanced key, so guessing scores 25%, but always giving the most common answer scores about half. `facts.py --wrong` makes a control with facts mixed up between entries. It leaves 126 of 289 type-chart facts true and must be fixed before use; no result here uses it.