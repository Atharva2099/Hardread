# Run log

Every training, data and test run in this project, from the first November baselines to 2026-12-31.

The cluster tables were generated from the job logs, the Slurm accounting and the benchmark JSON files. The explanations were written by hand from the same logs, the submitted commands and the working notes. Where something was not recorded, this file says so.

- [Where things stand](#where-things-stand)
- [How to read this](#how-to-read-this)
- [How the nets are related](#how-the-nets-are-related)
- [November: baselines before the cluster](#november-baselines-before-the-cluster)
- [All cluster jobs](#all-cluster-jobs)
- [What we did, in order](#what-we-did-in-order)
- [Net: GPU self-play settings and curves](#net-gpu-self-play-settings-and-curves)
- [Qwen: training results](#qwen-training-results)
- [All Foul Play tests](#all-foul-play-tests)
- [All benchmark games](#all-benchmark-games)
- [Failures and what caused them](#failures-and-what-caused-them)
- [Known gaps](#known-gaps)

## Where things stand

We have two players for Gen 4 random battles:

- **net:** a small neural network. It first copies a strong search bot, then improves by playing itself.
- **qwen:** a small language model (Qwen3-0.6B) taught by the net.

Both are tested against **Foul Play**, a strong open-source search bot.

| Player | Bot gets 0.1 s per move | Bot gets 1 s per move |
|---|---|---|
| net, normal (`sim_M_lam1500`) | **60.4%** (58.2–62.5), 2,000 games | **56.9%** (54.7–59.0), 2,000 games |
| net, likely-moves input (`sim_M_bel1500`) | 62.2% (59.1–65.1), 1,000 games | 59.4% (56.3–62.4), 1,000 games |
| **qwen, all weights trained, player's view only** (`know_big_ae1`, `know_rep_s1`, `know_rep_s2b`) | **55.7%**, average of three training runs (55.3%, 56.1%, 55.5%), 2,000 games each | not tested |
| qwen, earlier LoRA version with damage estimates (`qw5_06b_net3m`) | 52.6% (48.2–56.9), 500 games; **51.7%** (49.5–53.9) on 2,000 new games | 52.2% (45.4–59.1), 200 games |

What we learned:

1. **Speed made the difference for the net.** Self-play went from about 2,600 decisions/s on 32 CPU cores to about 124,000 on one A100. The networks and hardware differ, so the ratio is approximate.
2. **The update recipe mattered.** Run C and run B started from the same net and had the same number of decisions. Run C won 55.3% against B in the simulator.
3. **The teacher mattered for qwen.** With the same 181,138 positions, labels from the net gave 29.0% and labels from Foul Play gave 19.4% (three training runs each). See [equal_teachers.md](equal_teachers.md).
4. **More self-play data went with a stronger qwen:** 30.9% with 181k positions, 40.3% with 1.0M, 52.6% with 3.0M. The last step also used a stronger teacher, so it is not a clean test of data size. Each is one training run. The last one scored 51.7% on a 2,000-game retest.
5. **The likely-moves input is not a clear gain** over the normal net: 2.4 points at 0.1 s and 0.9 points at 1 s in the same jobs, both within noise.
6. **Pretraining made qwen a much better student** than every blank model we trained on the same positions, but real names did not matter: with all names swapped it scored 55.8%. The blank models may be under-tuned. See [why_qwen_learns.md](why_qwen_learns.md).
7. **Training qwen became 2.6× faster** with compiled layers, flash attention and similar-length batches. See [performance.md](performance.md).

## How to read this

- **Win rates** count a tie as half a win. Ranges are 95% Wilson intervals. They cover luck in the test games, not luck in training.
- **The same net can move by several points between 1,000-game jobs.** `sim_spM1000` scored 46.0% to 51.9% in four jobs. Compare players inside one job when possible.
- **Bot time** is Foul Play's search time per move. Its search is time-limited, so machine load can change its strength.
- **Decisions** are single move choices by one player.
- **Copy net** means a net trained only to copy Foul Play. **Self-play** means training by playing itself and its older versions.
- **Move match** is how often a student's top move equals its teacher's top-rated move. Forced moves are left out.
- **Scripted bots:** Random; MaxBasePower (strongest base power); MaxDamage (highest estimated damage); SimpleHeuristics (looks at types and switches). The early net is the copy net `net1200`.
- **Format:** `gen4randombattle`, singles, random teams, hidden opponent team.
- **Hardware:** NVIDIA A100 80GB PCIe on a university Slurm cluster, one GPU per GPU job. CPU model not recorded. Times are cluster local time in December 2026.
- **Run names** are folder names on the cluster. The folders (checkpoints, data, logs) are not in this repository.
- `$G` stands for the experiment root on the cluster.

Total for the 109 finished project jobs below: about 128 GPU hours and 2,897 reserved CPU-core hours. One more job was still running on 2026-12-31.

## How the nets are related

```text
ppo_vm_10m            10M steps, scripted opponents (November)
└─ net_sp2            +30M steps, CPU self-play

fpgen1                12,000 Foul Play vs Foul Play games
├─ net1200            copy net, 1,200 games, 0.57M parameters ("early net")
├─ netS               copy net, 12,000 games, 0.57M parameters
│  └─ sp2_full1       +30M steps, CPU self-play
│     └─ sim_sp250    +250M decisions, GPU self-play
│        └─ sim_sp1000   +1B
└─ netM               copy net, 12,000 games, 1.4M parameters
   └─ sim_spM1000     +1B decisions, GPU self-play
      ├─ sim_M_small500   run A, +500M
      ├─ sim_M_ctl500     run B, +500M   → teacher for the qwen comparison
      └─ sim_M_lam500     run C, +500M
         ├─ sim_M_lam1500   +1B          → main net, teacher for the best qwen
         └─ sim_M_bel1500   +1B, likely-moves input
```

The first family (`ppo_vm_10m`, `net_sp2`) is a plain 128-wide network. All the others are Transformers: 3 layers of width 128, or 4 layers of width 192 for the 1.4M version.

## November: baselines before the cluster

These ran on a laptop and a cloud VM, using the real Showdown server. Raw outputs are not in the repository. Elo is the project's own scale with Random fixed at 1000. It shifts a little from one report to the next, so compare inside one report.

### Benchmark checks

These runs tested the benchmark, not a model.

| Runs | Games | Purpose |
|---|---|---|
| `dev1`–`dev8`, three timestamped runs | 2 to 80 each | Development checks |
| `accC` | 500 | Scripted bots against each other, early version |
| `accD`, `accE`, `accF`, `accG` | 1,000 each | Same, later versions. `accG` is the reference: SimpleHeuristics 1724, MaxBasePower 1438, Random 1000 |
| `mirrorBig` | 800 | Random vs Random. First side 43.5% (38.7–48.4), just below even |
| `swap_MaxBasePowerPlayer`, `swap_SimpleHeuristicsPlayer` | 100 each | Side-swap checks: 52.0% and 51.5%, no clear bias |
| `rl_stage1_uniform`, `2`, `3` | 100 each | Random legal moves through our own policy path. The third scored 44.0% vs Random and 10.0% vs MaxBasePower over 50 games each |

What changed between the `acc` versions was not recorded in the outputs.

### First learners

| Run | Method and settings | Training | Result, 100 games per opponent |
|---|---|---|---|
| `r2a_none_5k` | REINFORCE, no baseline. lr 3e-4, γ 0.99, entropy 0.01, 16 games per update, width 128, seed 0 | 5,006 games, 253,618 steps, 321 s | Random 82.0%, MaxBasePower 30.5%, SimpleHeuristics 8.5% |
| `r2a_learned_5k` | Same with a learned baseline | 5,014 games, 251,838 steps, 302 s | Random 80.0%, MaxBasePower 26.5%, SimpleHeuristics 8.0%. No clear gain from the baseline in the benchmark |
| `ppo_2c_2m` | PPO. lr 2.5e-4 decaying, γ 0.99, λ 0.95, 4 epochs, 4 minibatches, clip 0.2, 4 games at once, opponents get harder over time | Stopped at 702,464 of 2,000,000 steps. Games had stalled on a machine that ran out of memory | Step 675 checkpoint, best move: Random 92.5%, MaxBasePower 53.5%, SimpleHeuristics 26.0% |
| `ppo_vm_10m` | Same recipe, 24 games at once, 8 servers, crash recovery | 9,999,360 steps, 403,477 games, 2h 28m, about 1,370 steps/s | Best move: Random 97.0%, MaxBasePower 81.5%, SimpleHeuristics 47.0% |

`ppo_vm_10m_curve` tested 13 checkpoints of the last run. Elo rose from 1368 (update 250) to 1638 (update 2750), then 1604 at update 3250. The ranges overlap, so the last steps show no clear change.

Smaller checks from the same period: `ppo_smoke`, `ppo_smoke_adv`, `ppo_memprof`, `ppo_resume_smoke`, `ppo_stall_smoke`, `ppo_srvkill_smoke`, `recycle_smoke`, `smoke_none`, `smoke_learned`. They tested start-up, memory use, resuming, stalled games and server restarts, not playing strength.

### PPO settings sweep (A6)

Each setting: 3M steps, 3 seeds, last three checkpoints benchmarked. Differences use a two-level bootstrap.

| Stage | Setting | Elo | Decision |
|---|---|---|---|
| 1, width | 128 / 256 / 512 | 1541 / 1577 / 1576 | Use 256. 256 minus 128 is +35 (1 to 72). 512 is 20% slower for no gain |
| 2, network shape | separate tanh / separate ReLU / shared tanh / shared ReLU | 1581 / 1573 / 1595 / 1571 | No clear effect, keep separate tanh |
| 3, entropy bonus | 0 / 0.003 / 0.01 / 0.03 | 1555 / 1554 / 1585 / 1585 | Keep 0.01. Lower is probably worse, but no range excludes zero |
| 4, learning rate | 1e-4 / 5e-4 / 1e-3 against 2.5e-4 | no results found | Scripts are in `VGC/rl/sweeps/a6_lr.sh`. We found no outputs and do not know whether it was ever run |

Per-seed Elo, seeds 0, 1, 2:

| Cell | Seeds | Cell | Seeds |
|---|---|---|---|
| width 128 | 1544, 1547, 1533 | shared tanh | 1602, 1575, 1609 |
| width 256 | 1586, 1558, 1586 | shared ReLU | 1553, 1579, 1580 |
| width 512 | 1583, 1587, 1557 | entropy 0 | 1553, 1536, 1575 |
| separate tanh (stage 2 rating) | 1596, 1566, 1580 | entropy 0.003 | 1562, 1566, 1535 |
| separate ReLU | 1590, 1577, 1553 | entropy 0.01 (stage 3 rating) | 1602, 1573, 1579 |
| | | entropy 0.03 | 1592, 1580, 1583 |

Width 256, separate tanh and entropy 0.01 are the same three training runs, rated again in each stage.

The project moved to copying Foul Play and GPU self-play before the planned 10M-step confirmation of these settings.

### The older language model

`run3` is a Qwen3-4B adapter trained with GRPO at a hackathon, before this log starts. Its training is described in [`VGC/MODEL_CARD.md`](../VGC/MODEL_CARD.md). Here it was only tested: 54.0% vs Random and 4.0% vs SimpleHeuristics, 50 games each. We stopped using it.

## All cluster jobs

"Failed" and "cancelled" jobs are kept. Three one-second utility jobs (58050, 58102, 58115: shell, disk and network checks) and jobs from other projects are left out.

| Job | Run | Started | Took | Machine | Status | Purpose | Outcome |
|---|---|---|---|---|---|---|---|
| 58049 | `smoke1` | 12-22 22:19 | 0m 01s | 1 GPU, 8 CPU, 48G | failed | First check of the Qwen inference benchmark | Failed at once: `env/bin/python` did not exist. Fixed by using a new environment |
| 58051 | `smoke2` | 12-22 22:20 | 1m 41s | 1 GPU, 8 CPU, 48G | completed | Same check with the working environment, 8 positions per model | Passed |
| 58052 | `full1` | 12-22 22:23 | 12m 25s | 1 GPU, 8 CPU, 48G | completed | Compare ways of asking an untrained Qwen for a move, 504 positions, four models | Scoring one letter is about 10× faster than generating text (46.6 vs 457.7 ms on 4B) |
| 58053 | `games_smoke1` | 12-22 22:43 | 2m 27s | 1 GPU, 16 CPU, 64G | completed | Check that Qwen can play live games | 72 + 4 games, no errors |
| 58056 | `games_full1` | 12-22 22:46 | 52m 19s | 1 GPU, 16 CPU, 64G | completed | Benchmark untrained Qwen3-4B, the retired GRPO model (`run3`) and three scripted bots | Untrained 4B wins 18.5% vs SimpleHeuristics; `run3` wins 4.0% |
| 58063 | `data_smoke1` | 12-22 23:52 | 4m 18s | 4 CPU, 16G | failed | Record SimpleHeuristics games as training data | Bug: all 8 games failed (`len(opts) == len(acts)` assertion) |
| 58064 | `data_smoke2` | 12-22 23:57 | 0m 13s | 4 CPU, 16G | completed | Same after the fix | 8 games, 357 decisions, all legal |
| 58065 | `data_sh1` | 12-22 23:57 | 5m 48s | 4 CPU, 16G | completed | Record 1,200 SimpleHeuristics games | 52,147 training decisions, about 200 of the games held out |
| 58092 | `sft_memo1` | 12-23 11:01 | 6m 16s | 1 GPU, 4 CPU, 32G | completed | Train small copy nets, then check that Qwen can memorise 100 examples | Copy nets match 59.8% / 76.0%; Qwen reached 98% (pass) |
| 58094 | `sft_main1` | 12-23 11:08 | 3h 06m | 1 GPU, 4 CPU, 32G | completed | Teach Qwen3-4B to copy SimpleHeuristics, from 100 and 1,000 games | Matches the teacher on 88.5% / 94.2% of test moves |
| 58095 | `games_sft1` | 12-23 14:14 | 31m 47s | 1 GPU, 8 CPU, 32G | completed | Benchmark those students | 36.2% and 37.2% vs SimpleHeuristics: ten times the data gave almost nothing |
| 58100 | `net_smoke1` | 12-23 11:13 | 3m 46s | 64 CPU, 128G | completed | Check CPU self-play | 500k steps, passed |
| 58101 | `net_sp1` | 12-23 11:17 | 4m 39s | 32 CPU, 96G | failed | 30M-step CPU self-play | Failed after 4m 39s: StallError. Parallel game servers were rebuilding one shared Showdown folder |
| 58103 | `net_sp2` | 12-23 11:23 | 3h 14m | 32 CPU, 96G | completed | Same, with a private Showdown copy for the job | 30M steps at about 2,600/s; 55.2% vs SimpleHeuristics |
| 58116 | `fp_smoke1` | 12-23 14:38 | 0m 19s | 20 CPU, 32G | failed | Check play against Foul Play | Failed: `'str' object has no attribute 'parent'` in our launcher |
| 58117 | `fp_smoke2` | 12-23 14:39 | 0m 33s | 20 CPU, 32G | completed | Same after the fix | 4 games each, passed |
| 58118 | `fp_full_cpu` | 12-23 14:46 | 1h 02m | 24 CPU, 48G | completed | First real Foul Play test for our nets and scripted bots | All between 4.3% and 12.5%. Foul Play is far stronger than anything we had |
| 58119 | `fp_full_qwen` | 12-23 14:46 | 16m 42s | 1 GPU, 20 CPU, 32G | completed | Same for `sft1000` | 7.5% at 0.1 s, 6.0% at 1 s |
| 58134 | `fair1` | 12-23 17:45 | 18m 15s | 16 CPU, 32G | completed | Find out why Qwen beat the small copy net at imitation | Shuffled options and move types explain it: a small net reaches 92.7% with the same information |
| 58138 | `fpgen_smoke1` | 12-23 18:30 | 0m 50s | 32 CPU, 48G | completed | Check recording Foul Play vs Foul Play games | 24 of 24 games |
| 58139 | `fpgen1` | 12-23 18:32 | 1h 05m | 96 CPU, 160G | completed | Record the main teacher data set | 12,000 games in 66 minutes, one retry |
| 58140 | `replay_smoke1` | 12-23 18:32 | 0m 06s | 16 CPU, 32G | completed | Check turning recorded games into training rows | 2,000 rows, all legal |
| 58141 | `bc_partial1` | 12-23 18:34 | 5m 09s | 1 GPU, 24 CPU, 80G | failed | Early copy-net test on the first 221 games | Training worked. Benchmark crashed on 5 of 600 games (`KeyError: 'priority'`), so the job is marked failed |
| 58142 | `sp2_smoke1` | 12-23 18:39 | 7m 09s | 1 GPU, 48 CPU, 120G | completed | Check self-play with the new Transformer net | 0.6M steps, passed |
| 58144 | `qw3_smoke1` | 12-23 18:47 | 2m 10s | 1 GPU, 20 CPU, 48G | completed | Check the new Qwen trainer (search ratings plus win guess) | Passed |
| 58145 | `qw3_smoke2` | 12-23 18:50 | 2m 05s | 1 GPU, 20 CPU, 48G | completed | Check the outcome-weighted version | Passed |
| 58147 | `bc_full1` | 12-23 19:38 | 16m 55s | 1 GPU, 32 CPU, 120G | completed | Train three copy nets on Foul Play's moves | 22.0%, 31.5% and 27.0% vs Foul Play, 200 games each |
| 58148 | `sp2_full1` | 12-23 19:55 | 4h 18m | 1 GPU, 48 CPU, 140G | completed | 30M steps of CPU self-play from `netS` | 31.5% over 200 games; later 33.4% and 35.6% over 1,000 each |
| 58149 | `qwen_fpA` | 12-23 19:55 | 2h 59m | 1 GPU, 20 CPU, 64G | completed | Qwen3-4B copies Foul Play, games 0–1199 | 16.5% vs Foul Play |
| 58241 | `fp_big1` | 12-24 12:38 | 20m 39s | 80 CPU, 120G | completed | 1,000-game re-test of `netS` and three stages of `sp2_full1` | 30.2 → 28.2 → 29.5 → 33.4%: slow gains, so we built the GPU simulator |
| 58242 | `qwen_fpB_weighted` | 12-24 12:38 | 2h 58m | 1 GPU, 20 CPU, 64G | completed | Continue `qwen_fpA` on games 1200–2399, weighting winning moves more | 18.0% |
| 58243 | `qwen_fpB_control` | 12-24 12:59 | 40m 59s | 1 GPU, 20 CPU, 64G | cancelled | Control for the weighted run | Cancelled after 41 min; the simulator check started seconds later |
| 58246 | `sim_check1` | 12-24 13:40 | 3m 11s | 64 CPU, 100G | completed | Replay real Showdown games in our simulator | 1,945 of 2,048 match (95.0%) |
| 58247 | `sim_bench1` | 12-24 13:43 | 2m 39s | 1 GPU, 8 CPU, 48G | completed | Raw simulator speed with random moves | 308,728 games/s with 65,536 battles at once |
| 58248 | `qwen_fpB_control2` | 12-24 13:46 | 33m 00s | 1 GPU, 20 CPU, 64G | cancelled | Control, second try | Cancelled after 33 min; again a simulator check followed |
| 58249 | `sim_check2` | 12-24 14:19 | 3m 51s | 64 CPU, 200G | completed | Replay check after fixes | 6,003 of 6,016 match (99.8%) |
| 58256 | `sim_check3` | 12-24 14:23 | 6m 08s | 96 CPU, 200G | completed | Larger replay check | 15,922 of 15,936 match (99.9%) |
| 58257 | `qwen_fpB_control3` | 12-24 14:30 | 2h 57m | 1 GPU, 20 CPU, 64G | completed | Control, completed | 18.2%, so outcome weighting did not help |
| 58265 | `sim_check4` | 12-24 15:37 | 6m 02s | 96 CPU, 200G | completed | Final replay check, new games | 15,908 of 15,936 match (99.8%); 25 of the 28 misses involve speed ties |
| 58266 | `sim_view1` | 12-24 15:46 | 0m 20s | 48 CPU, 150G | failed | Compare what the net sees in both simulators | Failed: `KeyError: 'frisk'` in the ability table |
| 58267 | `sim_view2` | 12-24 15:47 | 2m 21s | 48 CPU, 150G | completed | Same after the fix | 1.1% of inputs identical |
| 58268 | `sim_view3` | 12-24 15:50 | 2m 14s | 48 CPU, 150G | completed | After fixing input differences | 93.0% identical |
| 58269 | `sim_view4` | 12-24 15:53 | 2m 54s | 48 CPU, 150G | completed | More fixes, twice the games | 95.4% identical |
| 58270 | `sim_view5` | 12-24 15:57 | 2m 47s | 48 CPU, 150G | completed | Last round | 96.6% identical. The remaining cases listed are rare effects such as Transform and Healing Wish |
| 58271 | `sim_prep1` | 12-24 16:00 | 0m 26s | 48 CPU, 100G | completed | Build the pool of random teams and convert the nets to JAX | 119,944 teams, four nets converted |
| 58272 | `sim_arena1` | 12-24 16:01 | 5m 14s | 1 GPU, 8 CPU, 64G | completed | Check converted nets and play them in the simulator | Outputs agree within 0.07 at float32; ranking matches earlier tests |
| 58273 | `sim_train0` | 12-24 16:06 | 12m 10s | 1 GPU, 8 CPU, 64G | cancelled | First GPU training run | Cancelled: only about 2,400 decisions/s, no faster than CPU |
| 58274 | `sim_prof1` | 12-24 16:19 | 2m 22s | 1 GPU, 8 CPU, 64G | completed | Find the slow step | A table lookup made each gradient step take 4,263.5 ms. Replacing it: 77.1 ms |
| 58275 | `sim_sp250` | 12-24 16:21 | 38m 05s | 1 GPU, 8 CPU, 100G | completed | First full GPU self-play, 0.57M-parameter net | 250M decisions in 38 min; 62.5% vs `sp2_full1` in the simulator |
| 58283 | `fp_sim250` | 12-24 17:00 | 7m 04s | 80 CPU, 120G | completed | Test it against Foul Play | 42.1% vs 35.6% for the older net in the same job |
| 58288 | `sim_sp1000` | 12-24 17:07 | 2h 13m | 1 GPU, 8 CPU, 100G | completed | Continue for 1B decisions | 59.5% vs `sim_sp250` |
| 58289 | `fp_sim1000` | 12-24 19:21 | 7m 12s | 80 CPU, 120G | completed | Test it against Foul Play | 48.1% vs 41.3% |
| 58321 | `sim_spM1000` | 12-24 19:29 | 3h 24m | 1 GPU, 8 CPU, 100G | completed | Larger 1.4M-parameter net, 1B decisions from `netM` | Only 52.8% vs the smaller net |
| 58322 | `fp_simM1000` | 12-24 22:53 | 7m 19s | 80 CPU, 120G | completed | Test it against Foul Play | 49.3% vs 47.6% |
| 58352 | `fp_long1` | 12-24 23:01 | 40m 27s | 80 CPU, 120G | completed | Give Foul Play 0.5 s and 1 s per move | 48.9% and 50.0%: more time did not visibly help the bot here |
| 58355 | `qw4_smokeA` | 12-24 23:49 | 0m 15s | 1 GPU, 20 CPU, 64G | failed | Check short-text Qwen, 0.6B | Failed: numpy boolean TypeError in `text_short.py` |
| 58356 | `qw4_smokeB` | 12-24 23:49 | 0m 11s | 1 GPU, 20 CPU, 64G | failed | Same, 4B | Failed for the same reason |
| 58357 | `qw4_smokeC` | 12-24 23:49 | 2m 18s | 1 GPU, 20 CPU, 64G | completed | 0.6B after the fix | Passed |
| 58358 | `qw4_smokeD` | 12-24 23:49 | 6m 32s | 1 GPU, 20 CPU, 64G | completed | 4B after the fix | Passed |
| 58359 | `qw4_06b` | 12-24 23:57 | 40m 22s | 1 GPU, 20 CPU, 64G | completed | 0.6B taught by Foul Play, 181k positions | 17.5% vs Foul Play |
| 58360 | `qw4_4b` | 12-24 23:57 | 2h 00m | 1 GPU, 20 CPU, 64G | completed | 4B, same data | 21.0%. 4× slower to play for little or no clear gain |
| 58361 | `sim_M_small500` | 12-25 00:37 | 2h 31m | 1 GPU, 8 CPU, 100G | completed | Run A: many small updates | Worse: 47.6% vs its own start in the simulator |
| 58362 | `fp_M_small500` | 12-25 03:08 | 7m 04s | 80 CPU, 120G | completed | Test run A | 47.8% vs 46.0% for its start |
| 58363 | `sim_M_ctl500` | 12-25 01:58 | 1h 44m | 1 GPU, 8 CPU, 100G | completed | Run B: control with the old update settings | 51.5% vs its start |
| 58364 | `fp_M_ctl500` | 12-25 03:42 | 7m 31s | 80 CPU, 120G | completed | Test run B | 53.6% vs 51.1% for its start |
| 58392 | `sim_M_lam500` | 12-25 09:11 | 2h 33m | 1 GPU, 8 CPU, 100G | completed | Run C: run A plus lower λ and higher γ | 57.5% vs its start, 58.9% vs A, 55.3% vs B |
| 58393 | `qwnet_data1` | 12-25 09:11 | 1m 30s | 1 GPU, 8 CPU, 100G | completed | Generate self-play positions rated by run B | 1.1M positions from 135,235 games in 84 s |
| 58394 | `qw5_06b_net` | 12-25 09:13 | 41m 42s | 1 GPU, 20 CPU, 96G | completed | 0.6B taught by run B on run B's own games, 181k positions | 30.9% |
| 58395 | `qw5_06b_net1m` | 12-25 09:55 | 2h 59m | 1 GPU, 20 CPU, 96G | completed | Same with 1.0M positions | 40.3% |
| 58396 | `fp_M_lam500` | 12-25 11:45 | 11m 13s | 80 CPU, 120G | completed | Test run C | 55.5% vs 51.9% (start) and 50.8% (B) |
| 58405 | `sim_M_lam1500` | 12-25 11:59 | 4h 56m | 1 GPU, 8 CPU, 100G | completed | Run C continued for 1B decisions | 56.1% vs run C |
| 58406 | `fp_M_lam1500` | 12-25 16:55 | 7m 18s | 80 CPU, 120G | completed | Test the continued run | 61.0% vs 56.5% for run C |
| 58411 | `qw5_06b_relabel` | 12-25 14:17 | 41m 26s | 1 GPU, 20 CPU, 96G | completed | Same positions as `qw4_06b`, rated by run B | 28.8% vs 17.5%: only the teacher changed |
| 58412 | `sim_M_bel1500` | 12-25 14:59 | 6h 13m | 1 GPU, 8 CPU, 100G | completed | Run C plus likely hidden moves, items and abilities as input, 1B decisions | 51.6% vs `sim_M_lam1500` |
| 58413 | `fp_M_bel1500` | 12-25 21:12 | 12m 19s | 80 CPU, 120G | completed | Test the likely-moves net | 62.2% vs 59.8% for the control: inside the noise |
| 58418 | `qw5_06b_sharp` | 12-25 17:03 | 40m 57s | 1 GPU, 20 CPU, 96G | completed | Foul Play's ratings made as confident as run B's | 21.2%: confidence alone does not explain the gap |
| 58422 | `fp_long2` | 12-25 17:45 | 30m 53s | 80 CPU, 120G | completed | `sim_M_lam1500` against Foul Play at 1 s | 55.2% |
| 58432 | `qwnet_data3` | 12-25 18:53 | 2m 29s | 1 GPU, 8 CPU, 180G | completed | Generate positions rated by `sim_M_lam1500` | 3.26M positions from 380,062 games in 142 s |
| 58433 | `qw5_06b_net3m` | 12-25 18:56 | 8h 35m | 1 GPU, 20 CPU, 160G | completed | 0.6B on 3.0M of those positions | **52.6%**, our best Qwen at the time. 51.7% on a 2,000-game retest (58810) |
| 58437 | `qw6_06b_bot_s1` | 12-25 21:25 | 40m 56s | 1 GPU, 20 CPU, 96G | completed | Repeat of `qw4_06b`, seed 1 | 18.7% |
| 58438 | `qw6_06b_net_s1` | 12-25 22:06 | 41m 07s | 1 GPU, 20 CPU, 96G | completed | Repeat of `qw5_06b_relabel`, seed 1 | 28.2% |
| 58439 | `qw6_06b_bot_s2` | 12-25 22:47 | 40m 55s | 1 GPU, 20 CPU, 96G | completed | Repeat of `qw4_06b`, seed 2 | 22.1% |
| 58440 | `qw6_06b_net_s2` | 12-25 23:28 | 40m 53s | 1 GPU, 20 CPU, 96G | completed | Repeat of `qw5_06b_relabel`, seed 2 | 29.9% |
| 58443 | `fp_M_bel1500_1s` | 12-26 00:09 | 1h 01m | 80 CPU, 120G | completed | Likely-moves net and control at 1 s | 59.4% vs 58.5% |
| 58445 | `qw6_06b_copy_s0` | 12-26 01:10 | 41m 02s | 1 GPU, 20 CPU, 96G | completed | 0.6B taught by `netM`, which copies Foul Play | 21.5% despite matching its teacher on 73.4% of moves |
| 58446 | `fp_copynet` | 12-26 01:51 | 3m 26s | 80 CPU, 120G | completed | 1,000-game re-test of `netM` | 28.0% |
| 58551 | `qwen_showcase1` | 12-26 18:02 | 20m 48s | 1 GPU, 20 CPU, 64G | completed | Play the LoRA qwen against Foul Play at 1 s and save every game | 52.2% (45.4–59.1) over 200 games. One win is written up in [showcase_game](showcase_game/README.md) |
| 58705 | `know_timing1` | 12-28 19:54 | 7m 03s | 1 GPU, 20 CPU, 96G | completed | Time five student models on the names-only inputs | Small net about 4,100 positions/s, blank body on numbers 414, text models 45 |
| 58706 | `know_tune1` | 12-28 20:16 | 2h 18m | 1 GPU, 20 CPU, 96G | completed | Learning rates and fact training, names-only inputs | No model passed 34% teacher match; always picking by option position gives 23% |
| 58707 | `know_check1` | 12-28 22:13 | 29m 00s | 1 GPU, 20 CPU, 128G | cancelled | Does more data or more passes rescue the names-only inputs? | Cancelled by us. The small net reached only 40% teacher match with 3M positions, so we dropped this design |
| 58708 | `know_main1` | 12-28 22:43 | 9h 51m | 1 GPU, 20 CPU, 96G | completed | Round 1: five models, three seeds each, 181k positions with damage estimates | A 29.5%, B 30.8%, C 0.7%, D 13.0%, E 19.9% |
| 58761 | `know_probe1` | 12-29 11:01 | 23m 28s | 1 GPU, 12 CPU, 96G | completed | Look inside the round 1 models | Models mostly follow the damage numbers in the text |
| 58762 | `know_cfix1` | 12-29 11:11 | 2h 02m | 1 GPU, 20 CPU, 64G | completed | Six easier setups for blank qwen on text | None rescued it: at best 27% teacher match |
| 58763 | `know_speed1` | 12-29 11:24 | 0m 11s | 1 GPU, 12 CPU, 64G | failed | Find the slow parts of qwen training | Failed: flash attention refused the attention mask that the library builds |
| 58764 | `know_probe2b` | 12-29 11:25 | 5m 23s | 1 GPU, 12 CPU, 96G | completed | Change names or damage numbers and watch the choice | Choices follow the numbers and barely react to the opponent's name |
| 58765 | `know_speed2` | 12-29 11:30 | 13m 46s | 1 GPU, 12 CPU, 64G | completed | Speed benchmark after removing the mask | 77 → 198 positions/s, see [performance.md](performance.md) |
| 58766 | `know_par1` | 12-29 11:45 | 1m 10s | 1 GPU, 12 CPU, 64G | completed | Does the fast path give the same answers? | Same choice as full precision on 99.75% of positions (old path 99.5%) |
| 58767 | `know_fast1` | 12-29 11:48 | 3m 38s | 1 GPU, 12 CPU, 64G | completed | First real training on the fast path | 195 positions/s, against 75 in round 1 |
| 58775 | `know_screen_tune1` | 12-29 14:36 | 38m 44s | 1 GPU, 16 CPU, 64G | completed | Learning rates and new facts for the player's view | A 1e-5, E 3e-4. B still failed on unseen type pairs, so B was dropped from the 3M runs |
| 58777 | `know_big_c1` | 12-29 14:47 | 6h 32m | 1 GPU, 20 CPU, 96G | completed | C, 3M positions, seed 0 | 23.1% over 500 games |
| 58778 | `know_big_ae1` | 12-29 15:15 | 6h 57m | 1 GPU, 20 CPU, 96G | completed | E and A, 3M positions, seed 0 | A 57.2%, E 36.3% over 500 games. E's input leaked damage information |
| 58809 | `know_eval_ae1` | 12-30 00:15 | 57m 04s | 1 GPU, 20 CPU, 64G | completed | Retest A and E on 2,000 new games | A 55.3%, E 39.8% (leaked input) |
| 58810 | `know_eval_oc1` | 12-30 00:15 | 53m 44s | 1 GPU, 20 CPU, 64G | completed | Retest the LoRA qwen and C on 2,000 new games | LoRA qwen 51.7%, C 20.0% |
| 58826 | `know_probe3a` | 12-30 01:30 | 11m 51s | 1 GPU, 20 CPU, 96G | completed | Change types and abilities and watch the choice | All models use type matchups; A reacts most among the text models |
| 58827 | `know_rep_s1` | 12-30 01:42 | 14h 38m | 1 GPU, 20 CPU, 96G | completed | E, A and C again, seed 1 | A 56.1%, C 15.1%, E 41.8% (leaked input) |
| 58838 | `know_efix1` | 12-30 09:43 | 1h 53m | 1 GPU, 20 CPU, 96G | completed | E with the leak fixed, three seeds | 38.9%, 39.4%, 42.3% |
| 58839 | `know_rep_s2b` | 12-31 06:45 | — | 1 GPU, 20 CPU, 96G | running | A and C again, seed 2 | A 55.5%; C still training when this was written |
| 58840 | `know_d3m1` | 12-30 16:20 | 2h 32m | 1 GPU, 20 CPU, 96G | completed | D, 3M positions, player's view | 16.2% |
| 58841 | `know_swap1` | 12-30 18:53 | 7h 26m | 1 GPU, 20 CPU, 96G | completed | A with every name swapped for a wrong one | 55.8%, the same as with real names |
| 58844 | `know_sheet1` | 12-31 02:19 | 4h 25m | 1 GPU, 20 CPU, 180G | completed | Does a fuller view help? Three texts, two seeds, 181k positions | No: 24.5%, 23.4% and 24.6% |

## What we did, in order

### 1. How to ask Qwen for a move (`smoke1`, `smoke2`, `full1`)

The old way let the model write a JSON answer, which was slow and sometimes unreadable. The new way lists the legal moves as letters and reads the model's score for each letter in one pass. No training here: 504 recorded positions from 24 battles.

| Model | Method | Median ms | p95 ms | Prompt tokens | Agrees with SimpleHeuristics | Damage vs best move | Switches | Same pick after shuffle | Unreadable answers |
|---|---|---|---|---|---|---|---|---|---|
| base4b | old_generate | 457.7 | 504.7 | – | – | – | – | – | 18.7% |
| base4b | json_score | 85.1 | 92.5 | 730 | 53.2% | 70.8% | 0.0% | – | – |
| base4b | letter_plain | 46.6 | 58.0 | 623 | 50.8% | 71.0% | 5.2% | 68.3% | – |
| base4b | letter_plain_shuffled | 46.6 | 58.1 | 623 | 44.2% | 66.5% | 8.3% | – | – |
| base4b | letter_clear | 56.7 | 62.8 | 673 | 55.0% | 77.5% | 9.3% | 63.5% | – |
| base4b | letter_clear_shuffled | 56.8 | 62.9 | 673 | 52.4% | 74.9% | 11.3% | – | – |
| run3 | old_generate | 477.5 | 514.1 | – | – | – | – | – | 0.0% |
| run3 | json_score | 86.1 | 93.5 | 730 | 15.9% | 32.9% | 21.4% | – | – |
| run3 | letter_plain | 47.2 | 58.7 | 623 | 6.7% | 54.7% | 84.5% | 22.0% | – |
| run3 | letter_plain_shuffled | 47.1 | 58.9 | 623 | 15.5% | 51.5% | 51.2% | – | – |
| run3 | letter_clear | 57.3 | 63.2 | 673 | 10.9% | 80.7% | 83.9% | 27.0% | – |
| run3 | letter_clear_shuffled | 57.2 | 63.2 | 673 | 21.6% | 67.2% | 56.0% | – | – |
| qwen1.7b | old_generate | 304.1 | 335.0 | – | – | – | – | – | 0.7% |
| qwen1.7b | json_score | 46.0 | 49.6 | 734 | 26.6% | 44.7% | 15.5% | – | – |
| qwen1.7b | letter_plain | 27.3 | 28.9 | 627 | 32.5% | 54.4% | 0.2% | 44.4% | – |
| qwen1.7b | letter_plain_shuffled | 27.4 | 28.9 | 627 | 33.7% | 53.7% | 4.0% | – | – |
| qwen1.7b | letter_clear | 28.5 | 30.8 | 677 | 47.8% | 66.0% | 0.8% | 45.6% | – |
| qwen1.7b | letter_clear_shuffled | 28.5 | 30.8 | 677 | 40.5% | 61.2% | 2.4% | – | – |
| qwen0.6b | old_generate | 262.8 | 281.0 | – | – | – | – | – | 1.3% |
| qwen0.6b | json_score | 36.0 | 37.8 | 734 | 34.1% | 56.0% | 0.2% | – | – |
| qwen0.6b | letter_plain | 20.5 | 20.8 | 627 | 21.2% | 40.6% | 19.8% | 28.0% | – |
| qwen0.6b | letter_plain_shuffled | 20.5 | 20.8 | 627 | 20.6% | 43.0% | 18.8% | – | – |
| qwen0.6b | letter_clear | 20.6 | 21.0 | 677 | 19.0% | 32.2% | 17.3% | 36.3% | – |
| qwen0.6b | letter_clear_shuffled | 20.6 | 21.0 | 677 | 20.2% | 35.4% | 11.9% | – | – |

- `old_generate` was timed on 150 positions. `clear` prompts describe each option in more detail.
- Letter scoring cut the 4B's time per move from 457.7 ms to about 47–57 ms and always gives a legal move.
- Shuffling the options changed about a third of the untrained 4B's picks, so option order was biasing it. Later training shuffles the options.
- For reference, a random player agrees with SimpleHeuristics on 14.7% of positions, and MaxDamage on 87.5%.

### 2. Untrained Qwen in real games (`games_smoke1`, `games_full1`)

`letter` won 18.5% vs SimpleHeuristics. `letter2`, the detailed prompt, won 12.2%, although it looked better on recorded positions. **Offline agreement did not predict playing strength**, so every later model was judged by games.

### 3. Copying SimpleHeuristics (`data_*`, `sft_*`, `games_sft1`, `fair1`)

- Data: 1,200 games, 52,147 decisions, 1,000 games for training and 200 held out.
- Qwen3-4B, LoRA rank 32, lr 1e-4, batch 16. 100 games × 4 passes (1,139 steps) and 1,000 games × 1 pass (2,741 steps).
- Test match with the teacher: 88.5% and 94.2%. Small copy nets on the same games: 59.8% and 76.0% (five seeds each).
- **In games the gap mostly vanished:** `sft1000` 37.2%, `sft100` 36.2% and the small net 34.2% vs SimpleHeuristics. Head to head, `sft1000` scored 48.5% against the small net and 43.0% against `ppo_vm_10m`.

`fair1` checked why Qwen matched so much better. Qwen saw move types and shuffled options, the small net did not. Average test match over seeds:

| Small net sees | 100 games | 1,000 games |
|---|---|---|
| base input | 59.8% | 76.0% |
| + shuffled options | 78.8% | 82.7% |
| + move types | 58.8% | 82.4% |
| + both | 82.1% | 89.6% |
| shared weights per option | 82.7% | 88.0% |
| shared weights + types | 86.4% | 92.7% |

Most of the advantage came from the input, not the language model. This led to the Transformer net, which treats each Pokémon and move as a token.

### 4. CPU self-play and the first Foul Play test (`net_*`, `fp_*`)

- `net_sp1` stalled because each parallel server rebuilt the same Showdown folder. `net_sp2` used a private copy.
- `net_sp2` settings: start `ppo_vm_10m`, 30M steps, 64 games at once, 16 servers, 128 steps per game slot, 8 minibatches, width 128, lr 3e-4, a snapshot every 100 updates as an older opponent.
- It beat SimpleHeuristics (55.2%) but won only 10.5% against Foul Play at 0.1 s. Every other player we had was at 8.5% or lower.

### 5. Learning from Foul Play (`fpgen*`, `replay_smoke1`, `bc_*`, `sp2_*`, `qw3_*`, `qwen_fp*`)

**Data (`fpgen1`):** 12,000 Foul Play vs Foul Play games at 100 ms per move, 48 at once on 96 CPUs. After removing 21,815 forced turns: 896,632 decisions. The label is Foul Play's share of search visits for each move. Foul Play played its top-rated move 87.9% of the time and switched by choice on 17.3% of decisions.

**Copy nets (`bc_full1`):** AdamW, peak lr 1e-3 with one-cycle schedule, weight decay 0.02. Best validation epoch kept.

| Net | Games | Decisions | Parameters | Epochs | Batch | Best val. loss | Move match at that epoch | Training time |
|---|---|---|---|---|---|---|---|---|
| `net1200` | 1,200 | 90,618 | 566,099 | 20 | 256 | 1.572 (epoch 10 of those logged) | 57.6% | 58 s |
| `netS` | 12,000 | 881,805 | 566,099 | 10 | 1024 | 1.500 (epoch 9) | 63.5% | 77 s |
| `netM` | 12,000 | 881,805 | 1,403,411 | 10 | 1024 | 1.502 (epoch 8) | 63.8% | 107 s |

`bc_partial1` trained a 566,099-parameter net on 2,737 decisions from the first files. Its benchmark finished 595 of 600 games.

**CPU self-play (`sp2_full1`):** start `netS`, 30M steps, lr 1e-4, γ 0.999, 3 epochs, 8 minibatches, 64 games, 4h 19m including tests, about 2,000 steps/s. Foul Play win rate: `netS` 30.2%, update 1200 28.2%, update 2400 29.5%, final 33.4%. Too slow to go far.

**Qwen3-4B copying Foul Play:** long text input, LoRA rank 32, lr 1e-4, batch 16, one pass, about 2h 45m of training each.

| Run | Training games | Start | Method | vs Foul Play, 200 games |
|---|---|---|---|---|
| `qwen_fpA` | 0–1199 | base model | match search ratings | 16.5% (12.0–22.3) |
| `qwen_fpB_weighted` | 1200–2399 | `qwen_fpA` | copy played move, weighted by exp(result − expected result), max 5 | 18.0% (13.3–23.9) |
| `qwen_fpB_control3` | 1200–2399 | `qwen_fpA` | match search ratings | 18.2% (13.5–24.2) |

Weighting by outcome did not help. The much smaller `net1200`, trained on 1,200 games, scored 22.0%.

### 6. Building the GPU simulator (`sim_check*`, `sim_view*`, `sim_bench1`, `sim_prep1`, `sim_arena1`, `sim_train0`, `sim_prof1`)

We rewrote the Gen 4 battle rules in JAX so thousands of battles run at once on a GPU. Two checks compare it with the real Showdown:

**Same rules?** Record real games with every random draw, replay them, and compare the full state each turn.

| Run | Games | Match on every turn | Mismatches | Of those, with a speed tie |
|---|---|---|---|---|
| `sim_check1` | 2,048 | 1,945 (95.0%) | 103 | 49 |
| `sim_check2` | 6,016 | 6,003 (99.8%) | 13 | 5 |
| `sim_check3` | 15,936 | 15,922 (99.9%) | 14 | 12 |
| `sim_check4` | 15,936 | 15,908 (99.8%) | 28 | 25 |

`check3` and `check4` used different games. We quote `check4`, the last one.

**Same input for the net?** Compare every number the net sees.

| Run | Decisions compared | Fully identical |
|---|---|---|
| `sim_view2` | 94,775 | 1.1% |
| `sim_view3` | 97,000 | 93.0% |
| `sim_view4` | 189,437 | 95.4% |
| `sim_view5` | 187,480 | 96.6% |

The legal-move lists had no mismatches in any of these. The remaining input differences are why the real-server tests matter.

**Raw speed (`sim_bench1`, random moves, no network, one A100).** Measured before the later rule fixes.

| Battles at once | Turns/s | Decisions/s | Games/s |
|---|---|---|---|
| 1,024 | 1,251,253 | 2,350,327 | 17,510 |
| 8,192 | 6,764,483 | 12,698,359 | 95,555 |
| 32,768 | 17,986,912 | 33,763,555 | 255,488 |
| 65,536 | 21,701,773 | 40,729,064 | 308,728 |

**The slow step.** `sim_train0` reached only about 2,400 decisions/s. `sim_prof1` found that a table lookup was very slow when computing gradients in bfloat16: 4,263.5 ms per 24,576 decisions, against 77.1 ms with a different lookup. The next run reached about 123,000 decisions/s.

**Converted nets.** Largest output difference between PyTorch and JAX: 0.010 (`net1200`), 0.004 (`netS`), 0.071 (`sp2_full1`) at float32, and up to 0.45 at bfloat16.

### 7. GPU self-play for the net (`sim_sp*`, `sim_M_*`)

Settings and numbers are in the [next section](#net-gpu-self-play-settings-and-curves).

1. **`sim_sp250`, `sim_sp1000`:** the small net went from 35.6% to 42.1%, then to 48.1%.
2. **`sim_spM1000`:** a 2.5× larger net was only slightly better (52.8% in the simulator). Its gain over the small net against Foul Play was within noise.
3. **Runs A, B, C:** same start, 500M decisions each.
   - **A** made about nine times more gradient updates with a smaller step and clip. It got worse: 47.6% vs its start. Its play became more random (entropy 0.25 → 0.50).
   - **B** was the control with the old update settings. It improved slightly: 51.5% vs its start.
   - **C** was A with λ 0.754 and γ 0.9999. It improved clearly: 57.5% vs its start, 58.9% vs A, 55.3% vs B. The lower λ relies more on the net's own win estimate, which reduces noise. λ and γ changed together, so we cannot say how much each did.
4. **`sim_M_lam1500`:** C for another 1B decisions. 56.1% vs C in the simulator, 60.4% vs Foul Play (pooled). **This is the main net.**
5. **`sim_M_bel1500`:** same budget, with extra input: likely unseen moves, items and abilities, estimated from the random-team pool. New weights started at zero. 51.6% vs `sim_M_lam1500` in the simulator, no clear gain against Foul Play.

### 8. A smaller, faster Qwen (`qw4_*`)

A shorter text (about 200 tokens instead of over 600) and Qwen3-0.6B. Same Foul Play labels, 181,138 positions. The 4B used a learning rate of 1e-4, the 0.6B 2e-4. The 0.6B trains 3.6× faster and plays 4× faster than the 4B (420 vs 99 decisions/s at batch 256). It scored 17.5% against 21.0% for the 4B. The ranges overlap, so the 0.6B became the main model.

### 9. Which teacher is better for Qwen? (`qw5_*`, `qw6_*`, `fp_copynet`)

All use Qwen3-0.6B, the same settings and 500 test games per opponent. "Same positions" means the 181,138 positions of `qw4_06b`.

| Run | Positions | Labels from | Seed | vs Foul Play |
|---|---|---|---|---|
| `qw4_06b` | same | Foul Play | 0 | 17.5% (14.4–21.1) |
| `qw6_06b_bot_s1` | same | Foul Play | 1 | 18.7% |
| `qw6_06b_bot_s2` | same | Foul Play | 2 | 22.1% |
| `qw5_06b_relabel` | same | net (run B) | 0 | 28.8% (25.0–32.9) |
| `qw6_06b_net_s1` | same | net (run B) | 1 | 28.2% |
| `qw6_06b_net_s2` | same | net (run B) | 2 | 29.9% |
| `qw5_06b_sharp` | same | Foul Play, made as confident as run B | 0 | 21.2% (17.8–25.0) |
| `qw6_06b_copy_s0` | same | `netM`, made as confident as run B | 0 | 21.5% (18.1–25.3) |
| `qw5_06b_net` | 181,302 from self-play | net (run B) | 0 | 30.9% (27.0–35.1) |
| `qw5_06b_net1m` | 1,015,788 from self-play | net (run B) | 0 | 40.3% (36.1–44.7) |
| `qw5_06b_net3m` | 3,010,200 from self-play | net (`sim_M_lam1500`) | 0 | **52.6%** (48.2–56.9) |

- Averages over three runs: Foul Play labels 19.4%, net labels 29.0%.
- Relabeling: run B's top move matched the move Foul Play played on 51.8% of positions; `netM`'s on 67.9%.
- `netM` itself wins 28.0% against Foul Play.
- The full analysis, limits and related work are in [equal_teachers.md](equal_teachers.md).

**Self-play data (`qwnet_data1`, `qwnet_data3`).** Half the games are the teacher against itself, half against the weaker `net1200`. The teacher labels every kept position, including those where `net1200` was to move. Games are split at random into 2,600 buckets, and training, validation and test use different buckets.

| Run | Teacher | Rows | Games | Time | Switch rate | Mean top probability |
|---|---|---|---|---|---|---|
| `qwnet_data1` | `sim_M_ctl500` (run B) | 1,100,000 | 135,235 | 84 s | 30.9% | 0.840 |
| `qwnet_data3` | `sim_M_lam1500` | 3,260,000 | 380,062 | 142 s | 31.1% | 0.810 |

### 10. Why does qwen learn so well? (`know_*`)

Full results, limits and corrections: [why_qwen_learns.md](why_qwen_learns.md). Five students copy the same teacher: pretrained qwen (A), qwen taught Pokémon facts first (B), blank qwen on text (C), blank qwen body on numbers (D) and a blank copy of the small net (E). All weights are trained, so these runs are not directly comparable with the LoRA runs above.

1. **Names-only inputs (`know_timing1`, `know_tune1`, `know_check1`)** were too hard to learn from. Dropped.
2. **Round 1 (`know_main1`)** went back to the earlier inputs with damage estimates, at 181k positions. Pretrained qwen beat blank qwen clearly, but the probes (`know_probe1`, `know_probe2b`) showed the models mostly follow the damage numbers.
3. **Speed (`know_speed*`, `know_par1`, `know_fast1`)** made 3M-position runs affordable: 10.9 h projected before, 4.2 h after, on the same text.
4. **Player's view at 3M positions (`know_big_*`, `know_rep_*`, `know_efix1`, `know_d3m1`).** Averages: A 55.7%, E 40.2%, C 17.6% (two runs so far), D 16.2% (one run).
5. **Swapped names (`know_swap1`).** 55.8%, so knowing the real names did not matter at this data size.
6. **A fuller view (`know_sheet1`)** with our other stats, PP and status turns gave no gain.

On 2026-12-30 we also compared the simulator's view with real Showdown again, on 60 new games run locally: all 5,261 decisions matched, including the new stats and PP.
## Net: GPU self-play settings and curves

Shared by all runs: PPO, 4,096 battles at once, 64 turns per update, about 353,000 usable decisions per update, entropy bonus 0.01, value weight 0.5, Adam (0.9, 0.999, ε 1e-5). Half the battles are pure self-play; in the other half the opponent is one of four nets (the latest snapshot plus three older ones, picked more often if they are hard to beat). Battles stop after 300 turns. The learning rate stays flat, then falls linearly to 5% of its value over the final share shown.

| Job | Run | Starts from | Decisions | Learning rate | Epochs | Minibatches | γ | λ | Clip | Final share with decay |
|---|---|---|---|---|---|---|---|---|---|---|
| 58273 | `sim_train0` | sp2_full1 | 12M | 1e-4 | 2 | 16 | 0.999 | 0.95 | 0.2 | 100% |
| 58275 | `sim_sp250` | sp2_full1 | 250M | 1e-4 | 2 | 16 | 0.999 | 0.95 | 0.2 | 100% |
| 58288 | `sim_sp1000` | sim_sp250 | 1000M | 1e-4 | 2 | 16 | 0.999 | 0.95 | 0.2 | 100% |
| 58321 | `sim_spM1000` | bc_full1/netM | 1000M | 1e-4 | 2 | 16 | 0.999 | 0.95 | 0.2 | 100% |
| 58361 | `sim_M_small500` | sim_spM1000 | 500M | 7e-5 | 3 | 96 | 0.999 | 0.95 | 0.1 | 10% |
| 58363 | `sim_M_ctl500` | sim_spM1000 | 500M | 1e-4 | 2 | 16 | 0.999 | 0.95 | 0.2 | 10% |
| 58392 | `sim_M_lam500` | sim_spM1000 | 500M | 7e-5 | 3 | 96 | 0.9999 | 0.754 | 0.1 | 10% |
| 58405 | `sim_M_lam1500` | sim_M_lam500 | 1000M | 7e-5 | 3 | 96 | 0.9999 | 0.754 | 0.1 | 5% |
| 58412 | `sim_M_bel1500` | sim_M_lam500, grown | 1000M | 7e-5 | 3 | 96 | 0.9999 | 0.754 | 0.1 | 5% |

"Vs own start" below is a 2,048-game check in the simulator at the last log line. The later match tables use 20,000 games and are better evidence.

| Run | Last log | Update | Games finished | Decisions/s | vs own start | Entropy, first → last | Value fit, first → last | Clip fraction | KL |
|---|---|---|---|---|---|---|---|---|---|
| `sim_train0` | 1M | 4 | 0.03M | 2,407 | 49.5% | 0.289 → 0.289 | 0.55 → 0.59 | 0.042 | 0.0056 |
| `sim_sp250` | 246M | 697 | 4.58M | 123,496 | 63.1% | 0.288 → 0.223 | 0.55 → 0.62 | 0.005 | 0.0005 |
| `sim_sp1000` | 983M | 2,788 | 17.84M | 128,818 | 60.5% | 0.214 → 0.262 | 0.58 → 0.63 | 0.006 | 0.0006 |
| `sim_spM1000` | 984M | 2,788 | 17.70M | 83,223 | 75.4% | 1.398 → 0.265 | 0.21 → 0.64 | 0.007 | 0.0007 |
| `sim_M_small500` | 491M | 1,394 | 9.00M | 56,245 | 46.0% | 0.251 → 0.497 | 0.62 → 0.58 | 0.060 | 0.0015 |
| `sim_M_ctl500` | 492M | 1,394 | 8.84M | 82,051 | 52.2% | 0.247 → 0.310 | 0.62 → 0.65 | 0.011 | 0.0011 |
| `sim_M_lam500` | 493M | 1,394 | 8.84M | 56,487 | 57.3% | 0.249 → 0.365 | 0.84 → 0.86 | 0.044 | 0.0011 |
| `sim_M_lam1500` | 987M | 2,788 | 17.34M | 56,984 | 55.8% | 0.323 → 0.408 | 0.85 → 0.87 | 0.060 | 0.0017 |
| `sim_M_bel1500` | 989M | 2,788 | 17.02M | 45,219 | 59.8% | 0.323 → 0.400 | 0.85 → 0.87 | 0.053 | 0.0015 |

"Value fit" is explained variance: 1 means the net predicts its training target perfectly. The target depends on λ, so do not compare it across different λ.

### Matches between nets in the simulator

Both sides play their best move. The ± is a 95% range over 20,000 games. In each run, `new` or `bigger` is the net that run trained.

| Job | Run | Net | Against | Net wins | Games |
|---|---|---|---|---|---|
| 58272 | `sim_arena1` | net1200 | netS | 35.3% ± 0.7 | 20,000 |
| 58272 | `sim_arena1` | net1200 | netM | 35.0% ± 0.7 | 20,000 |
| 58272 | `sim_arena1` | net1200 | sp2 | 29.2% ± 0.6 | 20,000 |
| 58272 | `sim_arena1` | netS | netM | 48.8% ± 0.7 | 20,000 |
| 58272 | `sim_arena1` | netS | sp2 | 42.4% ± 0.7 | 20,000 |
| 58272 | `sim_arena1` | netM | sp2 | 43.3% ± 0.7 | 20,000 |
| 58275 | `sim_sp250` | new | sp2 | 62.5% ± 0.7 | 20,000 |
| 58275 | `sim_sp250` | new | netS | 66.9% ± 0.7 | 20,000 |
| 58275 | `sim_sp250` | new | net1200 | 77.3% ± 0.6 | 20,000 |
| 58275 | `sim_sp250` | sp2 | netS | 56.8% ± 0.7 | 20,000 |
| 58275 | `sim_sp250` | sp2 | net1200 | 69.8% ± 0.6 | 20,000 |
| 58275 | `sim_sp250` | netS | net1200 | 63.9% ± 0.7 | 20,000 |
| 58288 | `sim_sp1000` | new | sp250 | 59.5% ± 0.7 | 20,000 |
| 58288 | `sim_sp1000` | new | sp2 | 69.0% ± 0.6 | 20,000 |
| 58288 | `sim_sp1000` | new | netS | 71.8% ± 0.6 | 20,000 |
| 58288 | `sim_sp1000` | sp250 | sp2 | 62.2% ± 0.7 | 20,000 |
| 58288 | `sim_sp1000` | sp250 | netS | 67.0% ± 0.7 | 20,000 |
| 58288 | `sim_sp1000` | sp2 | netS | 57.2% ± 0.7 | 20,000 |
| 58321 | `sim_spM1000` | bigger | sp1000 | 52.8% ± 0.7 | 20,000 |
| 58321 | `sim_spM1000` | bigger | sp250 | 62.2% ± 0.7 | 20,000 |
| 58321 | `sim_spM1000` | sp1000 | sp250 | 59.2% ± 0.7 | 20,000 |
| 58361 | `sim_M_small500` | new | M1000 | 47.6% ± 0.7 | 20,000 |
| 58363 | `sim_M_ctl500` | new | M1000 | 51.5% ± 0.7 | 20,000 |
| 58392 | `sim_M_lam500` | new | M1000 | 57.5% ± 0.7 | 20,000 |
| 58392 | `sim_M_lam500` | new | A | 58.9% ± 0.7 | 20,000 |
| 58392 | `sim_M_lam500` | new | B | 55.3% ± 0.7 | 20,000 |
| 58392 | `sim_M_lam500` | M1000 | A | 51.0% ± 0.7 | 20,000 |
| 58392 | `sim_M_lam500` | M1000 | B | 47.6% ± 0.7 | 20,000 |
| 58392 | `sim_M_lam500` | A | B | 46.2% ± 0.7 | 20,000 |
| 58405 | `sim_M_lam1500` | new | C | 56.1% ± 0.7 | 20,000 |
| 58405 | `sim_M_lam1500` | new | M1000 | 62.4% ± 0.7 | 20,000 |
| 58405 | `sim_M_lam1500` | C | M1000 | 56.6% ± 0.7 | 20,000 |
| 58412 | `sim_M_bel1500` | new | control | 51.6% ± 0.7 | 20,000 |
| 58412 | `sim_M_bel1500` | new | C | 58.7% ± 0.7 | 20,000 |
| 58412 | `sim_M_bel1500` | control | C | 56.1% ± 0.7 | 20,000 |

`C` is run C, `A` run A, `B` run B, `M1000` is `sim_spM1000`, `sp2` is `sp2_full1`, `control` is `sim_M_lam1500`.

## Qwen: training results

From `qw4_*` on: LoRA rank 32 and alpha 32 on all attention and MLP projections, AdamW, batch 32, one pass, 50 warm-up steps, cosine decay to 5%, lr 2e-4 for the 0.6B and a separate win-guess head at 1e-3 with loss weight 0.25. Options are shuffled in training. The 4B runs (`qw4_4b`, `qw4_smokeD`) used half of both rates: 1e-4 and 5e-4. Test: 3,000 held-out positions (72 in the first two smoke runs).

| Job | Run | Model | Training positions | Steps | Loss before (val) | Loss after (test) | Move match | Match, options reshuffled | Switch rate | Win-guess correlation | Positions/s | Peak GB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 58144 | `qw3_smoke1` | Qwen3-4B, plain | 177 | 11 | 4.241 | 5.293 | 25.0% | 20.8% | 8.3% | -0.06 | ? | ? |
| 58145 | `qw3_smoke2` | Qwen3-4B, weighted | 177 | 11 | 3.867 | 4.182 | 23.6% | 20.8% | 8.3% | -0.06 | ? | ? |
| 58149 | `qwen_fpA` | Qwen3-4B, plain | 90,618 | 5,663 | 5.559 | 1.613 | 54.7% | 54.5% | 5.7% | 0.43 | 9.54 | 43.6 |
| 58242 | `qwen_fpB_weighted` | Qwen3-4B, weighted | 90,520 | 5,657 | 1.641 | 1.793 | 56.7% | 56.9% | 9.8% | 0.38 | 9.66 | 42.8 |
| 58257 | `qwen_fpB_control3` | Qwen3-4B, plain | 90,520 | 5,657 | 1.641 | 1.589 | 56.3% | 56.5% | 8.6% | 0.35 | 9.65 | 42.8 |
| 58357 | `qw4_smokeC` | Qwen3-0.6B | 4,367 | 120 | 3.052 | 1.755 | 41.2% | 39.4% | 0.2% | 0.10 | 57.0 | 18.4 |
| 58358 | `qw4_smokeD` | Qwen3-4B | 4,367 | 120 | 3.146 | 1.768 | 40.1% | 40.2% | 0.1% | 0.09 | 16.0 | 61.8 |
| 58359 | `qw4_06b` | Qwen3-0.6B | 181,138 | 5,660 | 3.052 | 1.597 | 56.0% | 54.9% | 8.9% | 0.44 | 106.8 | 22.9 |
| 58360 | `qw4_4b` | Qwen3-4B | 181,138 | 5,660 | 3.146 | 1.584 | 57.0% | 57.0% | 9.3% | 0.41 | 29.6 | 75.8 |
| 58394 | `qw5_06b_net` | Qwen3-0.6B | 181,302 | 5,665 | 2.953 | 1.135 | 61.0% | 60.1% | 24.5% | 0.66 | 104.9 | 21.6 |
| 58395 | `qw5_06b_net1m` | Qwen3-0.6B | 1,015,788 | 31,743 | 2.953 | 0.903 | 70.2% | 70.0% | 27.7% | 0.69 | 99.2 | 21.4 |
| 58411 | `qw5_06b_relabel` | Qwen3-0.6B | 181,138 | 5,660 | 3.054 | 1.146 | 60.4% | 60.6% | 15.9% | 0.51 | 103.3 | 22.9 |
| 58418 | `qw5_06b_sharp` | Qwen3-0.6B | 181,138 | 5,660 | 3.136 | 1.184 | 56.4% | 56.3% | 9.5% | 0.49 | 107.1 | 22.9 |
| 58433 | `qw5_06b_net3m` | Qwen3-0.6B | 3,010,200 | 94,068 | 2.825 | 0.913 | 71.5% | 71.2% | 29.6% | 0.73 | 103.6 | 19.4 |
| 58437 | `qw6_06b_bot_s1` | Qwen3-0.6B | 181,138 | 5,660 | 3.052 | 1.597 | 56.0% | 56.1% | 10.2% | 0.45 | 100.0 | 20.2 |
| 58438 | `qw6_06b_net_s1` | Qwen3-0.6B | 181,138 | 5,660 | 3.054 | 1.164 | 59.6% | 59.0% | 15.8% | 0.51 | 104.5 | 20.2 |
| 58439 | `qw6_06b_bot_s2` | Qwen3-0.6B | 181,138 | 5,660 | 3.052 | 1.592 | 56.5% | 56.4% | 10.3% | 0.47 | 101.3 | 22.3 |
| 58440 | `qw6_06b_net_s2` | Qwen3-0.6B | 181,138 | 5,660 | 3.054 | 1.183 | 58.8% | 58.7% | 15.9% | 0.56 | 100.7 | 22.3 |
| 58445 | `qw6_06b_copy_s0` | Qwen3-0.6B | 181,138 | 5,660 | 3.175 | 0.814 | 73.4% | 73.1% | 8.4% | 0.46 | 105.6 | 22.9 |

Loss is cross-entropy to that run's own labels. Do not compare it between runs with different labels. "?" means the log did not print it.

## All Foul Play tests

### Pooled, 1,000-game jobs only

| Player | Bot time per move | Each 1,000-game job | Pooled (95% CI) | Games |
|---|---|---|---|---|
| sim_M_bel1500 | 0.1 s | 62.2 | **62.2%** (59.1–65.1) | 1,000 |
| sim_M_lam1500 | 0.1 s | 61.0, 59.8 | **60.4%** (58.2–62.5) | 2,000 |
| sim_M_lam500 | 0.1 s | 55.5, 56.5, 55.4 | **55.8%** (54.0–57.6) | 3,000 |
| sim_M_ctl500 | 0.1 s | 53.6, 50.8 | **52.2%** (50.0–54.4) | 2,000 |
| sim_spM1000 | 0.1 s | 49.3, 46.0, 51.1, 51.9 | **49.6%** (48.0–51.1) | 4,000 |
| sim_sp1000 | 0.1 s | 48.1, 47.6 | **47.9%** (45.7–50.0) | 2,000 |
| sim_M_small500 | 0.1 s | 47.8 | **47.8%** (44.7–50.9) | 1,000 |
| sim_sp250 | 0.1 s | 42.1, 41.3 | **41.7%** (39.6–43.9) | 2,000 |
| sp2_full1 | 0.1 s | 33.4, 35.6 | **34.5%** (32.4–36.6) | 2,000 |
| bc_full1/netS | 0.1 s | 30.2 | **30.2%** (27.4–33.1) | 1,000 |
| sp2_full1, update 2400 | 0.1 s | 29.5 | **29.5%** (26.8–32.5) | 1,000 |
| sp2_full1, update 1200 | 0.1 s | 28.2 | **28.2%** (25.5–31.1) | 1,000 |
| bc_full1/netM | 0.1 s | 28.0 | **28.0%** (25.3–30.9) | 1,000 |
| sim_spM1000 | 0.5 s | 48.9 | **48.9%** (45.8–52.0) | 1,000 |
| sim_M_bel1500 | 1 s | 59.4 | **59.4%** (56.3–62.4) | 1,000 |
| sim_M_lam1500 | 1 s | 55.2, 58.5 | **56.9%** (54.7–59.0) | 2,000 |
| sim_spM1000 | 1 s | 50.0 | **50.0%** (47.0–53.1) | 1,000 |

### Every test

| Job | Run | Player | Bot time per move | Win rate (95% CI) | Games | Retried games | Avg turns | Our ms per move |
|---|---|---|---|---|---|---|---|---|
| 58117 | `fp_smoke2` | SimpleHeuristicsPlayer | 0.1 s | 25.0% (4.6–69.9) | 4 | 0 | 20.5 | 0.1 |
| 58117 | `fp_smoke2` | net_sp2 | 0.1 s | 25.0% (4.6–69.9) | 4 | 0 | 20.8 | 0.4 |
| 58118 | `fp_full_cpu` | net_sp2 | 0.1 s | 10.5% (7.0–15.5) | 200 | 0 | 23.5 | 0.4 |
| 58118 | `fp_full_cpu` | ppo_vm_10m | 0.1 s | 4.3% (2.2–8.0) | 200 | 0 | 20.9 | 0.4 |
| 58118 | `fp_full_cpu` | SimpleHeuristicsPlayer | 0.1 s | 8.5% (5.4–13.2) | 200 | 0 | 20.4 | 0.1 |
| 58118 | `fp_full_cpu` | MaxDamage | 0.1 s | 7.0% (4.2–11.4) | 200 | 0 | 19.1 | 0.1 |
| 58118 | `fp_full_cpu` | net_sp2 | 1 s | 9.0% (5.8–13.8) | 200 | 0 | 24.8 | 0.7 |
| 58118 | `fp_full_cpu` | ppo_vm_10m | 1 s | 8.0% (5.0–12.6) | 200 | 0 | 22.1 | 0.7 |
| 58118 | `fp_full_cpu` | SimpleHeuristicsPlayer | 1 s | 12.5% (8.6–17.8) | 200 | 0 | 22.2 | 0.1 |
| 58118 | `fp_full_cpu` | MaxDamage | 1 s | 8.5% (5.4–13.2) | 200 | 0 | 20.1 | 0.1 |
| 58119 | `fp_full_qwen` | sft1000:letter | 0.1 s | 7.5% (4.6–12.0) | 200 | 0 | 19.8 | 612.6 |
| 58119 | `fp_full_qwen` | sft1000:letter | 1 s | 6.0% (3.5–10.2) | 200 | 0 | 19.8 | 58.1 |
| 58142 | `sp2_smoke1` | sp2_smoke1 | 0.1 s | 15.0% (7.1–29.1) | 40 | 0 | 24.4 | 2.4 |
| 58144 | `qw3_smoke1` | qfp_smoke:letter3 | 0.1 s | 0.0% (0.0–32.4) | 8 | 0 | 23.4 | 190.7 |
| 58145 | `qw3_smoke2` | qfp_smoke2:letter3 | 0.1 s | 25.0% (4.6–69.9) | 4 | 0 | 23.5 | 43.7 |
| 58147 | `bc_full1` | bc_full1/net1200 | 0.1 s | 22.0% (16.8–28.2) | 200 | 0 | 27.8 | 2.6 |
| 58147 | `bc_full1` | bc_full1/netS | 0.1 s | 31.5% (25.5–38.2) | 200 | 0 | 29.2 | 2.6 |
| 58147 | `bc_full1` | bc_full1/netM | 0.1 s | 27.0% (21.3–33.5) | 200 | 0 | 29.0 | 3.4 |
| 58148 | `sp2_full1` | sp2_full1 | 0.1 s | 31.5% (25.5–38.2) | 200 | 0 | 32.2 | 2.5 |
| 58149 | `qwen_fpA` | qfp_a:letter3 | 0.1 s | 16.5% (12.0–22.3) | 200 | 0 | 28.0 | 267.8 |
| 58241 | `fp_big1` | bc_full1/netS | 0.1 s | 30.2% (27.4–33.1) | 1000 | 0 | 30.9 | 2.1 |
| 58241 | `fp_big1` | sp2_full1, update 1200 | 0.1 s | 28.2% (25.5–31.1) | 1000 | 0 | 29.3 | 2.0 |
| 58241 | `fp_big1` | sp2_full1, update 2400 | 0.1 s | 29.5% (26.8–32.5) | 1000 | 0 | 29.1 | 2.0 |
| 58241 | `fp_big1` | sp2_full1 | 0.1 s | 33.4% (30.5–36.4) | 1000 | 0 | 31.3 | 2.0 |
| 58242 | `qwen_fpB_weighted` | qfp_b1:letter3 | 0.1 s | 18.0% (13.3–23.9) | 200 | 0 | 26.7 | 272.1 |
| 58257 | `qwen_fpB_control3` | qfp_b0r3:letter3 | 0.1 s | 18.2% (13.5–24.2) | 200 | 0 | 28.1 | 268.2 |
| 58283 | `fp_sim250` | sim_sp250 | 0.1 s | 42.1% (39.1–45.2) | 1000 | 1 | 31.5 | 2.1 |
| 58283 | `fp_sim250` | sp2_full1 | 0.1 s | 35.6% (32.7–38.7) | 1000 | 0 | 31.8 | 2.1 |
| 58289 | `fp_sim1000` | sim_sp1000 | 0.1 s | 48.1% (45.1–51.2) | 1000 | 0 | 33.8 | 2.1 |
| 58289 | `fp_sim1000` | sim_sp250 | 0.1 s | 41.3% (38.3–44.4) | 1000 | 0 | 32.0 | 2.1 |
| 58322 | `fp_simM1000` | sim_spM1000 | 0.1 s | 49.3% (46.3–52.4) | 1000 | 0 | 33.6 | 2.9 |
| 58322 | `fp_simM1000` | sim_sp1000 | 0.1 s | 47.6% (44.5–50.7) | 1000 | 0 | 33.6 | 2.1 |
| 58352 | `fp_long1` | sim_spM1000 | 0.5 s | 48.9% (45.8–52.0) | 1000 | 0 | 33.4 | 4.0 |
| 58352 | `fp_long1` | sim_spM1000 | 1 s | 50.0% (47.0–53.1) | 1000 | 0 | 34.3 | 4.5 |
| 58357 | `qw4_smokeC` | qs_smokeC:short | 0.1 s | 0.0% (0.0–32.4) | 8 | 0 | 18.4 | 36.9 |
| 58358 | `qw4_smokeD` | qs_smokeD:short | 0.1 s | 0.0% (0.0–32.4) | 8 | 0 | 24.0 | 46.8 |
| 58359 | `qw4_06b` | qs_06b:short | 0.1 s | 17.5% (14.4–21.1) | 500 | 0 | 27.1 | 49.5 |
| 58360 | `qw4_4b` | qs_4b:short | 0.1 s | 21.0% (17.7–24.8) | 500 | 0 | 27.7 | 75.3 |
| 58362 | `fp_M_small500` | sim_M_small500 | 0.1 s | 47.8% (44.7–50.9) | 1000 | 0 | 32.0 | 2.9 |
| 58362 | `fp_M_small500` | sim_spM1000 | 0.1 s | 46.0% (42.9–49.1) | 1000 | 0 | 32.2 | 2.8 |
| 58364 | `fp_M_ctl500` | sim_M_ctl500 | 0.1 s | 53.6% (50.5–56.7) | 1000 | 0 | 34.4 | 2.9 |
| 58364 | `fp_M_ctl500` | sim_spM1000 | 0.1 s | 51.1% (48.1–54.2) | 1000 | 2 | 33.8 | 2.8 |
| 58394 | `qw5_06b_net` | qs_06b_net:short | 0.1 s | 30.9% (27.0–35.1) | 500 | 0 | 28.0 | 42.7 |
| 58395 | `qw5_06b_net1m` | qs_06b_net1m:short | 0.1 s | 40.3% (36.1–44.7) | 500 | 0 | 29.9 | 42.8 |
| 58396 | `fp_M_lam500` | sim_M_lam500 | 0.1 s | 55.5% (52.5–58.6) | 1000 | 0 | 34.5 | 3.0 |
| 58396 | `fp_M_lam500` | sim_spM1000 | 0.1 s | 51.9% (48.9–55.0) | 1000 | 0 | 33.8 | 2.9 |
| 58396 | `fp_M_lam500` | sim_M_ctl500 | 0.1 s | 50.8% (47.8–53.9) | 1000 | 0 | 33.4 | 2.9 |
| 58406 | `fp_M_lam1500` | sim_M_lam1500 | 0.1 s | 61.0% (57.9–63.9) | 1000 | 0 | 34.3 | 3.0 |
| 58406 | `fp_M_lam1500` | sim_M_lam500 | 0.1 s | 56.5% (53.4–59.5) | 1000 | 0 | 32.3 | 2.8 |
| 58411 | `qw5_06b_relabel` | qs_06b_relabel:short | 0.1 s | 28.8% (25.0–32.9) | 500 | 0 | 29.8 | 46.8 |
| 58413 | `fp_M_bel1500` | sim_M_bel1500 | 0.1 s | 62.2% (59.1–65.1) | 1000 | 1 | 33.8 | 4.6 |
| 58413 | `fp_M_bel1500` | sim_M_lam1500 | 0.1 s | 59.8% (56.7–62.7) | 1000 | 0 | 34.1 | 2.9 |
| 58413 | `fp_M_bel1500` | sim_M_lam500 | 0.1 s | 55.4% (52.4–58.5) | 1000 | 0 | 33.7 | 2.9 |
| 58418 | `qw5_06b_sharp` | qs_06b_sharp:short | 0.1 s | 21.2% (17.8–25.0) | 500 | 0 | 28.5 | 46.9 |
| 58422 | `fp_long2` | sim_M_lam1500 | 1 s | 55.2% (52.2–58.3) | 1000 | 0 | 35.3 | 4.5 |
| 58433 | `qw5_06b_net3m` | qs_06b_net3m:short | 0.1 s | 52.6% (48.2–56.9) | 500 | 0 | 32.5 | 47.2 |
| 58437 | `qw6_06b_bot_s1` | qs_06b_bot_s1:short | 0.1 s | 18.7% (15.5–22.4) | 500 | 0 | 27.5 | 45.8 |
| 58438 | `qw6_06b_net_s1` | qs_06b_net_s1:short | 0.1 s | 28.2% (24.4–32.3) | 500 | 0 | 29.3 | 44.6 |
| 58439 | `qw6_06b_bot_s2` | qs_06b_bot_s2:short | 0.1 s | 22.1% (18.7–25.9) | 500 | 0 | 28.0 | 45.1 |
| 58440 | `qw6_06b_net_s2` | qs_06b_net_s2:short | 0.1 s | 29.9% (26.1–34.1) | 500 | 0 | 27.9 | 44.3 |
| 58443 | `fp_M_bel1500_1s` | sim_M_bel1500 | 1 s | 59.4% (56.3–62.4) | 1000 | 1 | 35.9 | 6.2 |
| 58443 | `fp_M_bel1500_1s` | sim_M_lam1500 | 1 s | 58.5% (55.4–61.5) | 1000 | 0 | 35.2 | 4.2 |
| 58445 | `qw6_06b_copy_s0` | qs_06b_copy_s0:short | 0.1 s | 21.5% (18.1–25.3) | 500 | 0 | 26.2 | 44.6 |
| 58446 | `fp_copynet` | bc_full1/netM | 0.1 s | 28.0% (25.3–30.9) | 1000 | 0 | 29.6 | 2.8 |
| 58551 | `qwen_showcase1` | qs_06b_net3m:short | 1 s | 52.2% (45.4–59.1) | 200 | 0 | 33.6 | 37.9 |
| 58708 | `know_main1` | know_main1/E_s0 | 0.1 s | 24.6% (21.0–28.6) | 500 | 0 | 28.6 | 4.2 |
| 58708 | `know_main1` | know_main1/D_s0 | 0.1 s | 16.2% (13.2–19.7) | 500 | 0 | 26.1 | 24.8 |
| 58708 | `know_main1` | know_main1/A_s0 | 0.1 s | 27.4% (23.7–31.5) | 500 | 0 | 29.5 | 24.7 |
| 58708 | `know_main1` | know_main1/B_s0 | 0.1 s | 29.4% (25.6–33.5) | 500 | 0 | 30.3 | 24.5 |
| 58708 | `know_main1` | know_main1/C_s0 | 0.1 s | 1.0% (0.4–2.3) | 500 | 0 | 21.2 | 24.5 |
| 58708 | `know_main1` | know_main1/E_s1 | 0.1 s | 13.6% (10.9–16.9) | 500 | 0 | 25.8 | 4.1 |
| 58708 | `know_main1` | know_main1/D_s1 | 0.1 s | 12.0% (9.4–15.1) | 500 | 0 | 23.4 | 24.5 |
| 58708 | `know_main1` | know_main1/A_s1 | 0.1 s | 30.1% (26.2–34.3) | 500 | 0 | 29.6 | 24.3 |
| 58708 | `know_main1` | know_main1/B_s1 | 0.1 s | 27.5% (23.8–31.6) | 500 | 0 | 28.9 | 24.7 |
| 58708 | `know_main1` | know_main1/C_s1 | 0.1 s | 0.4% (0.1–1.4) | 500 | 0 | 20.9 | 24.0 |
| 58708 | `know_main1` | know_main1/E_s2 | 0.1 s | 21.5% (18.1–25.3) | 500 | 0 | 29.4 | 4.1 |
| 58708 | `know_main1` | know_main1/D_s2 | 0.1 s | 10.8% (8.4–13.8) | 500 | 0 | 22.2 | 24.9 |
| 58708 | `know_main1` | know_main1/A_s2 | 0.1 s | 30.9% (27.0–35.1) | 500 | 0 | 29.3 | 24.4 |
| 58708 | `know_main1` | know_main1/B_s2 | 0.1 s | 35.6% (31.5–39.9) | 500 | 0 | 29.8 | 24.2 |
| 58708 | `know_main1` | know_main1/C_s2 | 0.1 s | 0.8% (0.3–2.0) | 500 | 0 | 21.6 | 24.3 |
| 58777 | `know_big_c1` | know_big_c1/C | 0.1 s | 23.1% (19.6–27.0) | 500 | 1 | 29.3 | 20.3 |
| 58778 | `know_big_ae1` | know_big_ae1/E (leaked input) | 0.1 s | 36.3% (32.2–40.6) | 500 | 0 | 32.2 | 4.0 |
| 58778 | `know_big_ae1` | know_big_ae1/A | 0.1 s | 57.2% (52.8–61.5) | 500 | 0 | 33.2 | 19.6 |
| 58809 | `know_eval_ae1` | know_big_ae1/A | 0.1 s | 55.3% (53.1–57.5) | 2000 | 0 | 33.1 | 21.0 |
| 58809 | `know_eval_ae1` | know_big_ae1/E (leaked input) | 0.1 s | 39.8% (37.7–42.0) | 2000 | 0 | 32.9 | 4.6 |
| 58810 | `know_eval_oc1` | qs_06b_net3m:short | 0.1 s | 51.7% (49.5–53.9) | 2000 | 0 | 32.9 | 45.1 |
| 58810 | `know_eval_oc1` | know_big_c1/C | 0.1 s | 20.0% (18.3–21.8) | 2000 | 1 | 28.7 | 20.4 |
| 58827 | `know_rep_s1` | know_rep_s1/E (leaked input) | 0.1 s | 41.8% (39.6–44.0) | 2000 | 1 | 31.7 | 4.3 |
| 58827 | `know_rep_s1` | know_rep_s1/A | 0.1 s | 56.1% (53.9–58.3) | 2000 | 0 | 33.4 | 20.8 |
| 58827 | `know_rep_s1` | know_rep_s1/C | 0.1 s | 15.1% (13.6–16.8) | 2000 | 0 | 26.4 | 20.7 |
| 58838 | `know_efix1` | know_efix1/E_s0 | 0.1 s | 38.9% (36.8–41.1) | 2000 | 1 | 32.7 | 4.3 |
| 58838 | `know_efix1` | know_efix1/E_s1 | 0.1 s | 39.4% (37.3–41.5) | 2000 | 0 | 32.3 | 4.3 |
| 58838 | `know_efix1` | know_efix1/E_s2 | 0.1 s | 42.3% (40.1–44.5) | 2000 | 0 | 32.7 | 4.2 |
| 58839 | `know_rep_s2b` | know_rep_s2b/A | 0.1 s | 55.5% (53.4–57.7) | 2000 | 0 | 34.0 | 20.8 |
| 58840 | `know_d3m1` | know_d3m1/D_s0 | 0.1 s | 16.2% (14.6–17.8) | 2000 | 0 | 27.4 | 21.0 |
| 58841 | `know_swap1` | know_swap1/A_swap_s0 | 0.1 s | 55.8% (53.6–57.9) | 2000 | 0 | 34.9 | 21.0 |
| 58844 | `know_sheet1` | know_sheet1/A_screen_s0 | 0.1 s | 24.7% (22.1–27.5) | 1000 | 0 | 27.3 | 20.8 |
| 58844 | `know_sheet1` | know_sheet1/A_sheet_s0 | 0.1 s | 23.4% (20.9–26.1) | 1000 | 0 | 28.8 | 20.6 |
| 58844 | `know_sheet1` | know_sheet1/A_sheet6_s0 | 0.1 s | 24.4% (21.9–27.2) | 1000 | 0 | 28.2 | 21.0 |
| 58844 | `know_sheet1` | know_sheet1/A_screen_s1 | 0.1 s | 24.3% (21.7–27.1) | 1000 | 0 | 28.4 | 20.5 |
| 58844 | `know_sheet1` | know_sheet1/A_sheet_s1 | 0.1 s | 23.4% (20.9–26.1) | 1000 | 0 | 27.6 | 20.5 |
| 58844 | `know_sheet1` | know_sheet1/A_sheet6_s1 | 0.1 s | 24.8% (22.2–27.6) | 1000 | 0 | 28.0 | 20.9 |

From 58708 on, scores count a draw as half a win, as above. "Leaked input" marks tests of the small net that could still see damage estimates by mistake. Two 2-game checks in `know_timing1` are left out.

"Retried games" are failed attempts that were played again. "Our ms per move" includes waiting for other games in the batch.

## All benchmark games

Against scripted bots and older nets on the real Showdown server. `:letter`, `:letter2`, `:letter3` and `:short` are text formats for Qwen. In `fair1`, four of the six variants were benchmarked.

| Job | Run | Player | Opponent | Score (95% CI) | Games | Ties | Avg turns |
|---|---|---|---|---|---|---|---|
| 58053 | `games_smoke1` (smoke) | MaxDamage | MaxBasePowerPlayer | 50.0% (18.8–81.2) | 6 | 0 | 19.0 |
| 58053 | `games_smoke1` (smoke) | MaxDamage | RandomPlayer | 100.0% (61.0–100.0) | 6 | 0 | 22.3 |
| 58053 | `games_smoke1` (smoke) | MaxDamage | SimpleHeuristicsPlayer | 16.7% (3.0–56.4) | 6 | 0 | 14.8 |
| 58053 | `games_smoke1` (smoke) | base4b:letter | MaxBasePowerPlayer | 83.3% (43.6–97.0) | 6 | 0 | 22.3 |
| 58053 | `games_smoke1` (smoke) | base4b:letter | RandomPlayer | 100.0% (61.0–100.0) | 6 | 0 | 22.3 |
| 58053 | `games_smoke1` (smoke) | base4b:letter | SimpleHeuristicsPlayer | 0.0% (0.0–39.0) | 6 | 0 | 14.7 |
| 58053 | `games_smoke1` (smoke) | base4b:letter2 | MaxBasePowerPlayer | 16.7% (3.0–56.4) | 6 | 0 | 22.3 |
| 58053 | `games_smoke1` (smoke) | base4b:letter2 | RandomPlayer | 91.7% (51.7–99.1) | 6 | 1 | 36.8 |
| 58053 | `games_smoke1` (smoke) | base4b:letter2 | SimpleHeuristicsPlayer | 16.7% (3.0–56.4) | 6 | 0 | 19.2 |
| 58053 | `games_smoke1` (smoke) | ppo_vm_10m | MaxBasePowerPlayer | 66.7% (30.0–90.3) | 6 | 0 | 18.3 |
| 58053 | `games_smoke1` (smoke) | ppo_vm_10m | RandomPlayer | 100.0% (61.0–100.0) | 6 | 0 | 25.8 |
| 58053 | `games_smoke1` (smoke) | ppo_vm_10m | SimpleHeuristicsPlayer | 66.7% (30.0–90.3) | 6 | 0 | 17.0 |
| 58053 | `games_smoke1` (smoke_run3) | run3:json | RandomPlayer | 100.0% (51.0–100.0) | 4 | 0 | 46.8 |
| 58056 | `games_full1` (main) | MaxBasePowerPlayer | MaxBasePowerPlayer | 45.5% (38.7–52.4) | 200 | 4 | 21.0 |
| 58056 | `games_full1` (main) | MaxBasePowerPlayer | RandomPlayer | 89.8% (84.8–93.2) | 200 | 1 | 31.4 |
| 58056 | `games_full1` (main) | MaxBasePowerPlayer | SimpleHeuristicsPlayer | 13.5% (9.4–18.9) | 200 | 2 | 18.2 |
| 58056 | `games_full1` (main) | MaxDamage | MaxBasePowerPlayer | 72.2% (65.7–78.0) | 200 | 3 | 18.6 |
| 58056 | `games_full1` (main) | MaxDamage | RandomPlayer | 97.0% (93.6–98.6) | 200 | 2 | 25.8 |
| 58056 | `games_full1` (main) | MaxDamage | SimpleHeuristicsPlayer | 32.0% (25.9–38.8) | 200 | 6 | 17.4 |
| 58056 | `games_full1` (main) | SimpleHeuristicsPlayer | MaxBasePowerPlayer | 86.5% (81.1–90.6) | 200 | 0 | 18.7 |
| 58056 | `games_full1` (main) | SimpleHeuristicsPlayer | RandomPlayer | 97.8% (94.6–99.1) | 200 | 1 | 23.6 |
| 58056 | `games_full1` (main) | SimpleHeuristicsPlayer | SimpleHeuristicsPlayer | 52.8% (45.8–59.6) | 200 | 5 | 17.5 |
| 58056 | `games_full1` (main) | base4b:letter | MaxBasePowerPlayer | 56.8% (49.8–63.4) | 200 | 3 | 23.2 |
| 58056 | `games_full1` (main) | base4b:letter | RandomPlayer | 94.5% (90.4–96.9) | 200 | 0 | 30.5 |
| 58056 | `games_full1` (main) | base4b:letter | SimpleHeuristicsPlayer | 18.5% (13.7–24.5) | 200 | 2 | 19.7 |
| 58056 | `games_full1` (main) | base4b:letter2 | MaxBasePowerPlayer | 41.8% (35.1–48.7) | 200 | 1 | 27.0 |
| 58056 | `games_full1` (main) | base4b:letter2 | RandomPlayer | 73.8% (67.2–79.4) | 200 | 1 | 37.0 |
| 58056 | `games_full1` (main) | base4b:letter2 | SimpleHeuristicsPlayer | 12.2% (8.4–17.5) | 200 | 3 | 23.0 |
| 58056 | `games_full1` (main) | ppo_vm_10m | MaxBasePowerPlayer | 84.5% (78.8–88.9) | 200 | 4 | 18.7 |
| 58056 | `games_full1` (main) | ppo_vm_10m | RandomPlayer | 96.0% (92.3–98.0) | 200 | 0 | 25.8 |
| 58056 | `games_full1` (main) | ppo_vm_10m | SimpleHeuristicsPlayer | 40.2% (33.7–47.2) | 200 | 5 | 17.7 |
| 58056 | `games_full1` (run3) | run3:json | RandomPlayer | 54.0% (40.4–67.0) | 50 | 0 | 47.0 |
| 58056 | `games_full1` (run3) | run3:json | SimpleHeuristicsPlayer | 4.0% (1.1–13.5) | 50 | 0 | 25.7 |
| 58095 | `games_sft1` (h2h) | sft1000:letter | ppo_vm_10m | 43.0% (36.3–49.9) | 200 | 6 | 18.6 |
| 58095 | `games_sft1` (h2h) | sft1000:letter | sft_memo1/small1000 | 48.5% (41.7–55.4) | 200 | 4 | 17.6 |
| 58095 | `games_sft1` (main) | sft_memo1/small100 | MaxBasePowerPlayer | 64.2% (57.4–70.6) | 200 | 3 | 21.0 |
| 58095 | `games_sft1` (main) | sft_memo1/small100 | RandomPlayer | 96.0% (92.3–98.0) | 200 | 0 | 27.7 |
| 58095 | `games_sft1` (main) | sft_memo1/small100 | SimpleHeuristicsPlayer | 24.5% (19.1–30.9) | 200 | 4 | 18.6 |
| 58095 | `games_sft1` (main) | sft_memo1/small1000 | MaxBasePowerPlayer | 77.2% (71.0–82.5) | 200 | 5 | 19.4 |
| 58095 | `games_sft1` (main) | sft_memo1/small1000 | RandomPlayer | 96.0% (92.3–98.0) | 200 | 0 | 25.6 |
| 58095 | `games_sft1` (main) | sft_memo1/small1000 | SimpleHeuristicsPlayer | 34.2% (28.0–41.1) | 200 | 5 | 18.2 |
| 58095 | `games_sft1` (main) | sft1000:letter | MaxBasePowerPlayer | 80.8% (74.7–85.6) | 200 | 3 | 18.7 |
| 58095 | `games_sft1` (main) | sft1000:letter | RandomPlayer | 97.0% (93.6–98.6) | 200 | 0 | 24.9 |
| 58095 | `games_sft1` (main) | sft1000:letter | SimpleHeuristicsPlayer | 37.2% (30.8–44.1) | 200 | 5 | 17.4 |
| 58095 | `games_sft1` (main) | sft100:letter | MaxBasePowerPlayer | 73.5% (67.0–79.1) | 200 | 6 | 19.7 |
| 58095 | `games_sft1` (main) | sft100:letter | RandomPlayer | 98.2% (95.3–99.4) | 200 | 1 | 25.9 |
| 58095 | `games_sft1` (main) | sft100:letter | SimpleHeuristicsPlayer | 36.2% (29.9–43.1) | 200 | 3 | 17.0 |
| 58103 | `net_sp2` | net_sp2 | MaxBasePowerPlayer | 84.2% (78.6–88.6) | 200 | 3 | 18.2 |
| 58103 | `net_sp2` | net_sp2 | RandomPlayer | 97.0% (93.6–98.6) | 200 | 0 | 26.0 |
| 58103 | `net_sp2` | net_sp2 | SimpleHeuristicsPlayer | 55.2% (48.3–62.0) | 200 | 5 | 18.5 |
| 58103 | `net_sp2` | net_sp2 | ppo_vm_10m | 64.2% (57.4–70.6) | 200 | 5 | 19.6 |
| 58134 | `fair1` | fair1/base_100 | MaxBasePowerPlayer | 66.0% (59.2–72.2) | 200 | 4 | 21.7 |
| 58134 | `fair1` | fair1/base_100 | SimpleHeuristicsPlayer | 24.0% (18.6–30.4) | 200 | 8 | 18.6 |
| 58134 | `fair1` | fair1/base_1000 | MaxBasePowerPlayer | 83.2% (77.5–87.8) | 200 | 3 | 18.8 |
| 58134 | `fair1` | fair1/base_1000 | SimpleHeuristicsPlayer | 39.0% (32.5–45.9) | 200 | 2 | 18.1 |
| 58134 | `fair1` | fair1/base_shuffle_100 | MaxBasePowerPlayer | 72.2% (65.7–78.0) | 200 | 7 | 19.6 |
| 58134 | `fair1` | fair1/base_shuffle_100 | SimpleHeuristicsPlayer | 30.0% (24.1–36.7) | 200 | 6 | 17.1 |
| 58134 | `fair1` | fair1/base_shuffle_1000 | MaxBasePowerPlayer | 85.5% (80.0–89.7) | 200 | 6 | 19.6 |
| 58134 | `fair1` | fair1/base_shuffle_1000 | SimpleHeuristicsPlayer | 44.5% (37.8–51.4) | 200 | 6 | 18.2 |
| 58134 | `fair1` | fair1/base_types_shuffle_100 | MaxBasePowerPlayer | 77.0% (70.7–82.3) | 200 | 4 | 19.1 |
| 58134 | `fair1` | fair1/base_types_shuffle_100 | SimpleHeuristicsPlayer | 39.0% (32.5–45.9) | 200 | 8 | 18.5 |
| 58134 | `fair1` | fair1/base_types_shuffle_1000 | MaxBasePowerPlayer | 83.2% (77.5–87.8) | 200 | 3 | 19.0 |
| 58134 | `fair1` | fair1/base_types_shuffle_1000 | SimpleHeuristicsPlayer | 42.2% (35.6–49.2) | 200 | 7 | 17.4 |
| 58134 | `fair1` | fair1/shared_types_100 | MaxBasePowerPlayer | 78.2% (72.0–83.4) | 200 | 5 | 18.6 |
| 58134 | `fair1` | fair1/shared_types_100 | SimpleHeuristicsPlayer | 45.0% (38.3–51.9) | 200 | 4 | 18.5 |
| 58134 | `fair1` | fair1/shared_types_1000 | MaxBasePowerPlayer | 82.5% (76.6–87.1) | 200 | 6 | 19.0 |
| 58134 | `fair1` | fair1/shared_types_1000 | SimpleHeuristicsPlayer | 51.2% (44.4–58.1) | 200 | 1 | 17.6 |
| 58141 | `bc_partial1` | bc_partial1/bc_small | MaxBasePowerPlayer | 88.7% (83.5–92.4) | 199 | 1 | 20.8 |
| 58141 | `bc_partial1` | bc_partial1/bc_small | SimpleHeuristicsPlayer | 56.6% (49.6–63.3) | 198 | 4 | 20.1 |
| 58141 | `bc_partial1` | bc_partial1/bc_small | net_sp2 | 49.2% (42.4–56.2) | 198 | 1 | 20.1 |
| 58142 | `sp2_smoke1` | sp2_smoke1 | MaxBasePowerPlayer | 95.0% (83.5–98.6) | 40 | 0 | 17.1 |
| 58142 | `sp2_smoke1` | sp2_smoke1 | SimpleHeuristicsPlayer | 72.5% (57.2–83.9) | 40 | 2 | 18.3 |
| 58142 | `sp2_smoke1` | sp2_smoke1 | net_sp2 | 62.5% (47.0–75.8) | 40 | 0 | 21.1 |
| 58142 | `sp2_smoke1` | sp2_smoke1 | bc_partial1/bc_small | 62.5% (47.0–75.8) | 40 | 0 | 21.5 |
| 58144 | `qw3_smoke1` | qfp_smoke:letter3 | MaxBasePowerPlayer | 37.5% (13.7–69.4) | 8 | 0 | 19.1 |
| 58144 | `qw3_smoke1` | qfp_smoke:letter3 | SimpleHeuristicsPlayer | 25.0% (7.1–59.1) | 8 | 0 | 26.0 |
| 58144 | `qw3_smoke1` | qfp_smoke:letter3 | bc_partial1/bc_small | 12.5% (2.2–47.1) | 8 | 0 | 23.0 |
| 58145 | `qw3_smoke2` | qfp_smoke2:letter3 | MaxBasePowerPlayer | 50.0% (15.0–85.0) | 4 | 0 | 31.8 |
| 58145 | `qw3_smoke2` | qfp_smoke2:letter3 | SimpleHeuristicsPlayer | 0.0% (0.0–49.0) | 4 | 0 | 28.8 |
| 58145 | `qw3_smoke2` | qfp_smoke2:letter3 | bc_partial1/bc_small | 0.0% (0.0–49.0) | 4 | 0 | 24.8 |
| 58147 | `bc_full1` | bc_full1/net1200 | MaxBasePowerPlayer | 95.0% (91.0–97.3) | 200 | 2 | 18.8 |
| 58147 | `bc_full1` | bc_full1/net1200 | SimpleHeuristicsPlayer | 79.2% (73.1–84.3) | 200 | 3 | 20.2 |
| 58147 | `bc_full1` | bc_full1/net1200 | net_sp2 | 76.2% (69.9–81.6) | 200 | 1 | 22.2 |
| 58147 | `bc_full1` | bc_full1/netM | MaxBasePowerPlayer | 97.5% (94.3–98.9) | 200 | 0 | 17.6 |
| 58147 | `bc_full1` | bc_full1/netM | SimpleHeuristicsPlayer | 85.0% (79.4–89.3) | 200 | 0 | 20.0 |
| 58147 | `bc_full1` | bc_full1/netM | net_sp2 | 81.0% (75.0–85.8) | 200 | 2 | 22.3 |
| 58147 | `bc_full1` | bc_full1/netS | MaxBasePowerPlayer | 95.5% (91.7–97.6) | 200 | 0 | 18.1 |
| 58147 | `bc_full1` | bc_full1/netS | SimpleHeuristicsPlayer | 85.0% (79.4–89.3) | 200 | 0 | 20.6 |
| 58147 | `bc_full1` | bc_full1/netS | net_sp2 | 83.8% (78.0–88.2) | 200 | 1 | 23.4 |
| 58148 | `sp2_full1` | sp2_full1 | MaxBasePowerPlayer | 99.0% (96.4–99.7) | 200 | 0 | 18.8 |
| 58148 | `sp2_full1` | sp2_full1 | SimpleHeuristicsPlayer | 87.5% (82.2–91.4) | 200 | 2 | 19.5 |
| 58148 | `sp2_full1` | sp2_full1 | net_sp2 | 85.0% (79.4–89.3) | 200 | 0 | 23.4 |
| 58148 | `sp2_full1` | sp2_full1 | bc_full1/netS | 57.5% (50.6–64.1) | 200 | 0 | 31.0 |
| 58149 | `qwen_fpA` | qfp_a:letter3 | MaxBasePowerPlayer | 95.8% (92.0–97.8) | 200 | 1 | 17.5 |
| 58149 | `qwen_fpA` | qfp_a:letter3 | SimpleHeuristicsPlayer | 71.0% (64.4–76.8) | 200 | 4 | 19.9 |
| 58149 | `qwen_fpA` | qfp_a:letter3 | bc_full1/net1200 | 41.8% (35.1–48.7) | 200 | 5 | 27.0 |
| 58242 | `qwen_fpB_weighted` | qfp_b1:letter3 | MaxBasePowerPlayer | 96.0% (92.3–98.0) | 200 | 0 | 17.3 |
| 58242 | `qwen_fpB_weighted` | qfp_b1:letter3 | SimpleHeuristicsPlayer | 75.2% (68.8–80.7) | 200 | 3 | 19.7 |
| 58242 | `qwen_fpB_weighted` | qfp_b1:letter3 | bc_full1/net1200 | 47.2% (40.4–54.2) | 200 | 5 | 26.3 |
| 58257 | `qwen_fpB_control3` | qfp_b0r3:letter3 | MaxBasePowerPlayer | 96.0% (92.3–98.0) | 200 | 2 | 17.2 |
| 58257 | `qwen_fpB_control3` | qfp_b0r3:letter3 | SimpleHeuristicsPlayer | 74.5% (68.0–80.0) | 200 | 4 | 20.0 |
| 58257 | `qwen_fpB_control3` | qfp_b0r3:letter3 | bc_full1/net1200 | 55.0% (48.1–61.7) | 200 | 2 | 25.7 |
| 58357 | `qw4_smokeC` | qs_smokeC:short | MaxBasePowerPlayer | 75.0% (40.9–92.9) | 8 | 0 | 19.2 |
| 58358 | `qw4_smokeD` | qs_smokeD:short | MaxBasePowerPlayer | 75.0% (40.9–92.9) | 8 | 0 | 15.4 |
| 58359 | `qw4_06b` | qs_06b:short | MaxBasePowerPlayer | 94.7% (92.4–96.3) | 500 | 1 | 18.4 |
| 58359 | `qw4_06b` | qs_06b:short | SimpleHeuristicsPlayer | 77.6% (73.7–81.0) | 500 | 6 | 21.0 |
| 58359 | `qw4_06b` | qs_06b:short | bc_full1/net1200 | 48.7% (44.3–53.1) | 500 | 5 | 27.6 |
| 58360 | `qw4_4b` | qs_4b:short | MaxBasePowerPlayer | 96.1% (94.0–97.5) | 500 | 1 | 18.4 |
| 58360 | `qw4_4b` | qs_4b:short | SimpleHeuristicsPlayer | 76.8% (72.9–80.3) | 500 | 6 | 21.0 |
| 58360 | `qw4_4b` | qs_4b:short | bc_full1/net1200 | 48.1% (43.8–52.5) | 500 | 3 | 27.6 |
| 58394 | `qw5_06b_net` | qs_06b_net:short | MaxBasePowerPlayer | 97.1% (95.2–98.2) | 500 | 1 | 18.4 |
| 58394 | `qw5_06b_net` | qs_06b_net:short | SimpleHeuristicsPlayer | 84.5% (81.1–87.4) | 500 | 3 | 19.7 |
| 58394 | `qw5_06b_net` | qs_06b_net:short | bc_full1/net1200 | 63.1% (58.8–67.2) | 500 | 3 | 27.0 |
| 58395 | `qw5_06b_net1m` | qs_06b_net1m:short | MaxBasePowerPlayer | 98.3% (96.7–99.1) | 500 | 1 | 18.0 |
| 58395 | `qw5_06b_net1m` | qs_06b_net1m:short | SimpleHeuristicsPlayer | 89.3% (86.3–91.7) | 500 | 7 | 20.3 |
| 58395 | `qw5_06b_net1m` | qs_06b_net1m:short | bc_full1/net1200 | 76.6% (72.7–80.1) | 500 | 4 | 28.2 |
| 58411 | `qw5_06b_relabel` | qs_06b_relabel:short | MaxBasePowerPlayer | 96.2% (94.1–97.6) | 500 | 0 | 18.2 |
| 58411 | `qw5_06b_relabel` | qs_06b_relabel:short | SimpleHeuristicsPlayer | 83.5% (80.0–86.5) | 500 | 9 | 20.2 |
| 58411 | `qw5_06b_relabel` | qs_06b_relabel:short | bc_full1/net1200 | 62.4% (58.1–66.5) | 500 | 8 | 26.5 |
| 58418 | `qw5_06b_sharp` | qs_06b_sharp:short | MaxBasePowerPlayer | 95.1% (92.8–96.7) | 500 | 3 | 18.4 |
| 58418 | `qw5_06b_sharp` | qs_06b_sharp:short | SimpleHeuristicsPlayer | 78.8% (75.0–82.2) | 500 | 4 | 20.9 |
| 58418 | `qw5_06b_sharp` | qs_06b_sharp:short | bc_full1/net1200 | 47.2% (42.9–51.6) | 500 | 4 | 27.9 |
| 58433 | `qw5_06b_net3m` | qs_06b_net3m:short | MaxBasePowerPlayer | 99.2% (98.0–99.7) | 500 | 0 | 20.1 |
| 58433 | `qw5_06b_net3m` | qs_06b_net3m:short | SimpleHeuristicsPlayer | 91.7% (89.0–93.8) | 500 | 5 | 22.3 |
| 58433 | `qw5_06b_net3m` | qs_06b_net3m:short | bc_full1/net1200 | 82.4% (78.8–85.5) | 500 | 0 | 28.9 |
| 58437 | `qw6_06b_bot_s1` | qs_06b_bot_s1:short | MaxBasePowerPlayer | 96.4% (94.4–97.7) | 500 | 2 | 18.6 |
| 58437 | `qw6_06b_bot_s1` | qs_06b_bot_s1:short | SimpleHeuristicsPlayer | 79.8% (76.1–83.1) | 500 | 2 | 20.9 |
| 58437 | `qw6_06b_bot_s1` | qs_06b_bot_s1:short | bc_full1/net1200 | 49.6% (45.2–54.0) | 500 | 10 | 27.9 |
| 58438 | `qw6_06b_net_s1` | qs_06b_net_s1:short | MaxBasePowerPlayer | 96.9% (95.0–98.1) | 500 | 1 | 19.0 |
| 58438 | `qw6_06b_net_s1` | qs_06b_net_s1:short | SimpleHeuristicsPlayer | 84.1% (80.6–87.0) | 500 | 5 | 20.6 |
| 58438 | `qw6_06b_net_s1` | qs_06b_net_s1:short | bc_full1/net1200 | 59.9% (55.5–64.1) | 500 | 3 | 27.5 |
| 58439 | `qw6_06b_bot_s2` | qs_06b_bot_s2:short | MaxBasePowerPlayer | 95.6% (93.4–97.1) | 500 | 0 | 17.6 |
| 58439 | `qw6_06b_bot_s2` | qs_06b_bot_s2:short | SimpleHeuristicsPlayer | 77.7% (73.8–81.1) | 500 | 5 | 20.4 |
| 58439 | `qw6_06b_bot_s2` | qs_06b_bot_s2:short | bc_full1/net1200 | 50.7% (46.3–55.1) | 500 | 3 | 27.7 |
| 58440 | `qw6_06b_net_s2` | qs_06b_net_s2:short | MaxBasePowerPlayer | 96.0% (93.9–97.4) | 500 | 0 | 18.7 |
| 58440 | `qw6_06b_net_s2` | qs_06b_net_s2:short | SimpleHeuristicsPlayer | 84.1% (80.6–87.0) | 500 | 3 | 20.7 |
| 58440 | `qw6_06b_net_s2` | qs_06b_net_s2:short | bc_full1/net1200 | 64.7% (60.4–68.8) | 500 | 7 | 27.3 |
| 58445 | `qw6_06b_copy_s0` | qs_06b_copy_s0:short | MaxBasePowerPlayer | 95.6% (93.4–97.1) | 500 | 0 | 18.1 |
| 58445 | `qw6_06b_copy_s0` | qs_06b_copy_s0:short | SimpleHeuristicsPlayer | 77.4% (73.5–80.8) | 500 | 4 | 19.6 |
| 58445 | `qw6_06b_copy_s0` | qs_06b_copy_s0:short | bc_full1/net1200 | 48.5% (44.1–52.9) | 500 | 9 | 27.4 |

## Failures and what caused them

| Run | What happened | Fix |
|---|---|---|
| `smoke1` | Python environment path did not exist | New environment |
| `data_smoke1` | Assertion: number of options differed from number of legal actions; all 8 games failed, 32 failed attempts | Fixed, checked in `data_smoke2` |
| `net_sp1` | StallError after 4m 39s: servers rebuilt a shared Showdown folder at the same time | Private copy per job, no rebuild at start |
| `fp_smoke1` | `'str' object has no attribute 'parent'` | Pass a path object |
| `bc_partial1` | `KeyError: 'priority'` in 5 of 600 benchmark games | Fixed before `bc_full1`, which had no errors |
| `sim_view1` | `KeyError: 'frisk'` in the ability table | Fixed before `sim_view2` |
| `sim_train0` | Too slow, cancelled by us after 12 min | Different table lookup, found with `sim_prof1` |
| `qwen_fpB_control`, `_control2` | Cancelled by us. The logs give no reason; both ended seconds before a simulator check started | Finished as `qwen_fpB_control3` |
| `qw4_smokeA`, `qw4_smokeB` | TypeError from a numpy boolean in `text_short.py` | Fixed, checked in `smokeC` and `smokeD` |
| `know_check1` | Cancelled by us: the names-only inputs held too little to learn from | Back to the earlier inputs |
| `know_speed1` | `No available kernel`: flash attention does not accept an explicit mask | Pass no mask; padding is on the right, so none is needed |
| `know_big_ae1`, `know_rep_s1` (small net only) | The small net could still see damage estimates: the code blanked a copy of the array | Fixed, tested, and rerun as `know_efix1` |

## Known gaps

- **Single training runs.** Three seeds exist for the two teacher arms, for the five round 1 models, and for the small net and pretrained qwen at 3M. Every net in the GPU family, the swapped-names run, D at 3M and the other qwen arms are one run.
- **Blank models may be under-tuned,** so the gap to pretrained qwen could be smaller than it looks.
- **The best qwen has not been tested with Foul Play at 1 s.** The earlier LoRA version has, over 200 games.
- **Copies outside the repository:** superseded experiment scripts, checkpoints, data and raw logs.
- **Code version per job was not recorded.** The scripts were edited between runs. The committed code is the final version.
- **After moving the code into this repository,** the CPU tests pass, but the Slurm scripts and the 99.8% Showdown check have not been run again.
- **`gen4.json`:** the script that produced the final rules table was not found.
- **No comparison with Metamon** or other published agents yet.