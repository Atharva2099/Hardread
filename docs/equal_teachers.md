# Same strength, different teachers: distilling two game-playing teachers into Qwen3

Written 2026-12-25 from the code and job logs. Status: internal, unpublished. Updated 2026-12-26 with repeat runs (three training runs for each of the two main arms, one for the others) and the larger self-play data runs. Every job is listed in [run_log.md](run_log.md).

## Summary

Two teachers of about equal playing strength labeled the same 181,138 positions. Two copies of the same student (Qwen3-0.6B, LoRA) were trained on them with identical settings. Over three training runs each, students taught by the search bot beat that bot in 19.4% of games on average, and students taught by the RL policy won 29.0%. Matching the sharpness of the search bot's labels to the RL policy's gave 21.2% in one run, so label sharpness alone does not appear to account for the gap.

The cause is not known.

## Terms

- **Task:** Pokémon Showdown `gen4randombattle`. Two players, simultaneous moves, hidden opponent team, up to 9 legal actions.
- **Search bot:** Foul Play, a Monte Carlo tree search bot. It guesses the hidden parts of the opponent's team, searches each guess, and combines the results.
- **RL policy ("net"):** 1.4M-parameter Transformer, imitation learning then PPO self-play in our JAX simulator. Checkpoint `sim_M_ctl500` ("run B").
- **Student ("qwen"):** Qwen3-0.6B with LoRA.

## Are the teachers equally strong?

Run B against Foul Play at 100 ms per move, 1,000 games per job:

| Job | Win rate | 95% CI |
|---|---|---|
| `fp_M_ctl500` | 53.6% | 50.5–56.7 |
| `fp_M_lam500` | 50.8% | 47.8–53.9 |

Pooled: 52.2% over 2,000 games. The search bot's labels were also made at 100 ms per move, so this is a like-for-like comparison. "About equal" is fair; "identical" is not.

## Do they play alike?

No. On the 896,632 labeled positions, excluding forced moves (`RATE_DONE` line, job 58411):

| | RL policy | Search bot |
|---|---|---|
| Switches Pokémon | 23.8% | 17.3% |
| Mean probability on top move | 0.871 | 0.517 |

The policy's top move matched the move the search bot played in **51.8%** of positions, so they differed in 48.2%. Part of that is the bot's own randomness: it played its top-rated move 87.9% of the time.

## Data

- 12,000 Foul Play vs Foul Play games at 100 ms per move (job 58139).
- Search bot label: visit shares for each move, averaged over its guesses of the hidden team. This is a soft distribution, not one move.
- RL policy label: softmax over legal moves on the same positions (`VGC/gpu_selfplay/rate.py`).
- Split by game: train 0–2399, validation from 2400–2499 (800 positions), test from 2500–2599 (3,000 positions).
- The input text, game outcomes and splits are the same files in both arms. Only the move labels differ.

## Training (same in every 0.6B arm)

| Setting | Value |
|---|---|
| Student input | short text state (about 200 tokens) plus lettered legal options, order shuffled in training |
| Output | one forward pass, softmax over option letters |
| Loss | cross-entropy to the teacher's distribution + 0.25 × MSE on game outcome (value head) |
| LoRA | rank 32, alpha 32, all attention and MLP projections |
| Optimizer | AdamW, lr 2e-4 (value head 1e-3; the 4B arm used half of both), 50-step warmup, cosine to 5%, clip 1.0 |
| Batch, steps | 32, 5,660 steps (one pass) |
| Checkpoint | lowest validation cross-entropy |
| Seed | 0 in the first runs, 1 and 2 in the repeats |

## Results

First run of each arm. 500 games per opponent, Foul Play at 100 ms per move. No failed games.

| Arm | Student | Positions | vs Foul Play (95% CI) | vs SimpleHeuristics | vs early net | Job |
|---|---|---|---|---|---|---|
| Search bot labels | 0.6B | 181k | 17.5% (14.4–21.1) | 77.6% | 48.7% | 58359 |
| Search bot labels, sharpened | 0.6B | 181k, same | 21.2% (17.8–25.0) | 78.8% | 47.2% | 58418 |
| **RL policy labels** | 0.6B | 181k, same | **28.8% (25.0–32.9)** | 83.5% | 62.4% | 58411 |
| Search bot labels | 4B | 181k, same | 21.0% (17.7–24.8) | 76.8% | 48.1% | 58360 |
| RL policy labels and RL policy games | 0.6B | 181k, new | 30.9% (27.0–35.1) | 84.5% | 63.1% | 58394 |

Sharpening raises every search bot distribution to one global power, chosen so the mean top probability on non-forced positions matches the RL policy's. It keeps the order of moves.

Approximate tests on the Foul Play win rates (two-proportion z, not corrected for multiple comparisons):

| Comparison | Difference | 95% CI | z |
|---|---|---|---|
| RL policy vs search bot labels | +11.3 points | 6.1 to 16.5 | 4.2 |
| RL policy vs sharpened labels | +7.6 | 2.3 to 12.9 | 2.8 |
| Sharpened vs original labels | +3.7 | about -1.2 to 8.6 | 1.5 |
| RL policy labels (0.6B) vs search bot labels (4B) | +7.8 | about 2.5 to 13.1 | 2.9 |
| RL policy's own games vs same positions | +2.1 | about -3.6 to 7.8 | 0.7 |

These cover randomness in the test games only. They do not cover randomness between training runs, which the repeat runs below address for the two main arms.

### Repeat runs

Three training runs per arm. Only the training randomness changed (LoRA and value head initialization, option shuffling, batch order). Data, splits and test setup were the same. 500 games per opponent per run.

| Opponent | Search bot labels: runs | Mean | RL policy labels: runs | Mean |
|---|---|---|---|---|
| **Foul Play, 100 ms** | 17.5, 18.7, 22.1 | **19.4%** | 28.8, 28.2, 29.9 | **29.0%** |
| Early net | 48.7, 49.6, 50.7 | 49.7% | 62.4, 59.9, 64.7 | 62.3% |
| SimpleHeuristics | 77.6, 79.8, 77.7 | 78.4% | 83.5, 84.1, 84.1 | 83.9% |

Mean gap against Foul Play: **9.5 points** (Welch 95% CI about 4 to 15, with only three runs per arm). The first runs alone gave 11.3, so use the means. The lowest RL policy run beats the highest search bot run against all three opponents.

The sharpened, 4B and RL-policy-games arms have one run each. The sharpened arm (21.2%) and the 4B arm (21.0%) both fall inside the range of the three 0.6B search bot runs, so neither shows a clear gain over them.

### How well each student copied its teacher

| Arm | Top-move match with its teacher | Cross-entropy | Student switch rate |
|---|---|---|---|
| Search bot | 56.0% | 1.597 | 8.9% |
| Search bot, sharpened | 56.4% | 1.184 | 9.5% |
| RL policy | 60.4% | 1.146 | 15.9% |

Test positions, 3,000. Both kinds of student switch less than their teacher does overall (17.3% and 23.8%), though those teacher rates come from the full data set, not these 3,000 positions. Cross-entropy is not comparable across arms because the targets differ.

### Is a small network simply easier to learn from?

Test: replace the search bot with a 1.4M network trained to copy it (`netM`, supervised only), relabel the same positions with that network, and sharpen its labels to the RL policy's level (power 5.89). Jobs 58445 and 58446.

| Teacher, all at equal sharpness | Teacher vs Foul Play | Student's top-move match with its teacher | Student vs Foul Play |
|---|---|---|---|
| Foul Play | 50% by definition | 56.4% | 21.2% (one run) |
| Small network copying Foul Play | 28.0% (25.3–30.9, 1,000 games) | **73.4%** | **21.5%** (18.1–25.3, one run) |
| RL policy | 52.2% (2,000 games) | 58.8–60.4% | 29.0% (mean of three runs) |

- The student copied this network far more accurately than either other teacher, but played no better than students of Foul Play itself. **Being easier to copy did not make a better teacher here.**
- The RL policy's students matched their teacher less often and played better, which points toward what the moves are, not how easy they are to fit.
- Limits: the copy network is a much weaker player than the other two, so a weak student is partly expected. One run.
- Related observation: the copy network and the RL policy are the same size and see the same input. Copying Foul Play gave 28.0%, and self-play starting from that network gave 52.2%. So the visible information is enough to play far better than the copy did. The amounts of training differ greatly (0.9 million labeled positions against more than a billion self-play decisions), so this does not isolate the cause.

### More positions from the RL policy

The same student and settings, trained on larger sets of self-play positions. Half of those games are the teacher against itself, half against the weaker early net. One training run each, 500 games per opponent, Foul Play at 100 ms per move.

| Positions | Teacher | vs Foul Play (95% CI) | vs SimpleHeuristics | vs early net | Move match with teacher | Job |
|---|---|---|---|---|---|---|
| 181k | run B | 30.9% (27.0–35.1) | 84.5% | 63.1% | 61.0% | 58394 |
| 1.0M | run B | 40.3% (36.1–44.7) | 89.3% | 76.6% | 70.2% | 58395 |
| 3.0M | `sim_M_lam1500` | **52.6%** (48.2–56.9) | 91.7% | 82.4% | 71.5% | 58433 |

The 3.0M model scored 51.7% (49.5–53.9) on 2,000 new games against Foul Play on 2026-12-30 (job 58810). Later runs with all weights trained are in [why_qwen_learns.md](why_qwen_learns.md).

From 181k to 1.0M only the amount of data changed. The 3.0M run also used a stronger teacher (60.4% against Foul Play, 2,000 games), so its gain cannot be credited to data alone. There is no matching test with this many Foul Play labels, so this table does not compare teachers.

## What this supports

- Teachers with about equal win rates can produce students with clearly different win rates, in this setup. This held in all three training runs.
- Sharpness does not appear to explain the gap (one run).
- Changing the teacher helped more than using a 4B student (one 4B run, at half the learning rate).

## What it does not support

- Any firm claim about why. Ideas:
  1. **Hidden reasoning:** the bot's choice depends on a search the student cannot see, while the policy is a direct function of nearly the same information the student gets as text.
  2. **Simpler function:** a small network's choices may be easier to fit. The copy-network test above goes against this as the main reason.
  3. **Error cost:** mistakes made while copying the policy may lose fewer games.
- That it holds for other student models, positions or games.
- Novelty. That a stronger teacher is not always a better one is already known, and so is a near-equal-teacher case in image classification. See Related work.

## Related work

Checked 2026-12-25 against the arXiv full text of each paper, relevant passages only.

| Paper | What it already shows | How it differs from this experiment |
|---|---|---|
| [Müller et al. 2019](https://arxiv.org/abs/1906.02629), When Does Label Smoothing Help? | On MNIST, teachers with 0.67% and 0.59% test error gave students with 0.74% and 0.91%. The slightly better teacher taught worse. | Image classification. The cause was label smoothing in the teacher. |
| [Hu et al. 2026](https://arxiv.org/abs/2605.26872), When the Strongest Teacher Is Not the Best Teacher | Nine LLM teachers, using only questions all nine answered correctly. Higher teacher accuracy did not consistently give better students. | Teachers were not equally accurate. |
| [Ma et al. 2026](https://arxiv.org/abs/2611.38593), Proximity over Strength in On-Policy Distillation | A weaker teacher close to the student beat two much stronger ones. Sharpening explained about a quarter of the gain. | Teachers were not equally strong, and the student generated its own responses. |
| [Kumar 2026](https://arxiv.org/abs/2611.40291), Alpha-Kitten | In a hidden-information card game, weaker GRPO teachers (Elo 1078) led to better final agents than PPO teachers (1155). | Teachers were not equal, and it was measured after further league training. |
| [Xu et al. 2025](https://arxiv.org/abs/2411.07133) and [Cho & Hariharan 2019](https://arxiv.org/abs/1910.01348) | Stronger or more accurate teachers are often not better ones. | Teachers were not equally strong. |

**The general point is therefore known.** Not found in this search: a search teacher and an RL policy teacher of about equal strength labeling the same positions, with label sharpness also controlled. The search did not cover OpenReview, ACL Anthology or PMLR directly and did not follow citations forward, so this is not a novelty claim.

### What this adds to our open questions

- **Was the student already closer to the RL policy?** Not by training loss. Before training, cross-entropy on the 800 validation positions was 3.052 for the search bot's labels and 3.054 for the RL policy's. This is a rough check and does not measure how easy each label set is to learn.
- **Equal strength was only measured head to head.** The two teachers have not been compared against the same third opponents. The students have: the RL policy's student also did better against SimpleHeuristics (83.5% vs 77.6%) and the early net (62.4% vs 48.7%).
- **All shared positions came from the search bot's games.** Both arms saw the same positions, but the result may differ on positions from other players.

## Link to the thesis

In the thesis, two policies had nearly the same error but picked different regions in about 56% of decisions. Here, two teachers have nearly the same win rate but differ in 48.2% of positions, and that difference matters for what a student learns. Shared question: what does a final score hide about a model?

## Next experiments, in order

1. **Repeat runs: done.** Jobs 58437 to 58440, using `VGC/gpu_selfplay/train_qw4s.py`.
2. **Test the hidden reasoning idea:** compare students on positions where the bot's guesses about the hidden team agree and where they disagree.
3. **Test the simpler function idea: done, one run.** See above. A stronger version needs a copy network that plays about as well as Foul Play.
4. **Look inside the students:** compare what the two students represent on positions where the teachers disagree.

## Where things are

Code paths are relative to the repository root. Run paths are relative to the experiment folder on the cluster; the runs are not included.

- Runs: `runs/qw4_06b`, `runs/qw5_06b_sharp`, `runs/qw5_06b_relabel`, `runs/qw4_4b`, `runs/qw5_06b_net`
- Source games and labels: `runs/fpgen1`, `runs/bc_full1/data`
- Teacher: `runs/sim_M_ctl500/net/net.npz`
- Code: `VGC/gpu_selfplay/rate.py`, `VGC/gpu_selfplay/sharpen.py`, `VGC/gpu_selfplay/text_short.py`, `VGC/gpu_selfplay/train_qw4.py`, `VGC/gpu_selfplay/train_qw4s.py`, `VGC/gpu_selfplay/relabel.slurm`, `VGC/gpu_selfplay/sharpen.slurm`, `VGC/gpu_selfplay/qwen4.slurm`, `VGC/gpu_selfplay/qwen4s.slurm`
- Repeat runs: `runs/qw6_06b_{bot,net}_s{1,2}`
- Copy-network test: `runs/qw6_06b_copy_s0`, `runs/fp_copynet`
- Larger data: `runs/qwnet_data1`, `runs/qwnet_data3`, `runs/qw5_06b_net1m`, `runs/qw5_06b_net3m`
