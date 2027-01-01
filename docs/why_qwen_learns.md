# Why does a pretrained language model learn this game so well?

A language model (Qwen3-0.6B, "qwen") that only copies another player reaches **55.7%** against Foul Play, a strong search bot. Models that start from random weights and copy the same player on the same positions reach 15–42%. This document records the experiments that try to explain the gap, including the runs that failed and the mistakes we made.

Last updated 31 December 2026. Status: unpublished, in progress. Every job is in the [run log](run_log.md); speed work is in [performance.md](performance.md).

## Summary

| Model | Starting weights | Input | Score vs Foul Play, each training run | Average |
|---|---|---|---|---:|
| *Teacher (`sim_M_lam1500`)* | *already trained* | *numbers, including damage estimates* | *61.0%, 59.8% (1,000 games each)* | *60.4%* |
| **A: pretrained qwen** | pretrained | text | 55.3%, 56.1%, 55.5% | **55.7%** |
| **A with all names swapped** | pretrained | text, wrong names | 55.8% | **55.8%** |
| **E: small net** (1.4M) | random | numbers | 38.9%, 39.4%, 42.3% | **40.2%** |
| **C: blank qwen** | random | text | 20.0%, 15.1%, run 3 pending | 17.6% (two runs) |
| **D: blank qwen body** | random | numbers | 16.2% | 16.2% |

All students: 3,000,000 training positions, one pass, 2,000 test games per run at 0.1 s per move for the bot. They see only what a player sees on screen.

**What the evidence supports**

1. Starting from pretrained weights made qwen a much better student than every blank model we trained.
2. Knowing the real names of Pokémon, moves, types, items and abilities gave no measurable advantage at 3M positions. With every name consistently replaced by a wrong one, qwen did equally well.
3. The data can teach a blank model: the small net learns from it. The large blank models, C and D, learn badly from it with our recipe, whether they read text or numbers.

**What it does not support**

- *"Pretraining is worth 38 points."* That is the gap between A and C under our settings. C and D may be badly tuned (see [Limits](#limits)). The gap to our best blank model, E, is about 15 points, and E also differs from A in size, architecture and input.
- *"Qwen uses no prior knowledge."* Ordinary words such as "special", "asleep" and "speed", and all numbers, were not swapped. One run cannot exclude a difference of a few points, or a benefit when there is less data.
- *Any claim of novelty.* Comparing pretrained with random weights for decision making has been done before (see [Prior work](#prior-work)).

## Setup

- **Game:** Pokémon Showdown `gen4randombattle`: one against one, random teams, hidden opponent team, up to nine legal choices per turn.
- **Teacher:** `sim_M_lam1500`, a 1.4M-parameter Transformer trained by copying a search bot and then by self-play in our GPU simulator.
- **Data (`qwnet_data3`):** 3.26M positions from 380,062 simulated games. The teacher gives a probability for every legal choice. Training, validation (800 positions) and test (3,000 positions) use different games.
- **Loss:** cross-entropy to the teacher's probabilities plus 0.25 × squared error on the game result. C at 3M has no game-result term (see below).
- **Training:** all weights trained, no LoRA. AdamW, batch 32, one pass, warm-up then cosine decay, gradient clipping at 1.0, bf16. Option order is shuffled during training for text models. The checkpoint with the lowest validation loss is used.
- **Answering:** one forward pass. Text models score the option letters, D and E score the nine choices.
- **Score:** wins plus half of draws, divided by games. Ranges are 95% Wilson intervals. **They cover luck in the test games, not luck in training.**

| | Model | Parameters | Learning rate at 3M | Different from the others |
|---|---|---:|---:|---|
| **A** | Qwen3-0.6B, pretrained | 596M | 1e-5 | |
| **B** | A, first taught Gen 4 facts | 596M | not run at 3M | |
| **C** | Qwen3-0.6B, random weights | 596M | 1e-4 | own output layer, no game-result loss, 500 warm-up steps |
| **D** | Qwen3-0.6B body, random weights, reads numbers | 441M | 1e-3 | own output layer, 500 warm-up steps |
| **E** | the teacher's design, random weights | 1.4M | 3e-4 | |

### What the models see

Text models (A, C) get the position as text, 315 tokens on average:

```text
Turn 21, your side clear, foe side clear
You: crobat Poison/Flying L78 50% blacksludge innerfocus speed 248
Foe: quagsire Water/Ground L88 63% leftovers knows waterfall Water 80
Foe bench: beautifly Bug/Flying L99 100% swarm; absol out; ...
Options:
A bravebird Flying physical 120
B heatwave Fire special 100 acc 90%
C roost Flying status
D switch ...
Best:
```

D and E get 1,162 numbers holding the same position: IDs for names and types, and scaled amounts for HP, level, power and so on.

**The player's-view rule.** Students do not get damage estimates, type effectiveness, the same-type flag or who moves first, because the game does not show them. The numeric input also has base stats and the opponent's guessed speed removed. The teacher still sees all of these, so its labels contain them indirectly.

The two inputs are close but not identical. For example, the numbers mark trapping and move priority, which the text leaves out.

## Main experiment: 3M positions, player's view

| Model, seed | Job | Score (95% range) | Wins / draws / losses | Teacher's move, test | Test loss |
|---|---|---:|---:|---:|---:|
| A, 0 | 58778, 58809 | 55.3% (53.1–57.5) | 1105 / 3 / 892 | 74.5% | 0.837 |
| A, 1 | 58827 | 56.1% (53.9–58.3) | 1120 / 5 / 875 | 74.8% | 0.835 |
| A, 2 | 58839 | 55.5% (53.4–57.7) | 1108 / 6 / 886 | 74.7% | 0.825 |
| A, swapped names, 0 | 58841 | 55.8% (53.6–57.9) | 1113 / 5 / 882 | 73.2% | 0.839 |
| E, 0 | 58838 | 38.9% (36.8–41.1) | 777 / 2 / 1221 | 63.8% | 1.077 |
| E, 1 | 58838 | 39.4% (37.3–41.5) | 784 / 7 / 1209 | 63.7% | 1.089 |
| E, 2 | 58838 | 42.3% (40.1–44.5) | 841 / 9 / 1150 | 65.0% | 1.064 |
| C, 0 | 58777, 58810 | 20.0% (18.3–21.8) | 398 / 3 / 1599 | 51.2% | 1.350 |
| C, 1 | 58827 | 15.1% (13.6–16.8) | 302 / 1 / 1697 | 48.5% | 1.435 |
| C, 2 | 58839 | pending | | pending | pending |
| D, 0 | 58840 | 16.2% (14.6–17.8) | 321 / 4 / 1675 | 51.3% | 1.366 |

- Seed 0 of A and C was first tested on 500 games: 57.2% and 23.1%. Both dropped on the 2,000-game retest. We use the retest.
- In the same retest jobs, our earlier LoRA qwen, which reads damage estimates, scored 51.7% (49.5–53.9) on 2,000 games. Its first test gave 52.6% on 500. A is 3.7 points higher (95% range 0.6–6.7), but the training method, the text and the batches all changed, so the reason is unknown.

### Swapped names (`know_swap1`)

Every name that occurs in the data (296 species, 183 moves, 101 abilities, 37 items, all 17 types) was replaced by another real name of the same kind. The replacement is always the same and never the original, in training and in the live games. "Water" always reads "Bug", for example.

The names therefore carry the same information as before, but everything qwen may have known about them is wrong. The score did not move: 55.8%, against 55.3%, 56.1% and 55.5%. The teacher's-move match is about 1.5 points lower (73.2%, against 74.5–74.8%), which may be a small real cost or noise.

Learning rate was tuned again for the swapped text (1e-5 and 3e-5 tried, 1e-5 chosen, the same as for A).

### D against C: text or numbers?

D scored no better than C, so clean numbers did not rescue a blank qwen. E reads the same numbers as D and scores about 24 points more with 1/300 of the parameters. So the numbers are learnable, and the large blank body, or the way we train it, is the likelier problem.

D's learning rate is a weak point. It was chosen from 3,000-step trials that were almost tied (validation loss 1.7193 at 1e-3, 1.7200 at 1.5e-4, 1.7260 at 5e-4).

## Do the models use type matchups?

Test (`know_probe3a`, 12,000 held-out positions): change only the types or the ability shown, and count how often the model still picks the attack that used to be best.

| Edit | Positions | A, before → after | C, before → after | Teacher, before → after |
|---|---:|---:|---:|---:|
| Foe's types make another attack best | 1,135 | 50% → 7% | 52% → 21% | 49% → 9% |
| Foe's types make it do nothing | 575 | 51% → 1% | 52% → 7% | 51% → 1% |
| Foe's ability makes it do nothing | 480 | 51% → 21% | 58% → 45% | 48% → 1% |
| Our types move the same-type bonus | 438 | 47% → 15% | 59% → 46% | 41% → 13% |

- Control edits (another name with the same types, an unrelated ability) changed little.
- Even blank qwen learned type matchups from the games, so prior knowledge is not *needed* for them. A reacts more on every edit.
- When attacking, A picks the strongest attack 74% of the time and C 77% (chance 38–39%), each on its own set of positions. Plain attack choice does not explain A's lead.
- E was also tested, but that checkpoint had leaked damage information (see [Mistakes](#mistakes-and-corrections)), so its numbers are left out.
- The fourth row's text edit also changes our defences, so it does not isolate the bonus.

## Would a fuller view help? (`know_sheet1`)

The text left out things a player can see: our max HP, Attack, Defense, Sp. Atk and Sp. Def, move PP, and how long a Pokémon has been asleep or badly poisoned. We added them and checked them against real Showdown: the simulator and the live game agreed on all 5,261 decisions in 60 games.

181,000 positions, learning rate 1e-5, 1,000 games per run:

| Text | Tokens | Scores (two seeds) | Average | Teacher's move, test |
|---|---:|---|---:|---:|
| Current | 315 | 24.7%, 24.3% | 24.5% | 51.9%, 52.3% |
| + stats of our active Pokémon, PP, status turns | 354 | 23.4%, 23.4% | 23.4% | 53.2%, 52.5% |
| + stats of the whole team | 465 | 24.4%, 24.8% | 24.6% | 53.3%, 53.8% |

No gain in games, so the current text stays. The teacher never saw real PP in training, so copying it cannot teach the use of PP. The result says nothing about self-play. Still left out: PP the opponent has used, and turns left on weather and other effects.

## Round 1: small data, with damage estimates

The first round (`know_main1`, job 58708) used 181,000 positions, three seeds and 500 games per seed. Text included damage estimates, and the numeric input had everything the teacher sees.

| | Model | Seed 0 | Seed 1 | Seed 2 | Average | Teacher's move, test | Learning rate |
|---|---|---:|---:|---:|---:|---:|---:|
| **B** | Qwen + Pokémon facts | 29.4% | 27.5% | 35.6% | **30.8%** | 56.0% | 3e-5 |
| **A** | Pretrained qwen | 27.4% | 30.1% | 30.9% | **29.5%** | 56.6% | 1e-5 |
| **E** | Small net | 24.6% | 13.6% | 21.5% | **19.9%** | 49.3% | 1e-3 |
| **D** | Blank qwen, numbers | 16.2% | 12.0% | 10.8% | **13.0%** | 42.7% | 5e-4 |
| **C** | Blank qwen, text | 1.0% | 0.4% | 0.8% | **0.7%** | 23.1% | 5e-4 |

We had decided before the runs that a clear difference needs averages at least 5 points apart and no overlap between seeds.

- **A beats C and E; D beats C.** Clear by that rule.
- **A against B, D against E:** not clear.
- C's match (23.1%) is about what the average answer per option position gives (23.4%), so it had barely started to learn.
- The learning rate chosen was the lowest tried for A and the highest tried for C and D, so none of these may be at its best.

**Why we moved on.** With damage estimates in the text, the models mostly follow those numbers (`know_probe2b`, seed 0 of A). Swapping the numbers moved the choice from 62% to 5% on the old best attack; swapping only the opponent's name changed almost nothing (62% → 61%). With the numbers hidden, A found the strongest attack 31–35% of the time, no better than chance (37%). Round 1 could not test Pokémon knowledge.

### Teaching facts first (B)

B was trained on 2,903 short facts from Showdown's own Gen 4 data before the game training. Its quiz score rose from 34% to 84%, then fell to 57%, 43% and 63% after game training. Always giving the most common answer scores 52%. So B forgot most of what it was taught, and the tie with A does not show that facts are useless.

A second version for the player's view, with facts about type matchups, reached 61% on a harder quiz (common answer 48%) but only 29% on type pairs it had not seen (27% for the common answer). It was not trained on the game.

### Side effect on ordinary English

Loss on ordinary English text, lower is better: pretrained qwen 3.36; A after round 1, 3.56–3.69; B 7.85–9.24; C 12.2–12.3. Game training cost A little. The fact training did much more damage.

### Trying to rescue blank qwen (`know_cfix1`)

Opening half of C's round 1 run, one change at a time:

| Change | Best validation loss | Teacher's move at the end |
|---|---:|---:|
| Fixed option order | 1.745 | 23.1% |
| No game-result loss | 1.763 | 23.3% |
| Own output layer | 1.786 | 20.4% |
| All of these, 500 warm-up steps | 1.723 | 23.6% |
| Same, options shuffled, 5e-4 | 1.754 | 24.4% |
| Same, options shuffled, 1e-4 | 1.752 | **26.6%** |

None rescued it at this data size. The last one was used for C at 3M.

## First design: names only

The original plan gave both input types only names and visible state, without types, power or damage. Nothing learned much from it, so we dropped it before the main runs.

| Names-only check | Picks the teacher's move |
|---|---:|
| Average answer per option position | 23% |
| Best 1,000-step trials, A / B / C / D | 33% / 29% / 26% / 26% |
| E, 181k positions (test) | 33% |
| E, 181k positions, 10 passes (test) | 35% |
| E, 1M positions (test) | 35% |
| E, 3M positions (test) | 40% |

## Mistakes and corrections

- **The small net saw hidden numbers.** E's first two 3M runs (39.8% and 41.8%) still had damage, effectiveness and the same-type flag inside its Pokémon rows. Our code blanked a copy of the array instead of the array. Text models were not affected. We fixed it, added a test, and reran E three times: 38.9%, 39.4%, 42.3%. The leak had not helped it much.
- **Small tests misled us.** On 500 games, A scored 57.2% and C 23.1%. On 2,000 fresh games they scored 55.3% and 20.0%. Main results now use 2,000 games.
- **Quiz bar.** We first compared quiz scores with 25% (four options). Always giving the most common answer scores about half, so that is the real bar.

## Limits

- **C and D may be under-tuned.** They had short trials, few learning rates and one pass. C also varies between seeds. The true gap between pretrained and blank qwen could be smaller.
- **A and C differ in more than pretraining** at 3M: learning rate, output layer, game-result loss and warm-up.
- **One training run** for D and for swapped names.
- **Tuning effort was not equal.** Two learning rates were tried for A in the player's view and three for E; C's came from the separate test above.
- **One opponent, one format, one model size.** The teacher's 60.4% comes from earlier jobs, not the same ones.
- **The test games share one machine.** Foul Play's search is limited by time, so machine load can change its strength.
- **The data comes from the teacher's own games** and games against a weaker net. Students can reach positions the teacher never labeled.

## Next

1. Swapped names at 181k positions: do real names help when data is scarce?
2. Tune D properly on longer trials, rerun it at 3M, and do the same for C if it helps.
3. Let qwen play its own games with the teacher labeling them, with a control, then self-play.

## Prior work

We found close earlier work in a quick search. It was not thorough, so read these in full before making any claim.

- Li et al. 2022, *Pre-Trained Language Models for Interactive Decision-Making* ([arXiv 2202.01771](https://arxiv.org/abs/2202.01771)): pretraining helped generalization; the input format mattered little. Abstract read.
- Reid et al. 2022, *Can Wikipedia Help Offline Reinforcement Learning?* ([arXiv 2201.12122](https://arxiv.org/abs/2201.12122)): language pretraining sped up training 3–6×. Abstract read.
- *A Generalist Hanabi Agent* ([arXiv 2503.14555](https://arxiv.org/abs/2503.14555)): reported to compare pretrained and random weights. Search summary only.

## Code

Everything is in [`VGC/gpu_selfplay/knowledge/`](../VGC/gpu_selfplay/knowledge/README.md). Model weights, training data and raw logs are not in the repository.