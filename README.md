# Hardread

Pokemon AI research across three domains: competitive battling, card-game strategy, and RPG speedrunning. Each sub-project targets a major competition and shares a common agent-architecture philosophy — structured state, validated actions, shaped rewards, and clear training pipelines.

## Domains

| Domain | Competition | Status |
|--------|-------------|--------|
| **[VGC/](VGC)** | [PokéAgent Challenge — Track 1](https://pokeagent.github.io/track1.html) (NeurIPS 2025) | Active: GPU self-play net and a Qwen3-0.6B student, both tested against a strong search bot |
| **[TCG/](TCG)** | [Pokémon TCG AI Battle](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle) (Kaggle, 2026) | In progress: behavior cloning pipeline with deck matching + Elo filtering |
| **[RPG/](RPG)** | [PokéAgent Challenge — Track 2](https://pokeagent.github.io/track2.html) (NeurIPS 2025) | Scaffolding: Pokemon Emerald speedrun agent |

## Shared Architecture

Each domain uses the same scaffolding pattern:

```
State → Featurizer → Policy → Validated Action → Reward
```

- **Structured state**: raw observations normalized to fixed feature vectors (VGC: markdown state blocks; TCG: board scalars + card-ID embeddings; RPG: pixel/parsed-game-state)
- **Legal-action validation**: actions filtered to legal moves only, no illegal-action noise in training
- **Shaped rewards**: dense per-step signals tied to game progress, not just terminal win/loss (the newer VGC self-play net learns from game results only)
- **Episode-level evaluation**: train/val split by episode ID, not random shuffle — no information leakage inflating metrics
- **Early stopping with patience**: per-epoch val metrics, best checkpoint saved, diverging runs auto-killed

## VGC/ — Competitive Battling

Two players for Gen 4 random battles on Pokémon Showdown, a two-player game with hidden information and simultaneous moves:

- **net:** a 1.4M-parameter Transformer. It first learns to copy a search bot, then improves by playing itself in our own GPU simulator.
- **qwen:** Qwen3-0.6B, a small pretrained language model. It reads the battle as text and learns by copying the net's choices. It sees only what a player sees, with no damage estimates.

Scores (a draw counts as half a win) against [Foul Play](https://github.com/pmariglia/foul-play), a strong open-source search bot (95% intervals):

| Player | Foul Play gets 0.1 s per move | Foul Play gets 1 s per move |
|---|---|---|
| net | **60.4%** (58.2–62.5), 2,000 games | **56.9%** (54.7–59.0), 2,000 games |
| qwen | **55.7%**, average of three training runs (55.3%, 56.1%, 55.5%), 2,000 games each | not tested |
| qwen, earlier LoRA version with damage estimates | 51.7% (49.5–53.9), 2,000 games | 52.2% (45.4–59.1), 200 games |

- **Simulator:** written in JAX. It matched Showdown on every turn in 99.8% of 15,936 test games. Full training runs at up to about 124,000 decisions/s on one A100 with a smaller network, and 45,000–83,000 with the 1.4M one.
- **Why qwen learns so well:** random-weight models trained on the same 3M positions scored far lower: 40.2% for a small net, and 16–18% for qwen's own architecture, which may be under-tuned. Replacing every Pokémon, move, type, item and ability name with a wrong one did not hurt pretrained qwen (55.8%, one run), so knowing the names is not the explanation.
- **Speed:** training qwen went from 77 to 198 positions/s on the same A100. Self-play went from about 2,600 decisions/s on 32 CPU cores to about 124,000 on one GPU, with different networks.
- **Teacher comparison:** the net and Foul Play were about equally strong when they labeled the same positions, but students taught by the net won more: 29.0% against 19.4%, averaged over three training runs each.

Read more: [code and results](VGC/gpu_selfplay/README.md) · [why qwen learns so well](docs/why_qwen_learns.md) · [speed measurements](docs/performance.md) · [teacher comparison](docs/equal_teachers.md) · [log of every run](docs/run_log.md). Trained weights for these two players are not published yet.

**Earlier work:** an OpenEnv environment and a GRPO-trained Qwen3-4B adapter. In our later benchmark that adapter won 4% of 50 games against a scripted bot (SimpleHeuristics), so it is kept as a demo only. [Live demo](https://huggingface.co/spaces/Atharva2099/Hardread) | [GRPO weights](https://huggingface.co/Atharva2099/openenv-smogon-rl) | [details](VGC/README.md)

## TCG/ — Trading Card Game

Local-first agent workflow for the Pokemon TCG AI Battle challenge. Uses the official `cabt` simulator through Kaggle environments. Pipeline:

```
Replay JSON → extract (obs, action) pairs → featurize → BC train → eval vs bots
```

**Current capabilities:**
- Deck identity recovery from visible card IDs (Lucario/Crustle/Alakazam/unknown)
- Agent Elo filtering via empirical win-rate two-pass scan
- Episode-level train/val split (no leakage)
- Behavior cloning with dropout + gradient clipping
- Stratified deck sampling (upsample rare decks)
- Per-matchup evaluation harness (BC vs heuristic bots)
- Voluntary kill switch for long Kaggle runs

**Training runs**: see [TCG/experiments/runs.csv](TCG/experiments/runs.csv)

## RPG/ — RPG Speedrunning

Planned agent for Pokemon Emerald playthrough (thousands of timesteps, partial observability, heterogeneous actions). Targets the [PokéAgent Track 2 starter kit](https://github.com/sethkarten/pokeagent-speedrun) with a VLM-driven baseline before attempting RL. Five scaffolding dimensions: State, Tools, Memory, Feedback, Fine-tuning.

## Docs

Shared documentation covering agent rules, orchestration patterns, and cross-domain design principles lives in [`docs/`](docs).

## Quick Start

```bash
git clone https://github.com/Atharva2099/Hardread.git
cd Hardread

# VGC (earlier GRPO environment) — needs local Pokemon Showdown on port 8000
# For the GPU self-play code, see VGC/gpu_selfplay/README.md
cd VGC && pip install -e . && python examples/run_single_episode.py

# TCG — needs Kaggle CLI + Docker
cd TCG && make setup && make smoke
```

## License

MIT
