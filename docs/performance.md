# Speed: what we measured and what helped

Hardware for all GPU numbers: one NVIDIA A100 80GB PCIe on a shared Slurm cluster. Measured in December 2026. Most benchmarks were run once, so treat small differences as noise. The techniques are standard; the value is in the measurements.

**Short version**

| Part | Before | After | Main reason |
|---|---:|---:|---|
| Training qwen, positions/s | 77 | 198 (**2.6×**) | `torch.compile` on each layer |
| Self-play training, decisions/s | about 2,600 on 32 CPU cores | about 124,000 on one GPU (**about 50×**, different networks) | simulator and network both on the GPU |
| One gradient step of the net | 4,264 ms | 77 ms (**55×**) | look up embeddings before converting to bf16 |
| Asking qwen for a move (4B model) | 458 ms | 47 ms (**about 10×**) | score option letters instead of writing text |

We wrote no custom CUDA code, and no result here uses vLLM.

## 1. Training qwen

Setup: Qwen3-0.6B with all weights trained, batch 32, PyTorch 2.6.0 with CUDA 12.4. Benchmark `know_speed2` (job 58765, [`speed.py`](../VGC/gpu_selfplay/knowledge/speed.py)): real training steps on real data, with the older short text (204 tokens on average). Each row adds to the one above unless it says otherwise.

| Setup | Positions/s | Tokens/s | Useful tokens | Peak memory |
|---|---:|---:|---:|---:|
| Starting point, batch 32 | 76.7 | 15,607 | 80% | 32.3 GB |
| + flash attention | 83.5 | 16,979 | 80% | 31.0 GB |
| + text prepared ahead | 84.5 | 17,185 | 80% | 31.0 GB |
| + similar lengths together | 100.4 | 20,543 | 99% | 30.2 GB |
| **+ compiled layers, batch 32** | **198.1** | 40,530 | 99% | 21.2 GB |
| Compiled, batch 64 | 225.8 | 45,952 | 99% | 34.0 GB |
| Compiled, batch 128 | 243.1 | 48,789 | 99% | 59.5 GB |
| Compiled, batch 128 as 2 × 64 | 235.0 | 47,163 | 99% | 36.5 GB |
| Compiled, batch 256 as 2 × 128 | 231.2 | 46,765 | 100% | 54.1 GB |
| Compiled for fixed lengths, 128 as 2 × 64 | 174.2 | 34,948 | 92% | 38.9 GB |

Without compiling, larger batches gave 110.6 (batch 64) and 114.1 (batch 128 as 2 × 64).

**What each change does**

- **Flash attention.** The library was building an explicit attention mask, and flash attention refuses one. Padding is on the right and attention only looks left, so no mask is needed.
- **Similar lengths together.** Examples are sorted by length inside blocks of 50 batches, then the batches are shuffled. Almost no padding is left. This slightly changes which examples share a batch.
- **Compiled layers.** Without compiling, much of the GPU time went to many small operations on tensors (multiply, copy, add) around the matrix products. `torch.compile` merges them. Each of the 28 layers is compiled with variable length allowed, so new text lengths do not trigger a rebuild. The first 50 batches took 24 s, against 18 s without compiling.
- **Text prepared ahead** gave about 1%, so the training code still prepares text as it goes.

**In real training**

| Run | Text | Before | After |
|---|---|---:|---:|
| 181k positions (`know_main1` → `know_fast1`) | 197 tokens | 75 positions/s | 195 positions/s |
| 3M positions (`know_big_*`, `know_rep_*`) | 315 tokens | not measured | 130–133 positions/s, about 6.4 h |
| 3M positions, swapped names | 327 tokens | not measured | 127 positions/s |

The longer text is why current runs are slower than the benchmark.

**Does it change the results?** `know_par1` (job 58766) compared both paths with full precision on the same weights. On a trained model, the old path made the same choice as full precision on 99.5% of positions and the new path on 99.75%. The average loss was 1.2430 or 1.2431 in all three. On pretrained qwen before game training, the numbers were 98.4% and 99.25%. The new path was not further from full precision than the old one. The script's gradient comparison printed cosine values slightly above 1, which is impossible, so we do not use it.

**What we left unused.** Batch 128 is about 23% faster than batch 32. Batch size can change how well a model learns, and we have not tested that, so all runs stay at 32.

Already in use at the starting point: bf16 mixed precision with full-precision weights, TF32 matrix products and the fused AdamW optimizer.

**Other models on the same data**

| Model | Parameters | Positions/s | Peak memory |
|---|---:|---:|---:|
| Small net (E) | 1.4M | about 4,400 | 0.06 GB |
| Blank qwen body on numbers (D) | 441M | about 458 | 8.0 GB |
| Qwen on text (A, C) | 596M | about 131 | 33 GB |

D reads 17 tokens per position and the text models about 315.

## 2. Self-play on the GPU

The simulator is written in JAX, so thousands of battles advance together and the positions never leave the GPU.

**Simulator alone, random moves (`sim_bench1`)**

| Battles at once | Player decisions/s | Games/s |
|---:|---:|---:|
| 1,024 | 2,350,327 | 17,510 |
| 8,192 | 12,698,359 | 95,555 |
| 32,768 | 33,763,555 | 255,488 |
| 65,536 | 40,729,064 | 308,728 |

This excludes the network and training, and was measured before some later rule fixes. It is not a fair number to compare with a full training run.

**Full training**

| Setup | Decisions/s |
|---|---:|
| 32 CPU cores, real Showdown servers (`net_sp2`) | about 2,600 |
| One A100, first try (`sim_train0`) | about 2,400 |
| One A100, 0.57M-parameter net (`sim_sp250`) | about 124,000 |
| One A100, 1.4M-parameter net | 45,000–83,000 |

The CPU and GPU runs used different networks, so 50× is approximate.

**The bug that hid the speedup.** The first GPU run was no faster than the CPU. Profiling (`sim_prof1`, batch of 24,576 decisions) found the cause in the embedding lookup:

| Gradient step | Time |
|---|---:|
| bf16, convert the whole table, then look up | 4,263.5 ms |
| bf16, look up, then convert | 77.1 ms |
| float32 | 95.8–96.8 ms |

The position encoder took 0.7 ms and the forward pass 11.9 ms on the same batch.

**Accuracy.** The simulator matched Showdown on every turn in 15,908 of 15,936 games (99.8%); 25 of the 28 misses involve speed ties. What a player sees matched the live game on 96.6% of decisions in `sim_view5`, and on all 5,261 decisions in a later check of 60 games.

**Making training data.** The simulator produced 3.26M positions rated by the teacher, from 380,062 games, in 142 s.

**Known faster work.** PokeJAX (Karten et al., COLM 2026) reports higher throughput than ours. We do not claim the fastest simulator.

## 3. Playing

- **Letters instead of sentences.** In `full1` (504 positions, Qwen3-4B), scoring one option letter took 46.6 ms and generating a text answer 457.7 ms.
- **Smaller model and shorter text.** Qwen3-0.6B makes about 420 decisions/s at batch 256, the 4B model 99. In one run each, the 4B scored 21.0% against Foul Play and the 0.6B 17.5%, with overlapping ranges.
- **In live games,** with 16 games at once: qwen about 21 ms per move, the small net about 4 ms. These include waiting for other games.

vLLM speeds up text generation. We need one forward pass per move and no generated text, so we never needed it.

## Limits of these numbers

- Most benchmarks are single runs on a shared cluster.
- The training steps were added in one order. In another order, each step's share could differ.
- The training benchmark timed 6,400 positions per setup after warm-up, on the older, shorter text.
- "Before" is our own earlier setup, not a tuned outside baseline.