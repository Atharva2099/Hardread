"""Where does training time go, and what fixes it? Throwaway steps on the real data and model A. Saves nothing.
speed.py <base model> <data folder>"""
import sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoTokenizer
from models import Student, full_inputs, pad
import text_short as X

base, G = sys.argv[1], Path(sys.argv[2])
N = 24000
torch.manual_seed(0)
torch.backends.cuda.matmul.allow_tf32 = True
tok = AutoTokenizer.from_pretrained(base)
x, mask, pi, z = (np.array(np.load(G / f"{k}.npy", mmap_mode="r")[:N]) for k in ("x", "mask", "pi", "z"))
mask = mask.astype(bool)

t = time.perf_counter()
made = [X.text(a, b) for a, b in zip(x[:4000], mask[:4000])]
t1 = time.perf_counter()
tok([X.prompt(s, [q for _, q in o]) for s, o in made], add_special_tokens=False)
print(f"prep per 1000 rows: text {(t1-t)/4:.3f}s tokenise {(time.perf_counter()-t1)/4:.3f}s")

seqs, order = [], []
for j in range(0, N, 1000):
    made = [X.text(a, b) for a, b in zip(x[j:j+1000], mask[j:j+1000])]
    seqs += tok([X.prompt(s, [q for _, q in o]) for s, o in made], add_special_tokens=False)["input_ids"]
    order += [[a for a, _ in o] for _, o in made]
size = np.array([len(s) for s in seqs])
print("tokens per row: mean", size.mean(), "p5/50/95/max", np.percentile(size, [5, 50, 95, 100]))
P = np.zeros((N, 9), np.float32)
for i, o in enumerate(order):
    P[i, :len(o)] = pi[i, o]
legal = np.arange(9)[None] < np.array([len(o) for o in order])[:, None]

m = Student("A", base, None, tok, full=True).cuda()
opt = torch.optim.AdamW(m.parameters(), lr=1e-6, weight_decay=0., fused=True)
layers = m.q.model.layers


def batch(ix, to=1):
    ids, end = pad([seqs[i] for i in ix])
    return F.pad(ids, (0, -ids.shape[1] % to)), end


def loss_of(ix, to=1):
    with torch.autocast("cuda", torch.bfloat16):
        logits, v = m(batch(ix, to))
        logits = logits.masked_fill(~torch.from_numpy(legal[ix]).cuda(), -1e9)
        ce = -(torch.from_numpy(P[ix]).cuda() * logits.log_softmax(-1)).sum(1)
        return (ce + .25 * (v - torch.from_numpy(z[ix]).cuda().float()).square()).mean()


def plan(bs, group, seed=0):
    r = np.random.default_rng(seed)
    p = r.permutation(N)
    if group:  # similar lengths together: sort inside blocks of 50 batches, then shuffle the batches
        p = np.concatenate([b[np.argsort(size[b], kind="stable")] for b in np.split(p, range(50*bs, N, 50*bs))])
    b = [p[j:j+bs] for j in range(0, N - bs + 1, bs)]
    return [b[i] for i in r.permutation(len(b))]


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


def measure(name, bs, micro, group=True, compiled=None, to=1, live_text=False, rows=6400):
    for l in layers:
        l._compiled_call_impl = None
        if compiled is not None:
            l.compile(dynamic=compiled)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    T, n, tokens, padded = np.zeros(5), 0, 0, 0
    warm = max(4, 1600 // bs)
    began = now()
    try:
        for s, ix in enumerate(plan(bs, group)):
            if n >= rows:
                break
            c = [now()]
            if live_text:
                full_inputs(x[ix], mask[ix], tok, np.random.default_rng(0))
            c.append(now())
            f = b = 0.
            for j in range(0, bs, micro):
                a = now()
                part = np.sort(ix[j:j+micro]) if not group else ix[j:j+micro]
                L = loss_of(part, to) * (len(part) / bs)
                d = now()
                L.backward()
                f, b = f + d - a, b + now() - d
            e = now()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1., error_if_nonfinite=True)
            g = now()
            opt.step()
            opt.zero_grad(set_to_none=True)
            h = now()
            if s == warm:
                warm_time = h - began
            if s > warm:
                T += [c[1] - c[0], f, b, g - e, h - g]
                n += bs
                tokens += size[ix].sum()
                padded += sum(len(q) * (int(size[q].max()) + -int(size[q].max()) % to) for q in np.split(ix, range(micro, bs, micro)))
    except torch.cuda.OutOfMemoryError:
        opt.zero_grad(set_to_none=True)
        print(f"{name:34s} OUT OF MEMORY")
        return
    w = T.sum()
    print(f"{name:34s} {n/w:7.1f} rows/s {tokens/w:8.0f} tok/s  real/padded {tokens/padded:.2f}  peak {torch.cuda.max_memory_allocated()/1e9:.1f} GB  "
          f"3M rows {3e6/(n/w)/3600:.1f} h | ms/step text {1e3*T[0]/n*bs:.0f} fwd {1e3*T[1]/n*bs:.0f} back {1e3*T[2]/n*bs:.0f} clip {1e3*T[3]/n*bs:.0f} opt {1e3*T[4]/n*bs:.0f} | warm-up {warm_time:.0f}s", flush=True)


ix = np.arange(32)
fast = m.causal
with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
    b = batch(ix)
    m.causal = None
    slow_out = m(b)[0]
    m.causal = fast
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        fast_out = m(b)[0]
    print("flash attention works; largest score difference from the old path", (slow_out - fast_out).abs().max().item(),
          "score spread", slow_out.std().item(), "same choice", (slow_out.argmax(1) == fast_out.argmax(1)).float().mean().item())
m.causal = None
measure("round 1: batch 32", 32, 32, group=False, live_text=True)
m.causal = fast
measure("+ flash attention", 32, 32, group=False, live_text=True)
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof:
    for _ in range(3):
        loss_of(ix).backward()
        opt.zero_grad(set_to_none=True)
print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=14, max_name_column_width=40))
measure("text prepared ahead", 32, 32, group=False)
measure("+ similar lengths together", 32, 32)
measure("+ batch 64", 64, 64)
measure("+ batch 128 (2x64)", 128, 64)
with torch.no_grad():
    plain = loss_of(ix).item()
measure("compiled, batch 32", 32, 32, compiled=True)
with torch.no_grad():
    print("same batch, plain vs compiled loss (after more tiny steps)", plain, loss_of(ix).item())
measure("compiled, batch 64", 64, 64, compiled=True)
measure("compiled, batch 128 (2x64)", 128, 64, compiled=True)
measure("compiled, batch 128", 128, 128, compiled=True)
measure("compiled, batch 256 (2x128)", 256, 128, compiled=True)
torch._dynamo.config.cache_size_limit = 64
measure("compiled fixed sizes, 128 (2x64)", 128, 64, compiled=False, to=32)
# Exact check: same weights, same batch, with and without compiling.
with torch.no_grad():
    c = loss_of(ix, 32).item()
    for l in layers:
        l._compiled_call_impl = None
    print("same weights: compiled", c, "plain", loss_of(ix, 32).item())
print("SPEED_DONE")