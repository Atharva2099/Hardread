"""sharpen.py <src data> <out data> <data to match>: same positions and same preferred moves, ratings raised to one global power so the mean top rating (choices only) equals the other set's."""
import os, sys, numpy as np
S, D, M = sys.argv[1:4]; pi = np.load(S + "/pi.npy").astype(np.float64); m = np.load(S + "/mask.npy"); q = ~np.load(S + "/forced.npy").astype(bool); act = np.load(S + "/act.npy"); want = np.load(M + "/pi.npy").max(1)[q].mean(); os.makedirs(D)
def f(k): t = pi.max(1, keepdims=True); y = (pi / t) ** k; return y / y.sum(1, keepdims=True)
a, b = 1.0, 200.0
for _ in range(40):
    c = (a * b) ** .5
    if f(c)[q].max(1).mean() < want: a = c
    else: b = c
y = f(c).astype(np.float32); ent = lambda p: float(-(p * np.log(np.maximum(p, 1e-12))).sum(1)[q].mean()); n = np.load(M + "/pi.npy")
assert np.isfinite(y).all() and (y[~m] < 1e-6).all() and abs(y[q].max(1).mean() - want) < .005, (c, y[q].max(1).mean(), want)
np.save(D + "/pi.npy", y); np.save(D + "/act.npy", act)
for k in ("x.npy", "mask.npy", "z.npy", "forced.npy", "text.jsonl"): os.symlink(f"{S}/{k}", f"{D}/{k}")
r = np.arange(len(pi)); print(f"SHARP_DONE power {c:.2f} mean top rating before {pi[q].max(1).mean():.3f} after {y[q].max(1).mean():.3f} target {want:.3f}; spread (entropy) before {ent(pi):.3f} after {ent(y):.3f} net {ent(n):.3f}; top pick unchanged {np.isclose(y[r, pi.argmax(1)], y.max(1)).mean():.4f}; played move is a top pick {np.isclose(pi[r, act], pi.max(1))[q].mean():.4f}", flush=True)