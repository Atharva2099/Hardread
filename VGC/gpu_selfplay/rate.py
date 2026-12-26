"""rate.py <src data> <out data> <net.npz>: same positions, same outcomes, same splits; only the move ratings change to the net's."""
import os, sys, numpy as np, jax, jax.numpy as jnp, jnet
S, D, N = sys.argv[1:4]; os.makedirs(D); x, m = np.load(S + "/x.npy", mmap_mode="r"), np.load(S + "/mask.npy"); old, oa, fo = np.load(S + "/pi.npy"), np.load(S + "/act.npy"), np.load(S + "/forced.npy").astype(bool); p = jnet.load(N)
f = jax.jit(lambda p, x, m: jax.nn.softmax(jnp.where(m, jnet.forward(p, x)[0], -1e9), -1)); B = 8192; out = []
for i in range(0, len(x), B):
    a, b = np.asarray(x[i:i + B], np.float32), m[i:i + B]; n = len(a); k = B - n; out.append(np.asarray(f(p, np.pad(a, ((0, k), (0, 0))), np.pad(b, ((0, k), (0, 0)), constant_values=True)))[:n])
pi = np.concatenate(out).astype(np.float32); assert pi.shape == old.shape and np.isfinite(pi).all() and (pi[~m] < 1e-6).all(), "bad ratings"; act = pi.argmax(1); np.save(D + "/pi.npy", pi); np.save(D + "/act.npy", act)
for k in ("x.npy", "mask.npy", "z.npy", "forced.npy", "text.jsonl"): os.symlink(f"{S}/{k}", f"{D}/{k}")
q = ~fo; print(f"RATE_DONE rows {len(pi)} same top pick as Foul Play {(act == oa)[q].mean():.3f} switch rate net {(act >= 4)[q].mean():.3f} foul play {(oa >= 4)[q].mean():.3f} top prob net {pi.max(1)[q].mean():.3f} foul play {old.max(1)[q].mean():.3f}", flush=True)