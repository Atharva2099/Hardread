"""Raw simulator speed with random legal moves and automatic restarts. bench.py <trace.jsonl>"""
import sys, json, time
import numpy as np, jax, jax.numpy as jnp
import gen4 as E
G = [json.loads(l) for _, l in zip(range(2048), open(sys.argv[1]))]; print(jax.devices(), len(G), "team pairs", flush=True)
pool = jax.jit(jax.vmap(E.init))({k: np.array([[[p[k] for p in s] for s in g["team"]] for g in G], np.int32) for k in (*E.TEAM, "it")}); N = len(G)
def one(s, key):
    a, b, c = jax.random.split(key, 3); l = E.legal(s); act = jnp.argmax(jnp.where(l, jax.random.uniform(a, l.shape), -1.0), 1); n = E.step(s, act, E.dice(b)); d = (n["ended"] > 0) | (n["turn"] > 300); i = jax.random.randint(c, (), 0, N)
    return {k: jnp.where(d, pool[k][i], v) for k, v in n.items()}, (d, l.any(1).sum())
def run(s, key):
    B = s["turn"].shape[0]
    def f(s, k): s, (d, m) = jax.vmap(one)(s, jax.random.split(k, B)); return s, (d.sum(), m.sum())
    s, (d, m) = jax.lax.scan(f, s, jax.random.split(key, 100)); return s, d.sum(), m.sum()
run = jax.jit(run)
for B in (1024, 8192, 32768, 65536):
    try:
        s = {k: v[np.arange(B) % N] for k, v in pool.items()}; t = time.time(); s, d, m = jax.block_until_ready(run(s, jax.random.key(0, impl="rbg"))); c = time.time() - t; t = time.time()
        for r in range(3): s, d, m = jax.block_until_ready(run(s, jax.random.key(r + 1, impl="rbg")))
        e = (time.time() - t) / 3; print(f"BENCH battles {B} first {c:.0f}s | {B*100/e:,.0f} battle-steps/s | {int(m)/e:,.0f} player decisions/s | {int(d)/e:,.0f} games/s | mem {(jax.devices()[0].memory_stats() or {}).get('peak_bytes_in_use', 0)/1e9:.1f} GB", flush=True)
    except Exception as x: print("BENCH", B, "failed", str(x)[:300], flush=True)