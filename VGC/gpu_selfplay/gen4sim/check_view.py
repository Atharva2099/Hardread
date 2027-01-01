"""Compare obs.view with poke-env's view, feature by feature. check_view.py <trace.jsonl> <views npz...>"""
import sys, json, collections
import numpy as np, jax, jax.numpy as jnp
import gen4 as E, obs
D = {}
for f in sys.argv[2:]:
    z = np.load(f)
    for k, x, m, h in zip(z["K"], z["X"], z["Z"], z["S"]): D[tuple(int(v) for v in k)] = (x, m, h)
G = [json.loads(l) for l in open(sys.argv[1])]; B = len(G); L = max(len(g["steps"]) for g in G); print("games", B, "views", len(D), flush=True)
MF = "mv type cat there bp acc prio pp eff stab dmg".split(); EF = "sub seed conf taunt enc yawn p3 p2 p1 fe aqua ingr curse torm ffire rech slow mrise".split()
PN = "sp item ab t1 t2 status there own act faint hp lvl b0 b1 b2 b3 b4 b5 speed atk def spa spd spe acc eva".split() + EF + ["inc", "out", "sc"] + [f"m{i}.{k}" for i in range(4) for k in MF]
N = [f"{r}.{k}" for r in ["me"] + ["bench"] * 5 + ["foe"] + ["fbench"] * 5 for k in PN] + ["f." + k for k in "rain sun sand hail".split() + [f"{o}{k}" for o in ("my", "foe") for k in range(7)] + "tr grav turn mine left force trap faster".split()] + [f"am{i}.{k}" for i in range(4) for k in MF]
team = {k: np.array([[[p[k] for p in s] for s in g["team"]] for g in G], np.int32) for k in (*E.TEAM, "it")}; s = jax.jit(jax.vmap(E.init))(team); step = jax.jit(jax.vmap(E.step)); V = jax.jit(jax.vmap(lambda s: jax.vmap(lambda i: obs.view(s, i))(jnp.arange(2)))); SH = jax.jit(jax.vmap(lambda s: jax.vmap(lambda i: obs.sheet(s, i))(jnp.arange(2)))); shb = []; print("obs size", len(N))
live = np.ones(B, bool); C = collections.Counter(); ex = {}; tot = 0; clean = 0; mk = 0; mx = []
def cmp(j):
    global tot, clean, mk
    o, m, _ = (np.asarray(x) for x in V(s)); h = np.asarray(SH(s))
    for i, g in enumerate(G):
        if not live[i]: continue
        for p in (0, 1):
            r = D.get((g["n"], j, p))
            if r is None: continue
            if (h[i, p] != r[2]).any(): shb.append((i, j, p, h[i, p].astype(int).tolist(), r[2].astype(int).tolist()))
            tot += 1; bad = np.flatnonzero(np.abs(o[i, p] - r[0]) > 2e-3); clean += not len(bad); names = {N[b] for b in bad}
            for n in names: C[n] += 1
            for b in bad:
                e = ex.setdefault(N[b], [])
                if len(e) < 3 and (not e or e[-1][0] != i): e.append((i, j, p, round(float(o[i, p, b]), 4), round(float(r[0][b]), 4)))
            if (m[i, p] & ~r[1]).any() or ((r[1] & ~m[i, p]).any() and r[0][N.index("f.trap")] == 0): mk += 1; mx.append((i, j, p, m[i, p].astype(int).tolist(), r[1].astype(int).tolist()))
cmp(-1)
for j in range(L):
    on = np.array([live[i] and j < len(g["steps"]) for i, g in enumerate(G)]); act = np.zeros((B, 2), np.int32); R = np.zeros((B, 3, E.NL, E.K), np.uint32)
    if not on.any(): break
    for i in np.flatnonzero(on):
        q = G[i]["steps"][j]; act[i] = q["a"]
        for p, lab, k, raw in q["r"]:
            if 0 <= p <= 2 and k < E.K: R[i, p, E.LAB[lab], k] = raw
    s = step(s, act, R); hp, rq = np.asarray(s["t_hp"]), np.asarray(s["ended"])
    for i, g in enumerate(G):
        if not on[i] or rq[i] or j == len(g["steps"]) - 1 or hp[i].tolist() != [[t[0] for t in x["t"]] for x in g["steps"][j]["o"]["s"]]: live[i] = False
    cmp(j)
print(f"VIEW decisions {tot} identical {clean} ({clean/tot:.4%}) mask problems {mk}", mx[:4]); print(f"SHEET identical {tot-len(shb)} of {tot}"); [print("  ", x) for x in shb[:12]]
def show(i, j, p):
    g = G[i]; q = g["steps"][j] if j >= 0 else None; nm = E.D["species"]; return " / ".join(nm[g["team"][k][(q["o"] if q else g["s0"])["s"][k]["ai"]]["sp"]] for k in (p, 1 - p)) + " :: " + (q["log"].replace("\n", " ")[:420] if q else "start")
for n, c in C.most_common(28):
    print(f"\n### {n} wrong in {c}")
    for i, j, p, a, b in ex[n][:2]: print("  ", (i, j, p), "sim", a, "real", b, "|", show(i, j, p))