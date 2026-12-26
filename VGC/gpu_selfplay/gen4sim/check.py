"""Replay Showdown traces through the JAX engine and report the first difference per game. check.py <trace.jsonl> [max]"""
import sys, json, collections, time
import numpy as np, jax, jax.numpy as jnp
import gen4 as E
from functools import partial
G = [json.loads(l) for l in open(sys.argv[1])][:int(sys.argv[2]) if len(sys.argv) > 2 else None]; B = len(G); L = max(len(g["steps"]) for g in G); nm = E.D
team = {k: np.array([[[p[k] for p in s] for s in g["team"]] for g in G], np.int32) for k in (*E.TEAM, "it")}
t = time.time(); init = jax.jit(jax.vmap(E.init)); step = jax.jit(jax.vmap(E.step)); leg = jax.jit(jax.vmap(E.legal)); s = init(team); jax.block_until_ready(s); print("init compile", round(time.time() - t, 1), "games", B, "max steps", L, flush=True)
def view(s, l, w, i):
    g = lambda k: s[k][i]; o = dict(turn=int(g("turn")), ended=int(g("ended") > 0), w=int(g("w")), wt=int(g("wt")) if g("w") else 0, tr=int(g("tr")), phase=int(g("phase")), win=int(w[i])); 
    for k in (0, 1):
        al = g("hp")[k] > 0; n = f"s{k}."; q = lambda x: s[x][i][k]; hp = q("t_hp"); st = np.where(hp > 0, q("t_stat"), 0)
        o |= {n + "ai": int(q("ai")), n + "hp": hp.tolist(), n + "stat": st.tolist(), n + "item": q("t_it").tolist(), n + "slp": np.where(st == 3, q("t_stt"), 0).tolist(), n + "tpp": [[int(v) for v, m in zip(a, b) if m] for a, b in zip(q("t_pp"), q("t_mv"))], n + "spk": int(q("spk")), n + "tspk": int(q("tspk")), n + "legal": l[i][k].astype(int).tolist()}
        o |= {n + "b": q("b").tolist() if al else 0, n + "ab": int(q("ab")) if al else 0, n + "sub": int(q("sub")) if al else 0, n + "conf": int(q("conf")) if al else 0, n + "pp": [int(v) for v, m in zip(q("pp"), q("mv")) if m] if al else 0, n + "stg": int(q("stt")) if al and q("stat") == 6 else 0} | {n + x: int(q(x)) if al else 0 for x in ("enc", "taunt", "lkd", "seed", "yawn")}
    return o
def ref(o):
    r = {k: o[k] for k in ("turn", "ended", "w", "wt", "tr", "phase", "win")}
    for k in (0, 1):
        q = o["s"][k]; n = f"s{k}."; r |= {n + "hp": [x[0] for x in q["t"]], n + "stat": [x[1] for x in q["t"]], n + "item": [x[2] for x in q["t"]], n + "slp": [x[3] if x[0] else 0 for x in q["t"]], n + "tpp": [x[4] for x in q["t"]]} | {n + x: q[x] for x in ("ai", "spk", "tspk", "legal", "b", "ab", "sub", "conf", "pp", "stg", "enc", "taunt", "lkd", "seed", "yawn")}
    return r
def diff(a, b): 
    if b["ended"] and a["ended"]: ks = ["win"] + [k for k in b if k.endswith(".hp")]
    else: ks = list(b)
    return {k: (a[k], b[k]) for k in ks if a[k] != b[k] and not (b["phase"] and k.endswith("stg"))}  # toxic counter resets a moment later while a replacement is pending
npy = lambda x: jax.tree.map(np.asarray, x); live = np.ones(B, bool); bad = []; ok = 0; nst = 0; ties = 0; W = jax.jit(jax.vmap(E.winner))
S = npy(s); l = npy(leg(s)); w = npy(W(s))
for i, g in enumerate(G):
    d = diff(view(S, l, w, i), ref(g["s0"]))
    if d: live[i] = False; bad.append((i, -1, d, g["t0"]))
for j in range(L):
    act = np.zeros((B, 2), np.int32); R = np.zeros((B, 3, E.NL, E.K), np.uint32); on = np.array([live[i] and j < len(g["steps"]) for i, g in enumerate(G)])
    if not on.any(): break
    for i in np.flatnonzero(on):
        q = G[i]["steps"][j]; act[i] = q["a"]
        for p, lab, k, raw in q["r"]:
            if p < 0 or p > 2 or k >= E.K: print("TAPE", i, j, p, lab, k); continue
            R[i, p, E.LAB[lab], k] = raw
    s = step(s, act, R); S = npy(s); l = npy(leg(s)); w = npy(W(s))
    if j == 0: print("step compile", round(time.time() - t, 1), flush=True)
    for i in np.flatnonzero(on):
        q = G[i]["steps"][j]; d = diff(view(S, l, w, i), ref(q["o"])); nst += 1
        if d: live[i] = False; bad.append((i, j, d, q["tie"]))
        elif j == len(G[i]["steps"]) - 1: ok += 1
print("STEPS", nst, "GAMES_OK", ok, "of", B, "bad", len(bad), "bad with speed tie", sum(1 for b in bad if b[3]))
C = collections.Counter(); ex = {}
for i, j, d, tie in bad:
    key = ("TIE " if tie else "") + ",".join(sorted({k.split(".")[-1] for k in d})); C[key] += 1; ex.setdefault(key, []).append((i, j, d))
use = collections.Counter(p.split("|")[3] for g in G for q in g["steps"] for p in q["log"].split("\n") if p.startswith("|move|")); print("COVER moves used", len(use), "rarest", use.most_common()[:-26:-1])
ab = collections.Counter(nm["abilities"][o["ab"]] for g in G for q in g["steps"] for o in q["o"]["s"] if o["ab"]); print("COVER abilities active", len(ab), "of", len(nm["abilities"]) - 1, "rarest", ab.most_common()[:-13:-1])
for key, n in C.most_common(16):
    print("\n###", n, key)
    for i, j, d in ex[key][:3 if n > 3 else 1]:
        g = G[i]; print("-- game", i, "step", j, {k: v for k, v in d.items() if k != "s0.legal" and k != "s1.legal"} or d)
        if j >= 0:
            pr = g["s0"] if j == 0 else g["steps"][j - 1]["o"]
            for k in (0, 1): a = pr["s"][k]; m = g["team"][k][a["ai"]]; print("  side", k, nm["species"][m["sp"]], "hp", a["t"][a["ai"]][:3], m["mhp"], nm["abilities"][a["ab"] or 0], nm["items"][a["t"][a["ai"]][2]], [nm["moves"][x]["id"] for x in m["mv"]])
            print("  act", g["steps"][j]["a"], g["steps"][j]["log"].replace("\n", " ")[:900])