"""Self-play training on the GPU simulator.
sp.py parity <net.npz>                     JAX net == PyTorch net?
sp.py arena <teams.npy> <games> a=net.npz b=net.npz ...   every pair, net picks its best move
sp.py train <teams.npy> <init.npz> <outdir> <million decisions> <lr> [envs] [steps] [epochs] [ent] [minibatches] [pool] [gamma] [lambda] [clip] [lr decay share]"""
import sys, os, json, time, functools
import numpy as np, jax, jax.numpy as jnp
import gen4 as E, obs, jnet
W = jnp.where; SEAT = jnp.arange(2)
def teams(path):
    t = np.load(path); f = lambda a, b=None: jnp.asarray(t[:, :, a] if b is None else t[:, :, a:b]); return dict(sp=f(0), lvl=f(1), gen=f(2), mhp=f(3), st=f(4, 9), mv=f(9, 13), hpt=f(13), hpp=f(14), ab=f(15), it=f(16))
def fresh(TM, key): i = jax.random.randint(key, (2,), 0, TM["sp"].shape[0]); return E.init({k: v[i] for k, v in TM.items()})
view = jax.vmap(lambda s: jax.vmap(lambda i: obs.view(s, i))(SEAT))
sheet = jax.vmap(lambda s: jax.vmap(lambda i: obs.sheet(s, i))(SEAT))
def env_step(TM, s, a9, amap, key):
    """a9 [B,2] -> next states (finished games restart), done, result for side 0 (+1/0/-1), capped"""
    B = a9.shape[0]; ks = jax.random.split(key, 2 * B); act = jnp.take_along_axis(amap, a9[..., None], 2)[..., 0]
    n = jax.vmap(lambda s, a, k: E.step(s, a, E.dice(k)))(s, act, ks[:B]); w = jax.vmap(E.winner)(n); end = n["ended"] > 0; cap = ~end & (n["turn"] > 300); done = end | cap; new = jax.vmap(lambda k: fresh(TM, k))(ks[B:])
    return {k: W(done.reshape((B,) + (1,) * (v.ndim - 1)), new[k], v) for k, v in n.items()}, done, w, cap
start = lambda TM, B, key: jax.vmap(lambda k: fresh(TM, k))(jax.random.split(key, B))
mask_ = lambda z, m: W(m, z, -1e9)
@functools.partial(jax.jit, static_argnums=(4, 5))
def match(TM, pa, pb, key, B, T, greedy=True):
    """Each battle counted once: first finished game per env. a sits on side 0 in even envs."""
    side = jnp.arange(B) % 2; k0, k1 = jax.random.split(key); s = start(TM, B, k0)
    def f(c, k):
        s, fin, res = c; o, m, am = view(s); r = jnp.arange(B); za, _ = jnet.forward(pa, o[r, side]); zb, _ = jnet.forward(pb, o[r, 1 - side]); a = jnp.zeros((B, 2), jnp.int32).at[r, side].set(mask_(za, m[r, side]).argmax(-1)).at[r, 1 - side].set(mask_(zb, m[r, 1 - side]).argmax(-1))
        s, d, w, cap = env_step(TM, s, a, am, k); wa = W(cap, 0, W(side == 0, w, -w)); res = W(d & ~fin, wa, res); return (s, fin | d, res), None
    (s, fin, res), _ = jax.lax.scan(f, (s, jnp.zeros(B, bool), jnp.zeros(B, jnp.int32)), jax.random.split(k1, T)); return (res > 0).sum(), (res < 0).sum(), fin.sum()
def main_train(tp, init, out, mil, lr0, B=4096, T=64, EP=2, ENT=0.01, MB=16, NP=4, GAM=0.999, LAM=0.95, CLIP=0.2, DEC=1.0):   # DEC: share of the run, at its end, over which lr decays
    os.makedirs(out + "/pool", exist_ok=True); TM = teams(tp); p = jnet.load(init); p0 = p; H = B // 2; Q = H // NP; r2 = jnp.arange(H, B); sd = r2 % 2; NL = B + H
    li = jnp.concatenate([jnp.arange(0, 2 * H), 2 * r2 + sd]); oi = (2 * r2 + 1 - sd).reshape(NP, Q)   # flat seat = 2*env+side. first half: both seats learn; second half: one seat learns, the other is a past version
    def roll(p, opp, s, key):
        def f(s, k):
            ka, kb, kc = jax.random.split(k, 3); o, m, am = view(s); o2, m2 = o.reshape(2 * B, -1), m.reshape(2 * B, 9); x, mk = o2[li], m2[li]; z, v = jnet.forward(p, x); z = mask_(z, mk); a = jax.random.categorical(ka, z); lp = jnp.take_along_axis(jax.nn.log_softmax(z), a[:, None], 1)[:, 0]
            zo = jax.vmap(lambda q, x: jnet.forward(q, x)[0])(opp, o2[oi]); ao = jax.random.categorical(kb, mask_(zo, m2[oi])); a9 = jnp.zeros(2 * B, jnp.int32).at[li].set(a).at[oi].set(ao).reshape(B, 2)
            s, d, w, cap = env_step(TM, s, a9, am, kc); R = W(cap[:, None], -1, jnp.stack([w, -w], 1)).astype(jnp.float32).reshape(-1)[li]; D = jnp.repeat(d, 2)[li]; won = W(d[r2] & ~cap[r2], W(sd == 0, w[r2], -w[r2]), 0).reshape(NP, Q)
            return s, (dict(x=x, m=mk, a=a, lp=lp, v=v, ok=mk.any(-1), r=W(D, R, 0.0), d=D), (won > 0).sum(1), d[r2].reshape(NP, Q).sum(1), d.sum(), cap.sum())
        s, (b, w, g, n, c) = jax.lax.scan(f, s, jax.random.split(key, T)); o, m, _ = view(s); _, nv = jnet.forward(p, o.reshape(2 * B, -1)[li])
        def gae(c, t):   # seats with nothing to decide are passed over; a game ending there still pays the last real decision
            nv, la = c; ok, d = t["ok"], t["d"]; bv = W(d, t["r"], GAM * nv); bl = W(d, 0.0, la); de = bv - t["v"]; ad = de + GAM * LAM * bl; return (W(ok, t["v"], W(d, t["r"], nv)), W(ok, ad, bl)), ad
        _, adv = jax.lax.scan(gae, (nv, jnp.zeros(NL)), {k: b[k] for k in ("ok", "d", "r", "v")}, reverse=True); b = {k: v.reshape((T * NL,) + v.shape[2:]) for k, v in b.items()}; b["adv"] = adv.reshape(-1); b["ret"] = b["adv"] + b["v"]; return s, b, w.sum(0), g.sum(0), n.sum(), c.sum()
    def loss(p, b):
        z, v = jnet.forward(p, b["x"]); ok = b["ok"].astype(jnp.float32); n = jnp.maximum(ok.sum(), 1); mean = lambda x: (W(b["ok"], x, 0.0)).sum() / n; l = jax.nn.log_softmax(mask_(z, b["m"])); lp = jnp.take_along_axis(l, b["a"][:, None], 1)[:, 0]; ent = mean(-(jnp.exp(l) * W(b["m"], l, 0.0)).sum(-1)); lr_ = W(b["ok"], lp - b["lp"], 0.0); r = jnp.exp(lr_)
        a = b["adv"]; mu = mean(a); a = (a - mu) / (jnp.sqrt(mean((a - mu) ** 2)) + 1e-8); pg = mean(jnp.maximum(-a * r, -a * jnp.clip(r, 1 - CLIP, 1 + CLIP))); vl = 0.5 * mean((v - b["ret"]) ** 2)
        return pg - ENT * ent + 0.5 * vl, dict(pg=pg, vl=vl, ent=ent, kl=mean(r - 1 - lr_), clip=mean((jnp.abs(r - 1) > CLIP).astype(jnp.float32)))
    def upd(p, op, b, key, lr):
        n = T * NL; mb = n // MB; ix = jnp.concatenate([jax.random.permutation(k, n)[:mb * MB].reshape(MB, mb) for k in jax.random.split(key, EP)])
        def f(c, i):
            p, (m, v, t) = c; (_, st), g = jax.value_and_grad(loss, has_aux=True)(p, {k: x[i] for k, x in b.items()}); gn = jnp.sqrt(sum((x ** 2).sum() for x in g.values())); g = {k: x * jnp.minimum(1.0, 0.5 / (gn + 1e-6)) for k, x in g.items()}; t = t + 1
            m = {k: 0.9 * m[k] + 0.1 * g[k] for k in g}; v = {k: 0.999 * v[k] + 0.001 * g[k] ** 2 for k in g}; p = {k: p[k] - lr * (m[k] / (1 - 0.9 ** t)) / (jnp.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-5) for k in p}; return (p, (m, v, t)), st | dict(gn=gn)
        (p, op), st = jax.lax.scan(f, (p, op), ix); ok = b["ok"]; vr = lambda x: jnp.var(x, where=ok); return p, op, {k: v.mean() for k, v in st.items()} | dict(ev=1 - vr(b["ret"] - b["v"]) / vr(b["ret"]), ok=ok.sum())
    roll, upd = jax.jit(roll), jax.jit(upd, donate_argnums=(2,)); op = ({k: jnp.zeros_like(v) for k, v in p.items()}, {k: jnp.zeros_like(v) for k, v in p.items()}, jnp.float32(0)); key = jax.random.key(int(os.environ.get("SEED", 0)), impl="rbg"); key, k = jax.random.split(key); s = jax.jit(lambda k: start(TM, B, k))(k)
    save = lambda f, p: np.savez(f, **{"p." + k: np.asarray(v) for k, v in p.items()}); pool = [jax.tree.map(np.asarray, p)]; rec = [[0.5, 1.0]]; rng = np.random.default_rng(0); tot, u, games = 0, 0, 0; goal = mil * 1e6; t0 = time.time(); NU = max(1, int(goal / (T * NL * 0.93))); SN = max(1, NU // 40); log = open(out + "/log.jsonl", "a"); print("updates", NU, "snapshot every", SN, "batch", T * NL, flush=True)
    ew, eg = np.zeros(NP), np.zeros(NP)
    while tot < goal:
        if u % 10 == 0:   # opponents: newest version + past ones, harder ones more often
            wr = np.array([a / b for a, b in rec]); q = (1 - wr) ** 2 + 0.05; ch = [len(pool) - 1] + list(rng.choice(len(pool), NP - 1, p=q / q.sum())); opp = {k: jnp.stack([jnp.asarray(pool[c][k]) for c in ch]) for k in p}
        key, a, b_ = jax.random.split(key, 3); lr = lr0 * max(0.05, min(1.0, (1 - tot / goal) / DEC)); s, b, w, g, n, c = roll(p, opp, s, a); p, op, st = upd(p, op, b, b_, lr); st = {k: float(v) for k, v in st.items()}; tot += int(st["ok"]); games += int(n); u += 1
        for c_, x, y in zip(ch, np.asarray(w), np.asarray(g)): rec[c_][0] = rec[c_][0] * 0.9 + float(x); rec[c_][1] = rec[c_][1] * 0.9 + float(y)
        if u == 1: t1, tot1 = time.time(), tot; print(f"first update {t1-t0:.0f}s", flush=True)
        if u % SN == 0: pool.append(jax.tree.map(np.asarray, p)); rec.append([0.5, 1.0]); save(f"{out}/pool/snap_{u:05d}.npz", p); save(out + "/net.tmp.npz", p); os.replace(out + "/net.tmp.npz", out + "/net.npz")
        if not np.isfinite(st["vl"]): raise SystemExit("NaN")
        if u % SN == 0 or u <= 3:
            key, k = jax.random.split(key); aw, bw, f = match(TM, p, p0, k, 2048, 400); r = dict(u=u, mil=round(tot / 1e6, 2), games=games, sps=round((tot - tot1) / max(time.time() - t1, 1e-9)) if u > 1 else 0, vs_init=round(float(aw) / float(f), 4), cap=int(c), lr=lr, wr_pool=[round(a / b, 3) for a, b in rec[-4:]]) | {k: round(v, 4) for k, v in st.items()}; print(json.dumps(r), flush=True); log.write(json.dumps(r) + "\n"); log.flush()
    save(out + "/net.npz", p); print(f"TRAIN_DONE {tot/1e6:.1f}M decisions {games} games {time.time()-t0:.0f}s", flush=True)
def main_gen(tp, out, rows, teacher, other, B=4096, K=1024, T=64, seed=7):
    """Teacher-rated positions for Qwen, same files as bc_full1/data. Half the games teacher vs itself, half teacher vs a weaker net; the teacher rates every kept position.
    g = random bucket 0..2599 per game, so train/val/test never share a game."""
    os.makedirs(out); TM = teams(tp); pt, po = jnet.load(teacher), jnet.load(other); H = B // 2; e2 = jnp.arange(H, B); oi = 2 * e2 + 1 - e2 % 2
    @jax.jit
    def roll(pt, po, s, key):
        def f(s, k):
            ka, kb, kc, kd = jax.random.split(k, 4); o, m, am = view(s); own = sheet(s).reshape(2 * B, -1); x, mk = o.reshape(2 * B, -1), m.reshape(2 * B, 9); z = mask_(jnet.forward(pt, x)[0], mk); a = jax.random.categorical(ka, z); a = a.at[oi].set(jax.random.categorical(kb, mask_(jnet.forward(po, x[oi])[0], mk[oi])))
            s, d, w, cap = env_step(TM, s, a.reshape(B, 2), am, kc); i = jax.random.permutation(kd, 2 * B)[:K]; return s, (x[i], mk[i], jax.nn.softmax(z[i]), i, d, w, cap, own[i])
        return jax.lax.scan(f, s, jax.random.split(key, T))
    key = jax.random.key(seed, impl="rbg"); key, k = jax.random.split(key); s = jax.jit(lambda k: start(TM, B, k))(k); cnt = np.zeros(B, np.int64); res = {}; R = []; n = 0; t0 = time.time()
    while n < rows * 1.05:
        key, k = jax.random.split(key); s, y = roll(pt, po, s, k); x, m, pi, i, d, w, cap, own = map(np.asarray, y)
        for t in range(T):
            ok = m[t].sum(1) > 1; j = i[t][ok]; R.append((x[t][ok], m[t][ok], pi[t][ok], cnt[j // 2] * B + j // 2, j % 2, own[t][ok])); n += len(j)
            for e in np.flatnonzero(d[t]): res[cnt[e] * B + e] = 9 if cap[t][e] else int(w[t][e])
            cnt += d[t]
    x, m, pi, gid, seat, own = (np.concatenate(c) for c in zip(*R)); del R; w = np.array([res.get(g, 7) for g in gid]); keep = np.flatnonzero(w != 7)[:rows]; x, m, pi, gid, seat, w = x[keep], m[keep], pi[keep], gid[keep], seat[keep], w[keep]; own = own[keep]
    z = np.where(w == 9, -1, np.where(seat == 0, w, -w)).astype(np.float32); act = pi.argmax(1); u, inv = np.unique(gid, return_inverse=True); g = (np.random.default_rng(0).permutation(len(u)) % 2600)[inv]
    for n_, v in dict(x=x.astype(np.float32), own=own.astype(np.float32), mask=m, pi=pi.astype(np.float32), z=z, forced=np.zeros(len(x), bool), act=act).items(): np.save(f"{out}/{n_}.npy", v)
    with open(out + "/text.jsonl", "w") as f: f.writelines(f'{{"i": {i}, "g": {b}, "state": ""}}\n' for i, b in enumerate(g))
    print(f"GEN_DONE rows {len(x)} games {len(u)} switch {(act >= 4).mean():.3f} pi on switches {pi[:, 4:].sum(1).mean():.3f} top prob {pi.max(1).mean():.3f} mean z {z.mean():.3f} options {m.sum(1).mean():.2f} capped {(w == 9).mean():.4f} {time.time()-t0:.0f}s", flush=True)
if __name__ == "__main__":
    md, a = sys.argv[1], sys.argv[2:]
    if md == "parity":
        for f in a:
            z = np.load(f); p = jnet.load(f)
            for dt in (jnp.float32, jnp.bfloat16): l, v = jnet.forward(p, jnp.asarray(z["x"]), dt); print("PARITY", os.path.basename(f), dt.__name__, "max logit diff", float(jnp.abs(l - z["logits"]).max()), "value diff", float(jnp.abs(v - z["value"]).max()))
    elif md == "arena":
        TM = teams(a[0]); N = int(a[1]); P = [(x.split("=")[0], jnet.load(x.split("=")[1])) for x in a[2:]]
        for i in range(len(P)):
            for j in range(i + 1, len(P)): x, y, f = match(TM, P[i][1], P[j][1], jax.random.key(i * 10 + j, impl="rbg"), N, 700); w = float(x) / float(f); print(f"SIM {P[i][0]} vs {P[j][0]}: {w:.4f} +-{1.96*(w*(1-w)/N)**.5:.4f} losses {int(y)} finished {int(f)}/{N}", flush=True)
    elif md == "profile":
        TM = teams(a[0]); p = jnet.load(a[1]); B = 4096; k = jax.random.key(0, impl="rbg"); s = jax.jit(lambda k: start(TM, B, k))(k); o, m, _ = jax.jit(view)(s); x = jnp.tile(o.reshape(-1, o.shape[-1]), (3, 1)); m = jnp.tile(m.reshape(-1, 9), (3, 1)); print("batch", x.shape, flush=True)
        def tm(n, f, *z):
            t = time.time(); jax.block_until_ready(f(*z)); c = time.time() - t; t = time.time()
            for _ in range(3): jax.block_until_ready(f(*z))
            e = (time.time() - t) / 3; print(f"PROFILE {n}: {e*1000:.1f} ms, {x.shape[0]/e:,.0f}/s (compile {c:.0f}s)", flush=True)
        def l(dt): return lambda p, x: (lambda z, v: jnp.square(mask_(z, m).max(-1)).mean() + jnp.square(v).mean())(*jnet.forward(p, x, dt))
        tm("view", jax.jit(view), s); tm("forward bf16", jax.jit(jnet.forward), p, x)
        for n, dt in (("bf16", jnp.bfloat16), ("f32", jnp.float32)): tm("grad " + n, jax.jit(jax.grad(l(dt))), p, x)
        tm("shuffle", jax.jit(lambda k: jax.random.permutation(k, 393216)), k)
    elif md == "grow": import belief; belief.grow(a[0], a[1])
    elif md == "gen": main_gen(a[0], a[1], int(a[2]), a[3], a[4])
    else: main_train(a[0], a[1], a[2], float(a[3]), float(a[4]), *[t(x) for t, x in zip((int, int, int, float, int, int, float, float, float, float), a[5:])])