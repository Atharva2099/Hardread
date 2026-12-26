"""What the opponent probably has: likely unseen moves, items and abilities, and how hard they could hit us.
Everything is worked out from net's own input vector plus a table of generated sets (sets.npz), with one formula shared by JAX and PyTorch (xp = jnp or torch). No hidden information is used.
belief.py build <teams.npy> <obs_tables.json> <sets.npz>"""
import os, sys
import numpy as np
PR, PI, PF, R_MAX = 91, 6, 41, 96
FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sets.npz")
def table(conv): z = np.load(FILE); return {k: conv(z[k]) for k in z.files}
def feats(xp, K, x, integer, amax, softmax):
    """x [B,1162] float32 -> [(ids [B,6,V], chance [B,6,V]) for moves, items, abilities], threat [B,12,2]"""
    B = x.shape[0]; p = x[:, :12 * PR].reshape(B, 12, PR); ids = integer(p[..., :PI]); s = p[..., PI:PI + PF]; seen = integer(p[..., PI + PF:].reshape(B, 12, 4, 11)[..., 0])[:, 6:]
    sp = K["sidx"][ids[:, 6:, 0]]; it, ab = ids[:, 6:, 1, None], ids[:, 6:, 2, None]; RM = K["RM"][sp]
    gone = ((seen[:, :, None, :, None] != RM[:, :, :, None, :]).all(-1) & (seen != 0)[:, :, None, :]).sum(-1)   # revealed moves this set does not contain
    odd = ((it != 0) & (K["RI"][sp] != it)) * 1.0 + ((ab != 0) & (K["RB"][sp] != ab)) * 1.0
    P = softmax(K["LC"][sp] - 7.0 * gone - 3.0 * odd)                                                             # soft, so tricked items or copied moves never leave zero sets
    voc = []
    for v, o in (("VM", "OM"), ("VI", "OI"), ("VB", "OB")): voc.append((K[v][sp], xp.einsum("bfr,bfrv->bfv", P, K[o][sp])))
    vm, q = voc[0]; voc[0] = (vm, q * (vm[..., None] != seen[:, :, None, :]).all(-1))
    base = xp.round(s[..., 6:12] * 150); L = xp.round(s[..., 5:6] * 100); core = xp.floor((2 * base + 52) * L / 100 + 1e-3); bo = xp.round(s[..., 13:20] * 6); mu = (2 + bo.clip(0, 6)) / (2 - bo.clip(-6, 0))
    hp = core[..., 0] + L[..., 0] + 10; burn = 1 - 0.5 * (ids[..., 5] == 1); at = xp.stack([(core[..., 1] + 5) * mu[..., 0] * burn, (core[..., 3] + 5) * mu[..., 2]], -1); de = xp.stack([(core[..., 2] + 5) * mu[..., 1], (core[..., 4] + 5) * mu[..., 3]], -1)
    ty = ids[..., 3:5]; soak = K["absorb"][ids[..., 2]]; up = s[..., 0] * (1 - s[..., 3]); frac = s[..., 4]; lv = L[..., 0]
    def hit(mi, a, d):
        """best hit of every set: mi [B,n,R,4]; a, d index lists into the 12 rows, one of them length 1 -> expected share of full HP, chance of a knockout"""
        g = lambda v, i: v[:, i][:, :, None, None]; t, sc, bp, fx = K["mt"][mi], K["ms"][mi], K["mb"][mi], K["mf"][mi]
        e = K["chart"][t, g(ty[..., 0], d)] * K["chart"][t, g(ty[..., 1], d)] * (1.0 - ((t == g(soak, d)) & (t > 0)) * 1.0); stab = 1 + 0.5 * ((t > 0) & ((t == g(ty[..., 0], a)) | (t == g(ty[..., 1], a))))
        A = g(at[..., 0], a) * (1 - sc) + g(at[..., 1], a) * sc; D = g(de[..., 0], d) * (1 - sc) + g(de[..., 1], d) * sc; H = g(hp, d).clip(1, 9999)
        y = ((2 * g(lv, a) / 5 + 2) * bp * A / D.clip(1, 9999) / 50 + 2) * stab * 0.925 * (bp > 0) * e / H; y = y * (1 - fx) + fx * (e > 0) * g(lv, a) / H
        return amax(y.clip(0, 2))
    RA = K["RA"][sp]; mine, foes, me, foe = np.arange(6), np.arange(6, 12), np.array([0]), np.array([6])
    y1 = hit(RA[:, :1], foe, mine); w1 = P[:, :1]; k1 = up[:, :6] * up[:, 6:7]; y2 = hit(RA, foes, me); k2 = up[:, 6:] * up[:, :1]
    f = lambda y, w, h, k: xp.stack([(y * w).sum(-1) * k, ((y >= h[..., None]) * w).sum(-1) * k], -1)
    return voc, xp.concatenate([f(y1, w1, frac[:, :6], k1), f(y2, P, frac[:, :1], k2)], 1)
def grow(src, dst):
    """Add the new inputs with zero weights: the grown net starts out playing exactly like the old one."""
    z = dict(np.load(src)); d = z["p.role.weight"].shape[1]; n = sum(z[f"p.{k}.weight"].shape[1] for k in ("mv", "it", "ab"))
    z |= {"p.bel.weight": np.zeros((d, n), np.float32), "p.bel.bias": np.zeros(d, np.float32), "p.thr.weight": np.zeros((d, 2), np.float32), "p.thr.bias": np.zeros(d, np.float32)}; np.savez(dst, **{k: v for k, v in z.items() if k.startswith("p.")}); print("GROWN", dst)
def build(teams, tables, out):
    import json, collections as C
    O = json.load(open(tables)); t = np.load(teams).reshape(-1, 17); ti = O["type_map"]; HP0 = O["hp_first"]; num = np.array(O["mv_num"], float); mid, spi, iti, abi = (np.array(O[k]) for k in ("mv_id", "sp_id", "it_id", "ab_id"))
    import tokens as T; plain = [i for i in range(HP0) if mid[i] == T.MV["hiddenpower"]]; assert len(plain) == 1, plain; plain = plain[0]; print("Hidden Power row", plain, "share of moves", float((t[:, 9:13] == plain).mean()))
    D = C.defaultdict(C.Counter)
    for r in t: D[int(spi[r[0]])][(tuple(sorted((int(m), HP0 + int(r[13]) if m == plain else int(m)) for m in r[9:13])), int(iti[r[16]]), int(abi[r[15]]))] += 1
    ks = sorted(D); S = len(ks) + 1; R = min(R_MAX, max(len(c) for c in D.values())); print("species", len(ks), "sets per species: median", np.median([len(c) for c in D.values()]), "max", max(len(c) for c in D.values()), "kept", R, "share of Pokemon covered", sum(n for c in D.values() for _, n in c.most_common(R)) / len(t))
    z = dict(sidx=np.zeros(max(max(spi), max(ks)) + 1000, np.int32), RM=np.zeros((S, R, 4), np.int32), RA=np.zeros((S, R, 4), np.int32), RI=np.zeros((S, R), np.int32), RB=np.zeros((S, R), np.int32), LC=np.full((S, R), -1e4, np.float32)); z["LC"][0, 0] = 0
    vs = {k: [[] for _ in range(S)] for k in "MIB"}
    for i, k in enumerate(ks, 1):
        z["sidx"][k] = i
        for j, ((ms, it, ab), n) in enumerate(D[k].most_common(R)):
            z["LC"][i, j] = np.log(n)
            for q, (m, at) in enumerate(ms): z["RM"][i, j, q] = mid[m]; z["RA"][i, j, q] = at
            z["RI"][i, j], z["RB"][i, j] = it, ab
        for c, a in (("M", z["RM"][i].ravel()), ("I", z["RI"][i]), ("B", z["RB"][i])): vs[c][i] = [v for v in np.unique(a) if v]
    for c, key in (("M", "RM"), ("I", "RI"), ("B", "RB")):
        V = max(map(len, vs[c])); a = np.zeros((S, V), np.int32); o = np.zeros((S, R, V), np.float32)
        for i in range(1, S):
            for q, v in enumerate(vs[c][i]): a[i, q] = v; h = z[key][i] == v; o[i, :, q] = h.any(-1) if c == "M" else h
        z["V" + c], z["O" + c] = a, o
    cat = np.array(O["mv_cat"]); bp = num[:, 0] * num[:, 3] * (cat != 3); bp[HP0:HP0 + 18][bp[HP0:HP0 + 18] >= 0] = 70
    for n in ("return", "frustration"): bp[mid == T.MV[n]] = 102
    fx = np.isin(mid, [T.MV["seismictoss"], T.MV["nightshade"]]).astype(np.float32); ab = np.zeros(T.N_AB, np.int32)
    for a, ty in T.ABSORB.items(): ab[T.AB[a]] = T.TYPES.index(ty) + 1
    z |= dict(mt=np.array(O["mv_type"], np.int32), ms=(cat == 2).astype(np.float32), mb=bp.astype(np.float32), mf=fx, absorb=ab, chart=np.array(O["chart"], np.float32)); sx = np.zeros(T.N_SP, np.int32); sx[ks] = np.arange(1, S); z["sidx"] = sx; np.savez(out, **z); print("SETS_DONE", {k: v.shape for k, v in z.items()})
if __name__ == "__main__" and sys.argv[1] == "build": build(*sys.argv[2:5])