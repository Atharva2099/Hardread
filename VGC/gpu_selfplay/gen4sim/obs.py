"""Net's view of a simulated battle: same numbers as tokens.encode() on poke-env's Battle, from side i's point of view (only revealed information about the other side)."""
import json, os
import numpy as np, jax, jax.numpy as jnp
import gen4 as E
O = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "obs_tables.json"))); W = jnp.where; I_, A_, M_ = E.I, E.A, E.M
f32 = lambda x: jnp.asarray(np.array(x, np.float32)); i32 = lambda x: jnp.asarray(np.array(x, np.int32))
SPI, SPB, SPTY, SPTRAP = i32(O["sp_id"]), f32(O["sp_base"]), i32(O["sp_types"]), i32(O["sp_trap"]); ABI, ITI = i32(O["ab_id"]), i32(O["it_id"])
MVI, MVT, MVC, MVN = i32(O["mv_id"]), i32(O["mv_type"]), i32(O["mv_cat"]), f32(O["mv_num"])   # num: base power, accuracy, priority/5, expected hits; last rows = Hidden Power by type
CH, TY = f32(O["chart"]), i32(O["type_map"]); HP0 = O["hp_first"]; ABS = i32(O["ab_absorb"]); STM = i32([0, 1, 4, 6, 3, 5, 7])  # sim status -> tokens status
R_, G_ = M_["return"], M_["nightshade"]; SEIS = M_.get("seismictoss", -9)
def eff(t, ty, ab): return W(t == 0, 1.0, W((ABS[ab] == t) & (ab > 0), 0.0, CH[t, ty[..., 0]] * CH[t, ty[..., 1]]))
def mult(b): return W(b >= 0, (2 + b) / 2, 2 / (2 - b))
def dmg(mi, bp, a, d):
    t, c = MVT[mi], MVC[mi]; e = eff(t, d["ty"], d["ab"]); L = a["lvl"].astype(jnp.float32); ph = c == 1; bp = W(mi == R_, 102.0, bp); ka, kd = W(ph, 0, 2), W(ph, 1, 3)
    A, D = a["st"][ka] * mult(a["b"][ka]), d["st"][kd] * mult(d["b"][kd]); A = W(ph & (a["stat"] == E.BRN) & (a["ab"] != A_["guts"]), A * 0.5, A)
    A = W((ph & (a["it"] == I_["choiceband"])) | (~ph & (a["it"] == I_["choicespecs"])), A * 1.5, A); stab = (t > 0) & ((a["ty"][0] == t) | (a["ty"][1] == t))
    x = ((2 * L / 5 + 2) * bp * A / jnp.maximum(D, 1) / 50 + 2) * e * W(stab, 1.5, 1.0) * 0.925 * W(a["it"] == I_["lifeorb"], 1.3, 1.0); x = jnp.minimum(x * MVN[mi, 3] / d["hp"], 2.0)
    x = W((bp == 0) | (e == 0) | (c == 3), 0.0, x); return W((mi == G_) | (mi == SEIS), W(e == 0, 0.0, jnp.minimum(L / d["hp"], 2.0)), x)
def move(m, a, d, own, struggle=False):
    """m = engine move id (0 = empty slot)."""
    hp = own & (m == M_["hiddenpower"]); mi = W(hp, HP0 + a["hpt"], m); bp = W(hp, a["hpp"].astype(jnp.float32), MVN[mi, 0]); t = MVT[mi]; stab = (t > 0) & ((a["ty"][0] == t) | (a["ty"][1] == t))
    r = jnp.stack([MVI[mi], t, MVC[mi], 1.0, bp / 150, MVN[mi, 1], MVN[mi, 2], 1.0, eff(t, d["ty"], d["ab"]) / 4, stab, dmg(mi, bp, a, d)]); return W(m > 0, r, 0.0)
def mon(s, i, j, own):
    """One Pokemon as the viewer sees it."""
    act = s.ai[i] == j; l = s.t_lvl[i, j]; hp, mhp = s.t_hp[i, j], s.t_mhp[i, j]; fm = s.kfm[i, j]; base = SPB[fm]; ff = act & (hp > 0)
    core = jnp.floor((2 * base + 52) * l / 100); est = jnp.concatenate([core[:1] + l + 10, core[1:] + 5]); pct = W(hp == 0, 0, jnp.clip(-(-100 * hp // jnp.maximum(mhp, 1)), 1, W(hp < mhp, 99, 100)))
    ty = SPTY[fm]; ty = W(fm == E.SPX["castform"], jnp.stack([jnp.array([TY[E.T[t]] for t in ("Normal", "Water", "Fire", "Normal", "Ice")])[W(s.t_sp[i, j] == fm, s.kcf[i, j], 0)], 0]), ty); ty = W(ff & (s.cc[i] > 0), jnp.stack([TY[jnp.maximum(s.cc[i] - 1, 0)], 0]), ty)
    st = W(hp == 0, 2, STM[s.kst[i, j]]); mv = W(own, W(ff, s.mv[i], s.t_mv[i, j]), s.kmv[i, j]); z = lambda k: (s[k][i] > 0) & ff
    return dict(sp=s.t_sp[i, j], it=W(own, s.t_it[i, j], s.kit[i, j]), ab=W(own, s.t_ab[i, j], s.kab[i, j]), ty=ty, stat=W(hp == 0, 0, s.kst[i, j]), sti=st, act=act, faint=hp == 0, frac=W(own, hp / jnp.maximum(mhp, 1), pct / 100), lvl=l, base=base,
        st=W(own, s.t_st[i, j].astype(jnp.float32), est[1:]), hp=W(own, mhp.astype(jnp.float32), est[0]), b=W(act, s.b[i], 0), sc=W(hp == 0, s.ksc[i, j], s.ksc[i, j]), mv=mv, hpt=W(act, s.hpt[i], s.t_hpt[i, j]), hpp=W(act, s.hpp[i], s.t_hpp[i, j]),
        ef=jnp.stack([z("sub"), z("seed"), z("conf"), z("taunt"), z("enc"), z("yawn"), *[jnp.bool_(False)] * 6, z("curse"), jnp.bool_(False), z("ffire"), jnp.bool_(False), z("slowc"), jnp.bool_(False)]))
def speed(p): return p["st"][4] * mult(p["b"][4]) * W(p["stat"] == E.PAR, 0.25, 1.0) * W(p["it"] == I_["choicescarf"], 1.5, 1.0)
def row(p, foe, own, there):
    ms = jax.vmap(lambda m: move(m, p, foe, own))(p["mv"]); ft = foe["ty"]; inc = jnp.maximum(eff(ft[0], p["ty"], p["ab"]), W(ft[1] > 0, eff(ft[1], p["ty"], p["ab"]), 0.0)); inc = W(ft[0] == 0, 1.0, inc); out = W(p["faint"], 0.0, ms[:, 10].max())
    f = lambda *x: jnp.stack([jnp.asarray(v, jnp.float32) for v in x])
    r = jnp.concatenate([f(SPI[p["sp"]], ITI[p["it"]], ABI[p["ab"]], p["ty"][0], p["ty"][1], p["sti"], 1.0, own, p["act"], p["faint"], p["frac"], p["lvl"] / 100), p["base"] / 150, f(speed(p) / 400), p["b"] / 6, p["ef"].astype(jnp.float32), f(inc / 4, out, jnp.minimum(p["sc"], 8) / 8), ms.reshape(-1)])
    return W(there, r, 0.0)
def sheet(s, i):
    """Our own stat screen, which view() leaves out: active then bench (view()'s order), each max HP, Atk, Def, SpA, SpD, Spe before boosts (0 if fainted); then the PP of the four move slots (-1 where the game shows none)."""
    s = E.S(s); ix = jnp.arange(6); o = jnp.concatenate([s.ai[i][None], jnp.argsort(W(ix == s.ai[i], 99, ix))[:5]]); st = jnp.concatenate([s.t_mhp[i, o][:, None], s.t_st[i, o]], 1)
    lk = (s.rech[i] > 0) | (s.chg[i] > 0) | (s.lkd[i] > 0) | ~E.usable(s)[i].any(); return jnp.concatenate([W(s.t_hp[i, o][:, None] > 0, st, 0).reshape(-1), W((s.phase == 0) & ~lk & (s.mv[i] > 0), s.pp[i], -1)]).astype(jnp.float32)
def view(s, i):
    """-> (obs vector, legal mask[9], action map[9] -> engine action)"""
    s = E.S(s); f = 1 - i; ix = jnp.arange(6); bench = jnp.argsort(W(ix == s.ai[i], 99, ix))[:5]; me, op = mon(s, i, s.ai[i], True), mon(s, f, s.ai[f], False)
    od = jnp.argsort(W((ix == s.ai[f]) | (s.ksn[f] == 0), 99, s.ksn[f]))[:5]; seen = (s.ksn[f][od] > 0) & (od != s.ai[f])
    rows = [row(me, op, True, True)[None], jax.vmap(lambda j: row(mon(s, i, j, True), op, True, True))(bench), row(op, me, False, True)[None], jax.vmap(lambda j, t: row(mon(s, f, j, False), me, False, t))(od, seen)]
    fl = lambda x: jnp.asarray(x, jnp.float32); force = (s.phase == 1) & (s.reqs[i] > 0); lk = (s.rech[i] > 0) | (s.chg[i] > 0) | (s.lkd[i] > 0); tb = SPTRAP[s.sp[f]] > 0; up = s.hp[f] > 0
    trap = up & (((tb[0] | E.isab(s, f, "shadowtag")) & ~E.isab(s, i, "shadowtag")) | ((tb[1] | E.isab(s, f, "arenatrap")) & E.grounded(s, i)) | ((tb[2] | E.isab(s, f, "magnetpull")) & E.has(s, i, "Steel"))); sc = lambda k: [s.spk[k] / 3, s.tspk[k] / 3, *[0.0] * 5]
    fld = jnp.stack([fl(v) for v in [*[s.w == k for k in (1, 2, 3, 4)], *sc(i), *sc(f), s.tr > 0, 0.0, jnp.minimum(s.turn, 100) / 50, (s.t_hp[i] > 0).sum() / 6, 1 - ((s.t_hp[f] == 0) & (s.ksn[f] > 0)).sum() / 6, force, ~force & (lk | (trap & E.bench(s, i))), speed(me) > speed(op)]])
    L = E.legal(s)[i]; us = E.usable(s)[i]; stg = ~us.any() & ~lk; one = (stg | (s.rech[i] > 0)) & (s.phase == 0); mv = W(one & (jnp.arange(4) == 0), W(s.rech[i] > 0, O["recharge"], M_["struggle"]), me["mv"]); am = jax.vmap(lambda m: move(m, me, op, True))(mv)
    lm = W(s.lkd[i] > 0, s.lkm[i], W(s.chg[i] > 0, M_["solarbeam"], -1)); ml = W(lm > 0, s.mv[i] == lm, L[:4]) & L[:4].any()
    return jnp.concatenate([jnp.concatenate(rows).reshape(-1), fld, am.reshape(-1)]), jnp.concatenate([ml, L[4 + bench]]), jnp.concatenate([jnp.arange(4), 4 + bench])