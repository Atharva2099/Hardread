"""Gen 4 random-battle simulator in JAX (singles). Written from Pokemon Showdown's MIT-licensed Gen 4 rules.
step(state, actions[2], R) is pure: R holds every random number (uint32 [3 phases, labels, K]), so Showdown's own dice can be replayed.
Actions: 0-3 = move slot, 4-9 = switch to that team member. Known gaps: Color Change between hits of one Rock Blast; speed ties use one coin per turn."""
import json, os
import numpy as np, jax, jax.numpy as jnp
D = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "gen4.json")))
T = {n: i for i, n in enumerate(D["types"])}; M = {m["id"]: i for i, m in enumerate(D["moves"])}
A = {n: i for i, n in enumerate(D["abilities"])}; I = {n: i for i, n in enumerate(D["items"])}; SPX = {n: i for i, n in enumerate(D["species"])}
_c = lambda x: jnp.asarray(np.array(x, np.int32))
MV = {k: _c([m[k] for m in D["moves"]]) for k in D["moves"][0] if k != "id"}
_pad = lambda x, v=0: _c([r + [v] for r in x])            # last column = "no second type"
EFF, IMM, STI, WIM = _pad(D["eff"]), _pad(D["imm"]), _pad(D["stimm"]), _pad(D["wimm"])
SPT, SPW = _c([s["t"] for s in D["sp"]]), _c([s["w"] for s in D["sp"]])
SPONE = _c(json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "obs_tables.json")))["sp_single"])   # ability known from the species alone
ARC = _c([SPX.get("arceus" + t.lower(), SPX.get("arceus", 0)) for t in D["types"]])
BRK, NOTR, BERRY, NOTAKE, BTYPE, PLATE = (_c(D[k]) for k in ("abil_break", "abil_notrace", "berry", "notake", "boosttype", "plate"))
def _acc():
    t = [1, 4 / 3, 5 / 3, 2, 7 / 3, 8 / 3, 3]; o = np.zeros((101, 13, 13, 2), np.int32)
    for a in range(101):
        for x in range(-6, 7):
            for y in range(-6, 7):
                v = a * t[x] if x > 0 else a / t[-x]
                if y > 0: v /= t[y]
                elif y < 0: v *= t[-y]
                o[a, x + 6, y + 6] = (int(np.ceil(v)), v == np.floor(v))
    return jnp.asarray(o)
ACC = _acc()
LAB = {n: i for i, n in enumerate("FRZ CONF CROLL ATTR PAR STALL TALK ACC HITS CRIT ROLL SEC TRI CONFD SLPD ENCD TAUD LOCK CONT SHED DRAG CCRIT CROLL2".split())}; NL, K = len(LAB), 6
BRN, PAR, SLP, FRZ, PSN, TOX = range(1, 7); RAIN, SUN, SAND, HAIL = range(1, 5)
TEAM = dict(sp=0, lvl=0, gen=0, mhp=0, st=5, mv=4, hpt=0, hpp=0, ab=0)                # fixed per Pokemon
PERS = dict(it=0, hp=0, stat=0, stt=0, slpf=0, pp=4, ko=0)                            # changes, survives switching
VOL = "tf conf sub seed taunt enc encm yawn curse dbond attr lkd lkt lkm rech chg stallc stalld ffire unb truant roost prot flin fpun fpl ctr ctrd mir mird chl lastm slowc acts mact sash lorb purs subbrk cc".split()
SIDE = "mbd spk tspk wish hw ak am at apr cu reqs runs sf drag spd".split()
KN = dict(ksn=0, kit=0, kab=0, kfm=0, ksc=0, kst=0, kcf=0, kmv=4)                          # what the other player has seen of each Pokemon
FIELD = "w wt tr turn phase ended resid first pint mb".split()
class S(dict):
    __getattr__ = dict.__getitem__; __setattr__ = dict.__setitem__
W = jnp.where
def u(s, k, i, v, c): x = s[k]; s[k] = x.at[i].set(W(c, v, x[i]).astype(x.dtype))
def add(s, k, i, v, c=True): u(s, k, i, s[k][i] + v, c)
def rnd(r, n): r = r.astype(jnp.uint32); n = jnp.asarray(n).astype(jnp.uint32); return ((((r >> 16) * n) + (((r & 0xFFFF) * n) >> 16)) >> 16).astype(jnp.int32)
def flip(s, c): return S({k: (v if k in FIELD else W(c, v[::-1], v)) for k, v in s.items()}) | {"first": W(c, 1 - s["first"], s["first"])}
def fl(s, c): return S(flip(s, c))
def kn(s, k, i, v, c): x = s[k]; s[k] = x.at[i, s.ai[i]].set(W(c, v, x[i, s.ai[i]]).astype(x.dtype))
def kabil(s, i, c): kn(s, "kab", i, s.ab[i], c)
def kmove(s, i, m, c):
    """Reveal a used move the way poke-env stores it (a fifth move goes first and pushes out the last)."""
    q = s.kmv[i, s.ai[i]]; n = (q > 0).sum(); new = c & ~jnp.any(q == m) & (m != M["struggle"]) & (m > 0); kn(s, "kmv", i, W(n < 4, W(jnp.arange(4) == n, m, q), jnp.concatenate([m[None], q[:3]])), new)
def kseen(s, i, c):
    n = c & (s.ksn[i, s.ai[i]] == 0); kn(s, "kfm", i, s.sp[i], n); kn(s, "kab", i, SPONE[s.sp[i]], n); kn(s, "ksn", i, s.ksn[i].max() + 1, n)
def isin(x, *n): r = x == n[0]; return r if len(n) == 1 else r | isin(x, *n[1:])
def mod(v, m): return (v * m + 2047) >> 12
def ch(p, c, m): return W(c, (p * m + 2048) >> 12, p)
def ab(s, i): return W(s.mb & (BRK[s.ab[i]] > 0), 0, s.ab[i])                        # ability, unless Mold Breaker ignores it
def isab(s, i, *n): return isin(s.ab[i], *[A[x] for x in n])
def isabm(s, i, *n): return isin(ab(s, i), *[A[x] for x in n])
def has_it(s, i, *n): return isin(s.it[i], *[I[x] for x in n])
def effw(s): return W(jnp.any(isin(s.ab, A["cloudnine"], A["airlock"]) & (s.hp > 0)), 0, s.w)
def types(s, i):
    a, b = s.ty[i, 0], s.ty[i, 1]; w = effw(s); fc = isab(s, i, "forecast") & (s.sp[i] == SPX["castform"]) & (s.tf[i] == 0)
    a = W(fc, jnp.array([T["Normal"], T["Water"], T["Fire"], T["Normal"], T["Ice"]])[w], a); r = s.roost[i] > 0; F = T["Flying"]
    a2, b2 = W(r & (a == F), -1, a), W(r & (b == F), -1, b); a3 = W(a2 < 0, W(b2 < 0, 17, b2), a2); return a3, W((a2 < 0) | (b2 < 0), 18, b2)
def has(s, i, t): a, b = types(s, i); return (a == T[t]) | (b == T[t])
def grounded(s, i): return ~has(s, i, "Flying") & ~isabm(s, i, "levitate")
def bench(s, i): return jnp.any((s.t_hp[i] > 0) & (jnp.arange(6) != s.ai[i]))
def over(s): return (s.ended > 0) | jnp.any((s.hp == 0) & ~jnp.stack([bench(s, 0), bench(s, 1)]))
def consume(s, i, c): u(s, "it", i, 0, c); kn(s, "kit", i, 0, c); u(s, "unb", i, 1, c & isab(s, i, "unburden"))
def hurt(s, i, d, c, direct=False):
    c = c & (s.hp[i] > 0)
    if not direct: c = c & ~isab(s, i, "magicguard")
    d = W(c, jnp.minimum(jnp.maximum(d, 1), s.hp[i]), 0); s.hp = s.hp.at[i].add(-d); return d
def heal(s, i, d, c): d = W(c & (s.hp[i] > 0), jnp.minimum(jnp.maximum(d, 1), s.mhp[i] - s.hp[i]), 0); s.hp = s.hp.at[i].add(d); return d
def cure(s, i, c): kn(s, "ksc", i, 0, c & (s.stat[i] > 0)); u(s, "stat", i, 0, c); u(s, "stt", i, 0, c)
def boost(s, i, v, c, foe):
    v = jnp.asarray(v)
    if foe:
        n = v < 0; cb = isabm(s, i, "clearbody", "whitesmoke"); ix = jnp.arange(7)
        v = W(n & (cb | ((ix == 0) & isabm(s, i, "hypercutter")) | ((ix == 5) & isabm(s, i, "keeneye"))), 0, v)
    u(s, "b", i, jnp.clip(s.b[i] + v, -6, 6), c & (s.hp[i] > 0))
def setst(s, i, st, c, foe, rs, tsp=False, sync=True):
    a, b = types(s, i); ok = c & (st > 0) & (s.hp[i] > 0) & (s.stat[i] == 0) & (STI[st - 1, a] + STI[st - 1, b] == 0) & ~((st == FRZ) & (effw(s) == SUN)); x = ab(s, i)
    ok &= ~(((x == A["immunity"]) & (st >= PSN)) | (isin(x, A["insomnia"], A["vitalspirit"]) & (st == SLP)) | ((x == A["limber"]) & (st == PAR)) | ((x == A["waterveil"]) & (st == BRN)) | ((x == A["leafguard"]) & (effw(s) == SUN)))
    if tsp: ok &= x != A["magicguard"]
    if foe: ok &= ~((st == SLP) & jnp.any((s.t_hp[i] > 0) & (s.t_stat[i] == SLP) & (s.t_slpf[i] > 0) & (jnp.arange(6) != s.ai[i])))
    u(s, "stat", i, st, ok); u(s, "stt", i, W(st == SLP, 2 + rnd(rs, 4), 0), ok); u(s, "slpf", i, int(foe), ok)
    if sync and foe and not tsp: setst(s, 1 - i, W(st == TOX, PSN, st), ok & (st != SLP) & (st != FRZ) & isab(s, i, "synchronize"), True, rs, sync=False)
    l = ok & has_it(s, i, "lumberry"); cure(s, i, l); u(s, "conf", i, 0, l); consume(s, i, l); return ok
def confuse(s, i, c, r): u(s, "conf", i, 2 + rnd(r, 4), c & (s.hp[i] > 0) & (s.conf[i] == 0) & ~isabm(s, i, "owntempo"))
def update(s):
    for i in (0, 1):
        l = s.hp[i] > 0; st = s.stat[i]; x = ab(s, i)
        cure(s, i, l & (((x == A["immunity"]) & (st >= PSN)) | (isin(x, A["insomnia"], A["vitalspirit"]) & (st == SLP)) | ((x == A["limber"]) & (st == PAR)) | ((x == A["waterveil"]) & (st == BRN))))
        u(s, "conf", i, 0, l & (x == A["owntempo"])); sitrus(s, i)
        e = l & ((has_it(s, i, "chestoberry") & (s.stat[i] == SLP)) | (has_it(s, i, "lumberry") & ((s.stat[i] > 0) | (s.conf[i] > 0)))); u(s, "conf", i, 0, e & has_it(s, i, "lumberry")); cure(s, i, e); consume(s, i, e)
def sitrus(s, i): e = has_it(s, i, "sitrusberry") & (s.hp[i] > 0) & (2 * s.hp[i] <= s.mhp[i]); heal(s, i, s.mhp[i] // 4, e); consume(s, i, e)
def bmul(st, b): return W(b >= 0, st * (2 + b) // 2, st * 2 // (2 - b))
def bst(s, i, j): b = s.b[i, j]; return jnp.clip(W(isabm(s, i, "simple"), 2 * b, b), -6, 6)
def speed(s, i):
    v = bmul(s.st[i, 4], bst(s, i, 4)); w = effw(s); m = 4096; q = isab(s, i, "quickfeet"); m = ch(m, q & (s.stat[i] > 0), 6144)
    m = ch(m, (isab(s, i, "chlorophyll") & (w == SUN)) | (isab(s, i, "swiftswim") & (w == RAIN)), 8192); m = ch(m, isab(s, i, "slowstart") & (s.slowc[i] > 0), 2048)
    m = ch(m, (s.unb[i] > 0) & (s.it[i] == 0) & isab(s, i, "unburden"), 8192); m = ch(m, has_it(s, i, "choicescarf"), 6144); m = ch(m, has_it(s, i, "quickpowder") & (s.sp[i] == SPX["ditto"]), 8192)
    m = ch(m, (s.stat[i] == PAR) & ~q, 1024); return jnp.minimum(mod(v, m), 10000)
def setspd(s, i, c): v = speed(s, i); u(s, "spd", i, W(s.tr > 0, -v, v), c)
def atkst(s, i, phys, crit, conf=False):
    b = W(phys, bst(s, i, 0), bst(s, i, 2)); b = W(crit & (b < 0), 0, b); v = bmul(W(phys, s.st[i, 0], s.st[i, 2]), b); m = 4096; sun = effw(s) == SUN
    pa = isabm(s, i, "hugepower", "purepower"); m = ch(m, phys & pa, 8192); m = ch(m, phys & isab(s, i, "guts") & (s.stat[i] > 0), 6144)
    if not conf: m = ch(m, phys & isab(s, i, "slowstart") & (s.slowc[i] > 0), 2048)
    m = ch(m, phys & isabm(s, i, "flowergift") & sun, 6144); m = ch(m, (phys & has_it(s, i, "choiceband")) | (~phys & has_it(s, i, "choicespecs")) | (~phys & has_it(s, i, "souldew") & isin(s.sp[i], SPX["latias"], SPX["latios"])), 6144)
    m = ch(m, phys & has_it(s, i, "thickclub") & (s.sp[i] == SPX["marowak"]), 8192); return mod(v, m)
def defst(s, i, phys, crit):
    b = W(phys, bst(s, i, 1), bst(s, i, 3)); b = W(crit & (b > 0), 0, b); v = bmul(W(phys, s.st[i, 1], s.st[i, 3]), b); w = effw(s)
    v = W(~phys & (w == SAND) & has(s, i, "Rock"), mod(v, 6144), v); m = ch(4096, phys & isabm(s, i, "marvelscale") & (s.stat[i] > 0), 6144)
    m = ch(m, ~phys & isabm(s, i, "flowergift") & (w == SUN), 6144); m = ch(m, ~phys & has_it(s, i, "souldew") & isin(s.sp[i], SPX["latias"], SPX["latios"]), 6144); return mod(v, m)
def bdmg(l, bp, a, d): return ((2 * l // 5 + 2) * bp * a // jnp.maximum(d, 1)) // 50
def swap_in(s, i, j, c, carry):
    """Active i leaves (saved, volatiles cleared), team member j enters and takes entry hazards."""
    rows = jnp.arange(6) == s.ai[i]; save_team(s, i, c, isab(s, i, "naturalcure") & (s.hp[i] > 0)); lm = W(carry, s.lastm[i], 0); j = jnp.clip(j, 0, 5)
    kn(s, "ksc", i, 0, c & ((s.stat[i] == TOX) | ((s.stat[i] > 0) & isab(s, i, "naturalcure"))) & (s.hp[i] > 0)); o = s.order[i]; pos = jnp.argmax(o == j); o2 = o.at[pos].set(o[0]).at[0].set(j); u(s, "order", i, o2, c); u(s, "ai", i, j, c)
    for k in (*TEAM, *PERS): u(s, k, i, s["t_" + k][i, j], c)
    for k in VOL: u(s, k, i, 0, c)
    kseen(s, i, c); u(s, "b", i, 0, c); u(s, "mbd", i, -1, c); u(s, "ty", i, SPT[s.sp[i]], c); u(s, "lastm", i, lm, c); u(s, "it", i, 0, c & (s.ko[i] > 0)); u(s, "stt", i, 0, c & (s.stat[i] == TOX)); u(s, "ak", i, 0, c); u(s, "sf", i, 0, c); u(s, "attr", 1 - i, 0, c)
    g = c & grounded(s, i); po = has(s, i, "Poison"); t = s.tspk[i]; u(s, "tspk", i, 0, g & po); setst(s, i, W(t >= 2, TOX, PSN), g & ~po & (t > 0), True, jnp.uint32(0), tsp=True)
    hurt(s, i, jnp.array([0, 3, 4, 6])[s.spk[i]] * s.mhp[i] // 24, g & (s.spk[i] > 0)); h = c & (s.hw[i] > 0); a = s.hp[i] > 0
    u(s, "hp", i, s.mhp[i], h & a); cure(s, i, h & a); u(s, "hw", i, 0, h & a); u(s, "sf", i, 1, h & ~a); u(s, "runs", i, 1, c & a); setspd(s, i, c)
def save_team(s, i, c, nc=False):
    r = (jnp.arange(6) == s.ai[i]) & c
    for k in PERS:
        v = s[k][i]
        if k in ("stat", "stt"): v = W(nc, 0, v)
        if k == "pp": s.t_pp = s.t_pp.at[i].set(W((r & (s.tf[i] == 0))[:, None], v, s.t_pp[i]))
        else: s["t_" + k] = s["t_" + k].at[i].set(W(r, v, s["t_" + k][i]))
def runsw(s, c):
    """Switch-in abilities for everyone waiting; faster first, so the slower weather setter wins."""
    p = [c & (s.runs[i] > 0) & (s.hp[i] > 0) for i in (0, 1)]; any_ = p[0] | p[1]; tr = []
    for i in (0, 1):
        t = any_ & isab(s, i, "trace") & (s.hp[i] > 0) & (s.hp[1 - i] > 0) & (NOTR[s.ab[1 - i]] == 0); tr.append(t)
    ab0 = s.ab
    for i in (0, 1): u(s, "ab", i, ab0[1 - i], tr[i])
    st = [p[i] | tr[i] for i in (0, 1)]; WS = jnp.zeros(len(D["abilities"]), jnp.int32).at[jnp.array([A["drizzle"], A["drought"], A["sandstream"], A["snowwarning"]])].set(jnp.arange(1, 5))
    w = [W(st[i], WS[s.ab[i]], 0) for i in (0, 1)]; fast0 = s.spd[0] >= s.spd[1]; a, b = W(fast0, w[0], w[1]), W(fast0, w[1], w[0]); n = W(b > 0, b, a); s.wt = W(n > 0, 0, s.wt); s.w = W(n > 0, n, s.w)
    for i in (0, 1): boost(s, 1 - i, [-1, 0, 0, 0, 0, 0, 0], st[i] & isab(s, i, "intimidate") & (s.sub[1 - i] == 0) & (s.subbrk[1 - i] == 0), True)
    for i in (0, 1):
        d = st[i] & isab(s, i, "download") & (s.sub[1 - i] == 0) & (s.hp[1 - i] > 0); f = 1 - i; sp = bmul(s.st[f, 1], s.b[f, 1]) >= bmul(s.st[f, 3], s.b[f, 3])
        kabil(s, i, d); boost(s, i, [0, 0, 1, 0, 0, 0, 0], d & sp, False); boost(s, i, [1, 0, 0, 0, 0, 0, 0], d & ~sp, False); u(s, "slowc", i, 5, st[i] & isab(s, i, "slowstart"))
    for i in (0, 1):
        kabil(s, i, st[i] & (isab(s, i, "pressure", "moldbreaker") | (isab(s, i, "intimidate") & (s.sub[1 - i] == 0) & (s.subbrk[1 - i] == 0) & (s.hp[1 - i] > 0)))); kabil(s, i, tr[i]); q = s.mv[1 - i]; t = W(q == M["hiddenpower"], s.hpt[1 - i], MV["type"][q]); a, b = types(s, i)
        kabil(s, i, st[i] & isab(s, i, "anticipation") & (s.hp[1 - i] > 0) & jnp.any((q > 0) & (MV["cat"][q] < 2) & (EFF[t, a] + EFF[t, b] > 0) & (IMM[t, a] + IMM[t, b] == 0)))
    s.subbrk = W(any_, 0, s.subbrk); s.runs = W(c, 0, s.runs); return any_
def dmg_fns(s, m, md, mt, bp):
    """Damage from side 0 to side 1: pre(crit) up to the roll, fin(pre, roll, crit) after it."""
    phys = md["cat"] == 0; w = effw(s); a, b = types(s, 1); tm = EFF[mt, a] + EFF[mt, b]; x = 4096; it = s.it[0]; sp = s.sp[0]; own = ab(s, 0); D2 = (mt == T["Dragon"])
    x = ch(x, isab(s, 0, "ironfist") & (md["f_punch"] > 0), 4915); x = ch(x, isab(s, 0, "technician") & (mod(bp, x) <= 60), 6144); x = ch(x, isabm(s, 1, "dryskin") & (mt == T["Fire"]), 5120)
    x = ch(x, (BTYPE[it] == mt) | ((it == I["griseousorb"]) & isin(sp, SPX["giratina"], SPX["giratinaorigin"]) & (D2 | (mt == T["Ghost"]))) | ((it == I["lustrousorb"]) & (sp == SPX["palkia"]) & (D2 | (mt == T["Water"]))), 4915)
    low = ((own == A["blaze"]) & (mt == T["Fire"])) | ((own == A["torrent"]) & (mt == T["Water"])) | ((own == A["overgrow"]) & (mt == T["Grass"])) | ((own == A["swarm"]) & (mt == T["Bug"])); x = ch(x, low & (3 * s.hp[0] <= s.mhp[0]), 6144)
    x = ch(x, isabm(s, 1, "thickfat") & isin(mt, T["Fire"], T["Ice"]), 2048); x = ch(x, (m == M["facade"]) & (s.stat[0] > 0) & (s.stat[0] != SLP), 8192); x = ch(x, (m == M["solarbeam"]) & isin(w, RAIN, SAND, HAIL), 2048)
    x = ch(x, has_it(s, 0, "lightball") & (sp == SPX["pikachu"]), 8192); bp = jnp.maximum(mod(bp, x), 1); stab = (types(s, 0)[0] == mt) | (types(s, 0)[1] == mt)
    def pre(crit):
        d = defst(s, 1, phys, crit); d = W(md["boom"] > 0, jnp.maximum(d // 2, 1), d); v = bdmg(s.lvl[0], bp, atkst(s, 0, phys, crit), d)
        v = W((s.stat[0] == BRN) & phys & ~isab(s, 0, "guts"), mod(v, 2048), v); v = W((s.ffire[0] > 0) & (mt == T["Fire"]), mod(v, 6144), v)
        up = ((w == RAIN) & (mt == T["Water"])) | ((w == SUN) & (mt == T["Fire"])); dn = ((w == RAIN) & (mt == T["Fire"])) | ((w == SUN) & (mt == T["Water"])); v = W(up, mod(v, 6144), W(dn, mod(v, 2048), v)) + 2
        v = W(crit, v * 2, v); return W(it == I["lifeorb"], v * 13 // 10, v)
    def fin(v, roll, crit):
        v = v * (100 - roll) // 100; v = W(stab & (mt != 17), mod(v, W(isab(s, 0, "adaptability"), 8192, 6144)), v)
        v = W(tm > 0, v << jnp.maximum(tm, 0), v >> jnp.maximum(-tm, 0)); y = ch(4096, isabm(s, 1, "filter", "solidrock") & (tm > 0), 3072); y = ch(y, (it == I["expertbelt"]) & (tm > 0), 4915)
        y = ch(y, isab(s, 0, "tintedlens") & (tm < 0), 8192); y = ch(y, isab(s, 0, "sniper") & crit, 6144); return jnp.maximum(mod(v, y), 1)
    return pre, fin, tm
def domove(s, R, c, ic):
    """Side 0 uses its move on side 1. ic = Pursuit catching a switching target (skips the can-it-move checks)."""
    r = lambda l, n, k=0: rnd(R[LAB[l], k], n)
    s.mact = s.mact.at[0].add((c & ~ic).astype(jnp.int32)); cu = c & (s.cu[0] > 0) & ~ic; consume(s, 0, cu); m0 = s.am[0]; m0 = W((s.enc[0] > 0) & (m0 != M["struggle"]), s.encm[0], m0); m0 = W(ic, M["pursuit"], m0)
    b = c & ~ic; u(s, "dbond", 0, 0, b); go = b
    x = go & (s.rech[0] > 0); u(s, "rech", 0, 0, x); go &= ~x
    z = go & (s.stat[0] == SLP); add(s, "stt", 0, W(isab(s, 0, "earlybird"), -2, -1), z); wk = z & (s.stt[0] <= 0); cure(s, 0, wk); kn(s, "ksc", 0, s.ksc[0, s.ai[0]] + 1, z & ~wk); go &= ~(z & ~wk & (m0 != M["sleeptalk"]))
    z = go & (s.stat[0] == FRZ); th = z & (r("FRZ", 5) < 1); cure(s, 0, th); go &= ~(z & ~th & (MV["f_defrost"][m0] == 0))
    go &= ~(isab(s, 0, "truant") & (s.truant[0] > 0)); x = go & (s.flin[0] > 0); kn(s, "ksc", 0, s.ksc[0, s.ai[0]] + 1, x & (s.stat[0] == SLP)); boost(s, 0, [0, 0, 0, 0, 1, 0, 0], x & isab(s, 0, "steadfast"), False); go &= ~x; go &= ~((s.taunt[0] > 0) & (MV["cat"][m0] == 2))
    z = go & (s.conf[0] > 0); add(s, "conf", 0, -1, z); z &= (s.conf[0] > 0) & (r("CONF", 2) >= 1)
    tb = W(isab(s, 0, "technician"), 60, 40); cd = bdmg(s.lvl[0], tb, atkst(s, 0, jnp.bool_(True), jnp.bool_(False), True), defst(s, 0, jnp.bool_(True), jnp.bool_(False))); cd = W((s.stat[0] == BRN) & ~isab(s, 0, "guts"), mod(cd, 2048), cd) + 2
    cd = W(has_it(s, 0, "lifeorb"), cd * 13 // 10, cd) * (100 - r("CROLL", 16)) // 100; hurt(s, 0, cd, z, True); go &= ~z
    go &= ~((s.attr[0] > 0) & (r("ATTR", 2) < 1)); go &= ~((s.stat[0] == PAR) & ~isab(s, 0, "magicguard") & (r("PAR", 4) < 1)); u(s, "chg", 0, 0, b & ~go); go = go | (c & ic)
    lock = ~ic & ((s.lkd[0] > 0) | (s.chg[0] > 0)); eq = s.mv[0] == m0; stg = m0 == M["struggle"]; go &= lock | stg | jnp.any(eq & (s.pp[0] > 0)); u(s, "pp", 0, jnp.maximum(s.pp[0] - (eq & ~lock), 0), go); u(s, "lastm", 0, m0, go); ran = go; kmove(s, 0, m0, go); kn(s, "ksc", 0, s.ksc[0, s.ai[0]] + 1, go & (s.stat[0] == SLP))
    talk = m0 == M["sleeptalk"]; us = (s.mv[0] > 0) & (MV["f_nosleeptalk"][s.mv[0]] == 0) & (MV["f_charge"][s.mv[0]] == 0); n = us.sum(); pick = jnp.argmax(us & (jnp.cumsum(us) - 1 == r("TALK", n)))
    m = W(talk, s.mv[0][pick], m0); go &= ~talk | ((s.stat[0] == SLP) & (s.chl[0] == 0) & (s.enc[0] == 0) & (n > 0)); kmove(s, 0, m, go & talk); kn(s, "ksc", 0, s.ksc[0, s.ai[0]] + 2, go & talk); md = {k: v[m] for k, v in MV.items()}; is_ = lambda *q: isin(m, *[M[x] for x in q])
    w = effw(s); mt = md["type"]; mt = W(is_("hiddenpower"), s.hpt[0], mt); mt = W(is_("judgment") & (PLATE[s.it[0]] >= 0), PLATE[s.it[0]], mt); wb = is_("weatherball") & (w > 0); mt = W(wb, jnp.array([0, T["Water"], T["Fire"], T["Rock"], T["Ice"]])[w], mt)
    gh = is_("curse") & has(s, 0, "Ghost"); tc = W(is_("curse") & ~gh, 1, md["tgt"]); acc = md["acc"]; acc = W(is_("thunder"), W(w == RAIN, 0, W(w == SUN, 50, acc)), acc); acc = W((is_("blizzard") & (w == HAIL)) | ic, 0, acc)
    cure(s, 0, go & (md["f_defrost"] > 0) & (s.stat[0] == FRZ)); s.mb = go & isab(s, 0, "moldbreaker")
    pr = go & ~lock & isab(s, 1, "pressure") & (((tc == 0) & (s.hp[1] > 0)) | (tc == 3) | ((md["f_mustpressure"] > 0) & (s.hp[1] > 0))); u(s, "pp", 0, jnp.maximum(s.pp[0] - eq, 0), pr)
    sb = go & is_("solarbeam"); two = sb & (s.chg[0] == 0) & (w != SUN); u(s, "chg", 0, W(two, 2, 0), sb); go &= ~two; go &= ~((tc == 0) & (s.hp[1] == 0)); alive1 = s.hp[1] > 0
    boom = go & (md["boom"] > 0); hp0 = s.hp[0]; dm = md["cat"] < 2
    # move-specific "try" conditions
    bad = (is_("counter") & (s.ctrd[0] == 0)) | (is_("mirrorcoat") & (s.mird[0] == 0)) | (is_("fakeout") & (s.mact[0] > 1)) | (is_("focuspunch") & (s.fpl[0] > 0)) | (is_("metalburst") & (s.mbd[0] < 0))
    bad |= is_("suckerpunch") & ~((s.ak[1] == 1) & (MV["cat"][s.am[1]] != 2) & (s.rech[1] == 0)); bad |= is_("rest") & ((s.stat[0] == SLP) | (s.hp[0] == s.mhp[0]) | isab(s, 0, "insomnia", "vitalspirit"))
    bad |= is_("protect") & ((s.ak[1] == 0) | ((s.stallc[0] > 0) & (r("STALL", jnp.maximum(s.stallc[0], 1)) >= 1))); go &= ~bad; fm = go & (tc >= 2)
    h = go & (tc <= 1); foe = tc == 0; a1, b1 = types(s, 1); im = IMM[mt, a1] + IMM[mt, b1] > 0; im &= ~(isab(s, 0, "scrappy") & isin(mt, T["Normal"], T["Fighting"])); im = W(mt == T["Ground"], ~grounded(s, 1), im) & (mt != 17); h &= ~(foe & (md["ign"] == 0) & im); kabil(s, 1, go & foe & (md["ign"] == 0) & im & (mt == T["Ground"]) & isabm(s, 1, "levitate") & ~has(s, 1, "Flying"))
    ev = ACC[acc, bst(s, 0, 5) + 6, bst(s, 1, 6) + 6]; am = ch(4096, isab(s, 0, "compoundeyes"), 5324); am = ch(am, (isabm(s, 1, "sandveil") & (w == SAND)) | (isabm(s, 1, "snowcloak") & (w == HAIL)), 3277 - 1); am = ch(am, isabm(s, 1, "tangledfeet") & (s.conf[1] > 0), 2048)
    av = W(ev[1] > 0, mod(ev[0], am), ev[0]); h &= ~foe | (acc == 0) | isab(s, 0, "noguard") | isab(s, 1, "noguard") | (r("ACC", 100) < av)
    h &= ~(is_("leechseed") & has(s, 1, "Grass")) & ~(is_("trick", "switcheroo") & isabm(s, 1, "stickyhold"))
    pt = h & foe & (s.prot[1] > 0) & (md["f_protect"] > 0); u(s, "lkd", 0, 2, pt & (s.lkd[0] > 0) & (s.lkt[0] >= 2)); h &= ~pt; hf = h & foe; q = mt == T["Water"]; e = mt == T["Electric"]
    x = hf & ((q & isabm(s, 1, "waterabsorb", "dryskin")) | (e & isabm(s, 1, "voltabsorb"))); heal(s, 1, s.mhp[1] // 4, x); kabil(s, 1, x); y = hf & (mt == T["Fire"]) & isabm(s, 1, "flashfire") & (s.stat[1] != FRZ); kabil(s, 1, y & (s.ffire[1] > 0)); u(s, "ffire", 1, 1, y); z = hf & e & isabm(s, 1, "motordrive"); kabil(s, 1, z & (s.b[1, 4] >= 6)); boost(s, 1, [0, 0, 0, 0, 1, 0, 0], z, False)
    x |= y | z | (hf & (md["f_sound"] > 0) & isabm(s, 1, "soundproof")); tm1 = EFF[mt, a1] + EFF[mt, b1]; x |= hf & dm & isabm(s, 1, "wonderguard") & (mt != 17) & ~is_("firefang") & ((tm1 <= 0) | im); kabil(s, 1, x & isabm(s, 1, "soundproof", "wonderguard")); h &= ~x; hf = h & foe
    u(s, "sash", 1, 1, hf & has_it(s, 1, "focussash") & (s.hp[1] == s.mhp[1])); osub = hf & (s.sub[1] > 0) & (md["f_bypasssub"] == 0); e = h & ~dm & ~osub
    # ---- damage ----
    wt = SPW[s.sp[1]]; bp = md["bp"]; gk = W(wt >= 2000, 120, W(wt >= 1000, 100, W(wt >= 500, 80, W(wt >= 250, 60, W(wt >= 100, 40, 20))))); bp = W(is_("grassknot", "lowkick"), gk, bp); bp = W(is_("eruption", "waterspout"), jnp.maximum(150 * hp0 // jnp.maximum(s.mhp[0], 1), 1), bp)
    bp = W(is_("hiddenpower"), s.hpp[0], bp); bp = W(is_("return"), 102, bp); bp = W(is_("payback") & (s.ak[1] != 1), 100, bp); bp = W(wb | ic, bp * 2, bp); u(s, "hp", 0, 0, boom)
    pre, fin, tm = dmg_fns(s, m, md, mt, bp); fx = is_("counter", "mirrorcoat", "metalburst", "superfang") | (md["lvl"] > 0); cr = jnp.minimum(md["crit"] + isab(s, 0, "superluck") + 2 * (has_it(s, 0, "stick") & (s.sp[0] == SPX["farfetchd"])), 5); cden = jnp.array([1, 16, 8, 4, 3, 2])[cr]; noc = isabm(s, 1, "battlearmor", "shellarmor")
    p0, p1 = pre(jnp.bool_(False)), pre(jnp.bool_(True)); nh = W(is_("rockblast"), W(isab(s, 0, "skilllink"), 5, jnp.array([2, 2, 2, 3, 3, 3, 4, 5])[r("HITS", 8)]), 1); fd = lambda: W(md["lvl"] > 0, s.lvl[0], W(is_("superfang"), jnp.maximum(s.hp[1] // 2, 1), W(is_("counter"), s.ctrd[0], W(is_("mirrorcoat"), s.mird[0], jnp.maximum(s.mbd[0] * 3 // 2, 1)))))
    H = h & dm; tot = jnp.int32(0); last = jnp.int32(0); real = jnp.bool_(False); act = jnp.bool_(False); sdmg = jnp.int32(0)
    for k in range(5):
        l = H & (k < nh) & (s.hp[1] > 0); l = l & (s.hp[0] > 0) if k else l; cx = (r("CRIT", cden, k) < 1) & ~noc; d = W(fx, fd(), fin(W(cx, p1, p0), r("ROLL", 16, k), cx)); sb = l & (s.sub[1] > 0); u(s, "lorb", 0, 1, l & ~sb & ~fx & has_it(s, 0, "lifeorb"))
        ds = W(sb, jnp.minimum(d, s.sub[1]), 0); add(s, "sub", 1, -ds); sdmg += ds; u(s, "subbrk", 1, 1, sb & (s.sub[1] == 0) & is_("uturn")); l2 = l & ~sb; sv = l2 & (s.sash[1] > 0) & (d >= s.hp[1]); act |= sv; d = W(l2, W(sv, s.hp[1] - 1, jnp.minimum(d, s.hp[1])), 0)
        s.hp = s.hp.at[1].add(-d); tot += d; last = W(l2, d, last); real = W(l, l2, real)
        if k < 4: x = nh > 1; e2 = x & has_it(s, 1, "sitrusberry") & (s.hp[1] > 0) & (2 * s.hp[1] <= s.mhp[1]); heal(s, 1, s.mhp[1] // 4, e2); consume(s, 1, e2)
    ko = alive1 & (s.hp[1] == 0) & real; rl = H & real
    # ---- status-move effects ----
    boost(s, 0, md["boosts"], e & (tc == 1) & ~is_("curse"), False); boost(s, 0, [1, 1, 0, 0, -1, 0, 0], e & is_("curse") & ~gh, False); q = md["status"]; kabil(s, 1, e & foe & (s.stat[1] == 0) & ((isabm(s, 1, "insomnia", "vitalspirit") & (q == SLP)) | (isabm(s, 1, "limber") & (q == PAR)) | (isabm(s, 1, "immunity") & (q >= PSN)) | (isabm(s, 1, "waterveil") & (q == BRN)))); setst(s, 1, q, e & foe & (q > 0), True, R[LAB["SLPD"], 0])
    x = e & (md["heal"] > 0) & (s.hp[0] < s.mhp[0]); heal(s, 0, s.mhp[0] // 2, x); u(s, "roost", 0, 1, x & is_("roost")); mh = s.mhp[0]; x = e & is_("moonlight", "morningsun", "synthesis"); heal(s, 0, W(w == SUN, mh * 2 // 3, W(w > 0, mh // 4, mh // 2)), x)
    x = e & is_("rest"); u(s, "stat", 0, SLP, x); u(s, "stt", 0, 3, x); u(s, "slpf", 0, 0, x); u(s, "hp", 0, mh, x); l = x & has_it(s, 0, "lumberry"); cure(s, 0, l); consume(s, 0, l)
    x = e & is_("bellydrum") & (2 * s.hp[0] > mh) & (s.b[0, 0] < 6) & (mh > 1); hurt(s, 0, mh // 2, x, True); boost(s, 0, [12, 0, 0, 0, 0, 0, 0], x, False)
    x = e & is_("substitute") & (s.sub[0] == 0) & (4 * s.hp[0] > mh) & (mh > 1); hurt(s, 0, mh // 4, x, True); u(s, "sub", 0, mh // 4, x); cure(s, 0, e & is_("refresh") & ~isin(s.stat[0], 0, SLP, FRZ))
    x = e & is_("protect"); u(s, "prot", 0, 1, x); u(s, "stallc", 0, W(s.stallc[0] == 0, 2, jnp.minimum(s.stallc[0] * 2, 8)), x); u(s, "stalld", 0, 2, x); u(s, "dbond", 0, 1, e & is_("destinybond")); u(s, "wish", 0, 2, e & is_("wish") & (s.wish[0] == 0))
    x = e & is_("healingwish") & bench(s, 0); u(s, "hw", 0, 1, x); u(s, "hp", 0, 0, x); hwf = ran & is_("healingwish")
    u(s, "yawn", 1, 2, e & is_("yawn") & (s.stat[1] == 0) & (s.yawn[1] == 0) & ~isabm(s, 1, "insomnia", "vitalspirit") & ~(isabm(s, 1, "leafguard") & (w == SUN))); u(s, "seed", 1, 1, e & is_("leechseed")); u(s, "taunt", 1, 3 + rnd(R[LAB["TAUD"], 0], 3), e & is_("taunt") & (s.taunt[1] == 0))
    lm = s.lastm[1]; x = e & is_("encore") & (lm > 0) & (MV["f_failencore"][lm] == 0) & jnp.any((s.mv[1] == lm) & (s.pp[1] > 0)) & (s.enc[1] == 0); u(s, "enc", 1, 4 + rnd(R[LAB["ENCD"], 0], 5), x); u(s, "encm", 1, lm, x); u(s, "purs", 1, 1, x & (lm == M["pursuit"]))
    x = e & gh & (s.curse[1] == 0); u(s, "curse", 1, 1, x); hurt(s, 0, mh // 2, x, True); x = e & is_("painsplit"); av = jnp.maximum((s.hp[0] + s.hp[1]) // 2, 1); u(s, "hp", 1, jnp.minimum(av, s.mhp[1]), x); u(s, "hp", 0, jnp.minimum(av, mh), x)
    tk = lambda i: (NOTAKE[s.it[i]] == 0) & ~((s.it[i] > 0) & isab(s, i, "multitype")); i0, i1 = s.it[0], s.it[1]; k0, k1 = s.ko[0] > 0, s.ko[1] > 0; x = e & (i0 + i1 > 0) & tk(0) & tk(1) & ((is_("trick") & ~k0 & ~k1) | (is_("switcheroo") & ~((i1 > 0) & (k0 | k1)) & ~((i0 > 0) & k0)))
    for i, n in ((0, i0), (1, i1)): u(s, "unb", i, 1, x & (n > 0) & isab(s, i, "unburden"))
    u(s, "it", 0, i1, x); u(s, "it", 1, i0, x); kn(s, "kit", 0, i1, x); kn(s, "kit", 1, i0, x); x = e & is_("transform") & (s.tf[1] == 0) & (s.hp[1] > 0)
    s.t_pp = s.t_pp.at[0].set(W(((jnp.arange(6) == s.ai[0]) & x & (s.tf[0] == 0))[:, None], s.pp[0], s.t_pp[0]))  # Ditto keeps its own PP
    fs = s.t_sp[1, s.ai[1]]; kn(s, "kfm", 0, fs, x); kn(s, "kab", 0, SPONE[fs], x & (SPONE[fs] > 0)); u(s, "cc", 0, 0, x)
    for k in ("sp", "st", "mv", "hpt", "hpp", "ab", "b"): u(s, k, 0, s[k][1], x)
    tt = types(S({**s, "roost": s.roost * 0}), 1); u(s, "ty", 0, jnp.stack([tt[0], W(tt[1] == 18, -1, tt[1])]), x); u(s, "pp", 0, W(s.mv[1] > 0, jnp.minimum(5, MV["bpp"][s.mv[1]]), 0), x); u(s, "tf", 0, 1, x); u(s, "runs", 0, 1, x); u(s, "truant", 0, 1, x & isab(s, 0, "truant") & (s.acts[0] > 0))
    pl = W(PLATE[s.it[0]] >= 0, PLATE[s.it[0]], 0); own = s.t_st[0, s.ai[0]] - 96; y = x & isab(s, 0, "multitype") & (pl != s.ty[0, 0]); u(s, "st", 0, own + 240, y); u(s, "ty", 0, jnp.stack([pl, -jnp.ones_like(pl)]), y); kn(s, "kfm", 0, ARC[pl], y)  # Ditto as Arceus/Giratina takes the form its own item gives (stats exact at L100)
    y = x & (s.sp[0] == SPX["giratinaorigin"]) & ~has_it(s, 0, "griseousorb"); u(s, "st", 0, own + 2 * jnp.array([100, 120, 100, 120, 90]), y); u(s, "sp", 0, SPX["giratina"], y); kn(s, "kfm", 0, SPX["giratina"], y); dr = e & (md["force"] > 0) & bench(s, 1) & ~isabm(s, 1, "suctioncups") & (s.hp[0] > 0); u(s, "drag", 1, 1, dr)
    # ---- field, side and team moves ----
    nw = W(is_("raindance"), RAIN, W(is_("sunnyday"), SUN, 0)); x = fm & (nw > 0) & (s.w != nw); s.w = W(x, nw, s.w); s.wt = W(x, W((nw == RAIN) & has_it(s, 0, "damprock"), 8, 5), s.wt); x = fm & is_("trickroom"); s.tr = W(x, W(s.tr > 0, 0, 5), s.tr); s.b = W(fm & is_("haze"), 0, s.b)
    u(s, "spk", 1, jnp.minimum(s.spk[1] + 1, 3), fm & is_("spikes")); u(s, "tspk", 1, jnp.minimum(s.tspk[1] + 1, 2), fm & is_("toxicspikes")); x = fm & is_("healbell", "aromatherapy"); sp_ = is_("healbell"); k0_ = s.ksc; cure(s, 0, x & ~(sp_ & isab(s, 0, "soundproof"))); s.ksc = W(x & ~sp_, k0_, s.ksc); u(s, "ksc", 0, W((s.t_stat[0] > 0) & (s.t_hp[0] > 0) & (s.t_ab[0] != A["soundproof"]) & (jnp.arange(6) != s.ai[0]), 0, s.ksc[0]), x & sp_); kp = sp_ & (s.t_ab[0] == A["soundproof"]); u(s, "t_stat", 0, W(kp, s.t_stat[0], 0), x)
    # ---- after a damaging hit ----
    u(s, "fpl", 1, 1, rl & (s.fpun[1] > 0)); x = rl & is_("bugbite") & (BERRY[s.it[1]] > 0) & (s.hp[0] > 0) & (s.ko[0] == 0) & (s.ko[1] == 0) & ~isabm(s, 1, "stickyhold"); bi = s.it[1]; consume(s, 1, x); heal(s, 0, mh // 4, x & (bi == I["sitrusberry"])); y = x & (bi == I["lumberry"]); u(s, "conf", 0, 0, y); cure(s, 0, y | (x & (bi == I["chestoberry"]) & (s.stat[0] == SLP)))
    boost(s, 0, md["self"], H, False); x = H & is_("outrage") & (s.hp[0] > 0); nl = s.lkd[0] == 0; u(s, "lkd", 0, 2, x & (nl | (s.lkt[0] >= 2))); u(s, "lkt", 0, 2 + rnd(R[LAB["LOCK"], 0], 2), x & nl); u(s, "lkm", 0, m, x & nl); u(s, "rech", 0, 2, H & is_("gigaimpact")); x = H & is_("rapidspin") & (s.hp[0] > 0)
    for k in ("spk", "tspk", "seed"): u(s, k, 0, 0, x)
    g2 = W(isab(s, 0, "serenegrace") & ~is_("chatter"), 2, 1); tg = rl & (s.hp[1] > 0) & ~isabm(s, 1, "shielddust")
    for k in (0, 1):
        q = md[f"sec{k+1}"]; f = r("SEC", 100, k) < q[0] * g2; f2 = f & tg & ~(is_("chatter") & (s.sp[0] != SPX["chatot"])); boost(s, 1, q[3:], f2, True); q1 = q[1]
        if k == 0: tr = is_("triattack"); q1 = W(tr, jnp.array([BRN, PAR, FRZ])[r("TRI", 3)], q1); boost(s, 0, md["secself"], f & H, False)
        setst(s, 1, q1, f2 & (q1 > 0), True, R[LAB["SLPD"], 0]); u(s, "flin", 1, 1, f2 & (q[2] == 1) & ~isabm(s, 1, "innerfocus") & (s.fpun[1] == 0)); confuse(s, 1, f2 & (q[2] == 2), R[LAB["CONFD"], 0])
    x = rl & (s.hp[0] > 0) & is_("knockoff") & (s.it[1] > 0) & tk(1) & ~isabm(s, 1, "stickyhold"); consume(s, 1, x); u(s, "ko", 1, 1, x)
    u(s, "ctrd", 1, 2 * last, rl & (s.ctr[1] > 0) & (md["cat"] == 0)); u(s, "mird", 1, 2 * last, rl & (s.mir[1] > 0) & (md["cat"] == 1)); cure(s, 1, rl & (mt == T["Fire"]) & (s.stat[1] == FRZ)); ct = rl & (last > 0) & (md["f_contact"] > 0); p = ct & (r("CONT", 10) < 3)
    st = W(isab(s, 1, "static"), PAR, W(isab(s, 1, "flamebody"), BRN, W(isab(s, 1, "poisonpoint"), PSN, 0))); setst(s, 0, st, p & (st > 0), True, R[LAB["SLPD"], 0]); u(s, "attr", 0, 1, p & isab(s, 1, "cutecharm") & (s.gen[0] * s.gen[1] == 2)); d = hurt(s, 0, mh // 8, ct & isab(s, 1, "roughskin")); d2 = hurt(s, 0, mh // 4, ct & isab(s, 1, "aftermath") & (s.hp[1] == 0)); kabil(s, 1, (d > 0) | (d2 > 0))
    a1, b1 = types(s, 1); u(s, "cc", 1, mt + 1, rl & (s.hp[1] > 0) & isab(s, 1, "colorchange") & (mt != 17) & (a1 != mt) & (b1 != mt)); u(s, "ty", 1, jnp.stack([mt, -jnp.ones_like(mt)]), rl & (s.hp[1] > 0) & isab(s, 1, "colorchange") & (mt != 17) & (a1 != mt) & (b1 != mt)); u(s, "mbd", 1, last, rl); update_c(s, H | e)
    q = md["recoil"]; rc = (tot + sdmg) * q[0] // q[1]; hurt(s, 0, rc, H & (q[0] > 0) & (tot + sdmg > 0) & ~isab(s, 0, "rockhead")); hurt(s, 0, mh // 4, H & is_("struggle"), True); update_c(s, H | e)
    consume(s, 1, act); s.sash = s.sash.at[1].set(0); u(s, "hp", 0, 0, ko & (s.dbond[1] > 0)); d = hurt(s, 0, mh // 10, H & (s.lorb[0] > 0)); kn(s, "kit", 0, I["lifeorb"], d > 0); s.lorb = s.lorb.at[0].set(0)
    cx = (r("CCRIT", cden) < 1) & ~noc; cd = W(im, s.mhp[1], fin(W(cx, p1, p0), r("CROLL2", 16), cx)); hurt(s, 0, jnp.clip(cd // 2, 1, jnp.maximum(s.mhp[1] // 2, 1)), go & is_("highjumpkick") & ~H & (s.mhp[1] > 1), True)
    u(s, "chl", 0, m0, W(ic, H, ran) & (s.chl[0] == 0) & has_it(s, 0, "choiceband", "choicescarf", "choicespecs")); u(s, "sf", 0, 1, bench(s, 0) & (hwf | (H & is_("uturn") & (s.hp[0] > 0)))); s.mb = jnp.bool_(False)
def update_c(s, c):
    n = S(s); update(n)
    for k in ("stat", "stt", "conf", "it", "hp", "unb", "kit", "ksc"): s[k] = W(c, n[k], s[k])
def slot(s, R):
    """One queued action: a move or a switch (with Pursuit interception), plus anything it drags in."""
    a = W(s.ak[s.first] > 0, s.first, 1 - s.first); run = (s.ak[a] > 0) & (s.ended == 0) & ((s.reqs.sum() == 0)); s = fl(s, a == 1); sw = run & (s.ak[0] == 2) & (s.hp[0] > 0); tgt = s.at[0]
    can = (s.purs[1] > 0) & (s.ak[1] == 1) & (s.hp[1] > 0) & ~isin(s.stat[1], SLP, FRZ) & ~(isab(s, 1, "truant") & (s.truant[1] > 0)) & ((s.enc[1] == 0) | (s.encm[1] == M["pursuit"]))
    pa = sw & can; mvr = run & (s.ak[0] == 1) & (s.hp[0] > 0); pi = mvr & (s.pint > 0); u(s, "ak", 0, 0, run); s = fl(s, pa); u(s, "ak", 0, 0, pa); s.pint = W(run, 0, s.pint); domove(s, R, mvr | pa, pa | pi); s = fl(s, pa)
    dg = s.drag[1] > 0; s.drag = s.drag * 0; s = fl(s, dg); o = s.order[0]; ok = s.t_hp[0][o] > 0; ok = ok.at[0].set(False); pick = jnp.argmax(ok & (jnp.cumsum(ok) - 1 == rnd(R[LAB["DRAG"], 0], ok.sum())))
    swap_in(s, 0, W(dg, o[pick], tgt), sw | dg, jnp.bool_(False)); s = fl(s, dg); runsw(s, run); update_c(s, run); s = fl(s, a == 1)
    s.sf = W(s.hp > 0, s.sf, W(s.hw > 0, s.sf, 0)); s.ended = W(run & over(s), 1, s.ended)
    for i in (0, 1):
        f = 1 - i; pq = run & (s.sf[i] > 0) & (s.hp[i] > 0) & (s.ended == 0) & (s.purs[f] > 0) & (s.ak[f] == 1) & (s.hp[f] > 0) & ~isin(s.stat[f], SLP, FRZ) & ((s.enc[f] == 0) | (s.encm[f] == M["pursuit"])) & ~(isab(s, f, "truant") & (s.truant[f] > 0)); s.pint = W(pq, 1, s.pint)
    s.reqs = W(run & (s.ended == 0) & (s.pint == 0), s.sf, s.reqs); return s
def residual(s, R, c):
    r2 = R[:, :2]; swp = s.spd[1] > s.spd[0]; s = fl(s, swp); r2 = W(swp, r2[:, ::-1], r2); L = lambda i: c & (s.hp[i] > 0) & ~over(s)
    for i in (0, 1): x = c & (s.wish[i] > 0); add(s, "wish", i, -1, x); heal(s, i, s.mhp[i] // 2, x & (s.wish[i] == 0))
    x = c & (s.wt > 0); s.wt = W(x, s.wt - 1, s.wt); s.w = W(x & (s.wt == 0), 0, s.w); w = effw(s); nov = c & ~over(s); LW = lambda i: nov & (s.hp[i] > 0)  # weather hits both sides before anyone wins
    for i in (0, 1):
        a, b = types(s, i); q = w >= SAND; im = WIM[jnp.maximum(w - SAND, 0), a] + WIM[jnp.maximum(w - SAND, 0), b] > 0; im |= ((w == SAND) & isab(s, i, "sandveil")) | ((w == HAIL) & isab(s, i, "snowcloak")); hurt(s, i, s.mhp[i] // 16, LW(i) & q & ~im)
        ds = isab(s, i, "dryskin"); heal(s, i, s.mhp[i] // 8, LW(i) & ds & (w == RAIN)); hurt(s, i, s.mhp[i] // 8, LW(i) & ds & (w == SUN)); cure(s, i, LW(i) & isab(s, i, "hydration") & (w == RAIN))
    for i in (0, 1):
        f = 1 - i; h = s.mhp[i]; rr = lambda l: r2[LAB[l], i]; cure(s, i, L(i) & isab(s, i, "shedskin") & (s.stat[i] > 0) & (rnd(rr("SHED"), 100) < 33)); x = L(i) & isab(s, i, "speedboost") & (s.acts[i] > 0); kabil(s, i, x & (s.b[i, 4] < 6)); boost(s, i, [0, 0, 0, 0, 1, 0, 0], x, False)
        sl = has_it(s, i, "blacksludge"); po = has(s, i, "Poison"); d = heal(s, i, h // 16, L(i) & (has_it(s, i, "leftovers") | (sl & po))); d2 = hurt(s, i, h // 8, L(i) & sl & ~po); kn(s, "kit", i, s.it[i], (d > 0) | (d2 > 0))
        d = hurt(s, i, h // 8, L(i) & (s.seed[i] > 0) & (s.hp[f] > 0)); oz = isab(s, i, "liquidooze"); g = c & (d > 0); heal(s, f, d, g & ~oz); kabil(s, i, hurt(s, f, d, g & oz) > 0)
        st = s.stat[i]; ph = isab(s, i, "poisonheal"); l = L(i); add(s, "stt", i, 1, l & (st == TOX) & (s.stt[i] < 15)); q = l & (st >= PSN); heal(s, i, h // 8, q & ph); hurt(s, i, W(st == TOX, jnp.maximum(h // 16, 1) * s.stt[i], h // 8), l & ((st == BRN) | (st >= PSN)) & ~(ph & (st >= PSN)))
        hurt(s, i, h // 4, L(i) & (s.curse[i] > 0)); d = hurt(s, f, s.mhp[f] // 8, L(i) & isab(s, i, "baddreams") & (s.stat[f] == SLP) & (s.hp[f] > 0)); kabil(s, i, d > 0); l = L(i)
        x = l & (s.enc[i] > 0); add(s, "enc", i, -1, x); u(s, "enc", i, 0, x & ~jnp.any((s.mv[i] == s.encm[i]) & (s.pp[i] > 0))); add(s, "taunt", i, -1, l & (s.taunt[i] > 0)); x = l & (s.yawn[i] > 0); add(s, "yawn", i, -1, x); setst(s, i, jnp.int32(SLP), x & (s.yawn[i] == 0), True, rr("SLPD"))
        setst(s, i, jnp.int32(TOX), l & has_it(s, i, "toxicorb"), False, rr("SLPD"))
    s.tr = W(c & (s.tr > 0), s.tr - 1, s.tr)
    for i in (0, 1):
        l = L(i); add(s, "slowc", i, -1, l & isab(s, i, "slowstart") & (s.acts[i] > 0) & (s.slowc[i] > 0)); x = l & (s.stalld[i] > 0); add(s, "stalld", i, -1, x); u(s, "stallc", i, 0, x & (s.stalld[i] == 0))
        x = l & (s.lkd[i] > 0); add(s, "lkd", i, -1, x); z = x & (s.lkd[i] == 0); confuse(s, i, z & (s.lkt[i] <= 1), r2[LAB["CONFD"], i]); y = x & ~z; u(s, "lkd", i, 0, y & (s.stat[i] == SLP)); add(s, "lkt", i, -1, y)
        for k in ("rech", "chg"): add(s, k, i, -1, l & (s[k][i] > 0))
        u(s, "truant", i, (s.truant[i] == 0) & (s.acts[i] > 0), l & isab(s, i, "truant"))
    for k in ("flin", "prot", "fpun", "fpl", "ctr", "ctrd", "mir", "mird", "purs", "roost", "sash", "lorb", "cu"): s[k] = W(c, 0, s[k])
    s = fl(s, swp); s.ended = W(c & over(s), 1, s.ended); return s
def endturn(s, c):
    for i in (0, 1): kn(s, "ksc", i, s.ksc[i, s.ai[i]] + 1, c & (s.stat[i] == TOX) & (s.hp[i] > 0))
    s.turn = s.turn + c; ch_ = isin(s.it, I["choiceband"], I["choicescarf"], I["choicespecs"]) & jnp.any(s.mv == s.chl[:, None], 1); s.chl = W(c & ~ch_, 0, s.chl); s.mbd = W(c, -1, s.mbd); s.acts = s.acts + (c & (s.hp > 0)); s.phase = W(c, 0, s.phase)
def usable(s):
    n = s.mv > 0; ok = n & (s.pp > 0); ok &= (s.chl[:, None] == 0) | (s.mv == s.chl[:, None]); ok &= (s.enc[:, None] == 0) | (s.mv == s.encm[:, None]); return ok & ((s.taunt[:, None] == 0) | (MV["cat"][s.mv] != 2))
def legal(s):
    s = S(s); us = usable(s); lk = (s.rech > 0) | (s.chg > 0) | (s.lkd > 0); one = lk | ~us.any(1); mv = W(one[:, None], jnp.arange(4) == 0, us); al = (s.t_hp > 0) & (jnp.arange(6)[None] != s.ai[:, None])
    tr = jnp.stack([(s.hp[1 - i] > 0) & ((isab(s, 1 - i, "shadowtag") & ~isab(s, i, "shadowtag")) | (isab(s, 1 - i, "arenatrap") & grounded(s, i)) | (isab(s, 1 - i, "magnetpull") & has(s, i, "Steel"))) for i in (0, 1)])
    a = jnp.concatenate([mv, al & ~(lk | tr)[:, None]], 1); b = jnp.concatenate([jnp.zeros((2, 4), bool), al & (s.reqs > 0)[:, None]], 1); return W(s.ended > 0, False, W(s.phase == 0, a, b))
def step(s, act, R):
    s = S(s); P0 = (s.phase == 0) & (s.ended == 0); P1 = (s.phase == 1) & (s.ended == 0)
    # choices for a new turn
    us = usable(s); m = jnp.take_along_axis(s.mv, jnp.clip(act, 0, 3)[:, None], 1)[:, 0]; m = W(us.any(1), m, M["struggle"]); m = W(s.lkd > 0, s.lkm, m); m = W(s.chg > 0, M["solarbeam"], m); m = W(s.rech > 0, 0, m); sw = act >= 4
    s.am = W(P0, m, s.am); s.ak = W(P0, 1 + sw, s.ak); s.at = W(P0, act - 4, s.at); cu = P0 & isin(s.it, I["custapberry"]) & jnp.all(s.ak == 1) & (4 * s.hp <= W(isin(s.ab, A["gluttony"]), 2, 1) * s.mhp); s.cu = W(P0, cu, s.cu); s.apr = W(P0, MV["prio"][m] * 10 + cu, s.apr)
    for i in (0, 1): setspd(s, i, P0)
    for k, n in (("purs", "pursuit"), ("fpun", "focuspunch"), ("ctr", "counter"), ("mir", "mirrorcoat")): s[k] = W(P0 & ~sw & (m == M[n]), 1, s[k])
    k0 = s.ak * 100000000 + W(s.ak == 1, s.apr * 100000, 0) + s.spd; s.first = W(P0, (k0[1] > k0[0]).astype(jnp.int32), s.first); s.resid = W(P0, 1, s.resid); s.pint = W(P0, 0, s.pint); update_c(s, P0)
    # replacements
    rq = s.reqs > 0; s.reqs = W(P1, 0, s.reqs)
    for i in (0, 1): swap_in(s, i, act[i] - 4, P1 & rq[i], s.sf[i] > 0)
    dead = (s.hp == 0) & jnp.stack([bench(s, 0), bench(s, 1)]); again = P1 & ((s.resid == 0) & dead | ((s.sf > 0) & dead)); s.ended = W(P1 & over(s), 1, s.ended); s.reqs = W(P1 & (s.ended == 0), again, s.reqs); g = P1 & (s.reqs.sum() == 0) & (s.ended == 0); an = runsw(s, g); update_c(s, g)
    for k in (0, 1): s = slot(s, R[k])
    res = (s.resid > 0) & (s.ended == 0) & (s.reqs.sum() == 0)
    for i in (0, 1): setspd(s, i, res)
    s = residual(s, R[2], res); s.resid = W(res, 0, s.resid); dead = (s.hp == 0) & jnp.stack([bench(s, 0), bench(s, 1)]); nr = res & (s.ended == 0) & jnp.any(dead); s.reqs = W(nr, dead, s.reqs); update_c(s, res & ~nr & (s.ended == 0))
    for i in (0, 1): save_team(s, i, jnp.bool_(True))
    s.kst = s.t_stat
    for i in (0, 1): kn(s, "kcf", i, effw(s), (s.hp[i] > 0) & (s.sp[i] == SPX["castform"]) & (s.tf[i] == 0) & isab(s, i, "forecast"))
    wait = s.reqs.sum() > 0; s.phase = W(wait, 1, s.phase); endturn(s, (P0 | P1) & ~wait & (s.ended == 0) & (s.resid == 0)); return {k: s[k] for k in s}
def winner(s): al = jnp.stack([(s["t_hp"][i] > 0).any() for i in (0, 1)]); return W(s["ended"] == 0, 0, al[0].astype(jnp.int32) - al[1].astype(jnp.int32))  # +1 side 0, -1 side 1
def init(team):
    """team: dict of the TEAM fields plus 'it', each [2, 6, ...]."""
    s = S(); z = lambda *sh: jnp.zeros((2, *sh), jnp.int32)
    for k in TEAM: s["t_" + k] = jnp.asarray(team[k], jnp.int32)
    for k, n in PERS.items(): s["t_" + k] = z(6, 4) if n else z(6)
    s.t_it = jnp.asarray(team["it"], jnp.int32); s.t_hp = s.t_mhp; s.t_pp = MV["pp"][s.t_mv]
    for k, n in {**TEAM, **PERS}.items(): s[k] = z(n) if n else z()
    for k in VOL + SIDE: s[k] = z()
    for k, n in KN.items(): s[k] = z(6, n) if n else z(6)
    s.kfm = s.t_sp
    s.ai, s.b, s.ty = z(), z(7), z(2); s.order = jnp.tile(jnp.arange(6), (2, 1)); 
    for k in FIELD: s[k] = jnp.int32(0)
    s.mb = jnp.bool_(False)
    for i in (0, 1):
        for k in (*TEAM, *PERS): s[k] = s[k].at[i].set(s["t_" + k][i, 0])
        s.ty = s.ty.at[i].set(SPT[s.sp[i]])
    s.mbd = s.mbd - 1; s.runs = s.runs + 1
    for i in (0, 1): kseen(s, i, jnp.bool_(True)); setspd(s, i, True)
    runsw(s, jnp.bool_(True)); update(s); endturn(s, jnp.bool_(True)); return {k: s[k] for k in s}
def dice(key): return jax.random.bits(key, (3, NL, K), jnp.uint32)