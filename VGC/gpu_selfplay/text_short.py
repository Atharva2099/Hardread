"""Short battle text for Qwen, written from net's own input vector (tokens.encode / obs.view), so saved data, real games and the GPU simulator all give the same words."""
import numpy as np, tokens as T
inv = lambda d: {v: k for k, v in d.items()}
SP, AB, MV = inv(T.SP), inv(T.AB), inv(T.MV); IT = {}
for n in ("leftovers lifeorb choiceband choicescarf choicespecs focussash expertbelt sitrusberry lumberry chestoberry custapberry blacksludge toxicorb flameorb damprock lightball thickclub stick souldew quickpowder silkscarf griseousorb adamantorb lustrousorb salacberry petayaberry liechiberry "
          "dracoplate dreadplate earthplate fistplate flameplate icicleplate insectplate ironplate meadowplate mindplate skyplate splashplate spookyplate stoneplate toxicplate zapplate pixieplate metalpowder heatrock icyrock smoothrock lightclay scopelens widelens powerherb whiteherb mentalherb shellbell brightpowder kingsrock razorclaw").split(): IT.setdefault(T.item_id(n), n)
ST = ["", "burned", "out", "frozen", "paralysed", "poisoned", "asleep", "badly poisoned"]; BO = ["atk", "def", "spa", "spd", "spe", "acc", "eva"]; EF = [e.lower().replace("_", " ") for e in T.EF]; L = "ABCDEFGHI"
P0, F0, A0 = 47, 12 * T.PR, 12 * T.PR + T.FF; r = lambda v: int(round(float(v)))
def pct(v): return f"{max(1, r(v * 100)) if v > 0 else 0}%"
def item(v, own): i = r(v); return IT.get(i, "other item") if i else ("no item" if own else "")
def mon(m, own):
    n = SP.get(r(m[0]), "?")
    if m[9] > .5: return n + " out"
    return " ".join(x for x in (n, pct(m[10]), ST[r(m[5])], item(m[1], own), "" if own else AB.get(r(m[2]), "")) if x)
def extra(m): b = [f"{k}{r(v * 6):+d}" for k, v in zip(BO, m[19:26]) if r(v * 6)] + [e for e, v in zip(EF, m[26:44]) if v > .5]; return " (" + ", ".join(b) + ")" if b else ""
def moves(m): q = m[P0:].reshape(4, 11); return [x for x in q if x[3] > .5]
def mv(x, dmg=True): n = MV.get(r(x[0]), "?"); return n if r(x[2]) == 3 or not dmg else f"{n} {pct(x[10])}" + ("" if x[4] > 0 or x[10] > 0 else "?")
def side(f): return " ".join(f"{n}{r(v * 3)}" for n, v in (("spikes", f[0]), ("tspikes", f[1])) if v > 0) or "clear"
def text(x, mask):
    """-> state text, [(action, option text)]"""
    x = np.asarray(x, np.float32); R = x[:F0].reshape(12, T.PR); f = x[F0:A0]; am = x[A0:].reshape(4, 11); we = [w for w, v in zip(("rain", "sun", "sand", "hail"), f[:4]) if v > .5]; me, foe = R[0], R[6]
    o = [f"Turn {r(f[20] * 50)}, " + ", ".join(we + ["trick room"] * int(f[18] > .5) + [f"your side {side(f[4:])}", f"foe side {side(f[11:])}"]) + (", you must switch" if f[23] > .5 else (", you are faster" if f[25] > .5 else ", foe is faster"))]
    o.append("You: " + mon(me, True) + extra(me)); k = moves(foe); o.append("Foe: " + mon(foe, False) + extra(foe) + (" knows " + ", ".join(mv(q) for q in k) if k else ""))
    b = [m for m in R[7:] if m[6] > .5]; o.append("Foe bench: " + "; ".join(mon(m, False) + (" knows " + ", ".join(mv(q, False) for q in moves(m)) if m[9] < .5 and moves(m) else "") for m in b) + ("; " if b else "") + f"{5 - len(b)} unseen")
    opt = []
    for a in np.flatnonzero(mask):
        if a < 4: opt.append((int(a), mv(am[a])))
        else:
            m = R[a - 3]; q = moves(m); best = max(q, key=lambda z: z[10]) if q else None; opt.append((int(a), f"switch {mon(m, True)}, takes x{m[44] * 4:g}, best {mv(best) if best is not None else 'none'}"))
    return "\n".join(o), opt
def prompt(state, options): return state + "\nOptions:\n" + "\n".join(f"{L[i]} {t}" for i, t in enumerate(options)) + "\nBest:"