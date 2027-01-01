"""What a player sees on screen, and nothing worked out for them: no damage, effectiveness, same-type flag or who is faster.
Same interface as text_short.text. "screen" leaves out our own stats, move PP and status turns; "sheet" adds them (stats of the active Pokemon) and "sheet6" gives stats for the whole team.
The sheet views need 40 more numbers after the vector: sheet.sheet (live) or gen4sim/obs.sheet (simulator)."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import text_short as X
import tokens as T

CAT = ["", "physical", "special", "status"]
TYPE = ["?"] + [t.capitalize() for t in T.TYPES]
REAL = SimpleNamespace(sp=X.SP, ab=X.AB, mv=X.MV, it=X.IT, ty=TYPE)
FULL_POWER = {"return", "frustration"}  # listed as 0 in the data, shown as 102 in the game


def types(m, N):
    return "/".join(N.ty[X.r(t)] for t in m[3:5] if t > 0) or "?"


def move(q, N, short=False):
    name, kind, cat, power = N.mv.get(X.r(q[0]), "?"), N.ty[X.r(q[1])], X.r(q[2]), X.r(q[4]*150)
    if cat == 3:
        out = f"{name} {kind} status"
    else:
        power = 102 if X.MV.get(X.r(q[0])) in FULL_POWER else power or "varies"
        out = f"{name} {kind} {power}" if short else f"{name} {kind} {CAT[cat]} {power}"
    return out if short or q[5] >= .995 else f"{out} acc {X.pct(q[5])}"


def item(v, own, N):
    i = X.r(v)
    return N.it.get(i, "other item") if i else ("no item" if own else "")


def stats(s):
    return "" if s is None or not s[0] else " ".join(f"{k} {X.r(v)}" for k, v in zip(("maxhp", "atk", "def", "spa", "spd"), s))


def status(m, turns):
    i, n = X.r(m[5]), X.r(m[46]*8)
    return X.ST[i] + (f" {n} turn" + "s" * (n > 1) if turns and i in (6, 7) and n else "")


def mon(m, own, N, turns=False):
    name = N.sp.get(X.r(m[0]), "?")
    if m[9] > .5:
        return name + " out"
    return " ".join(w for w in (name, types(m, N), f"L{X.r(m[11]*100)}", X.pct(m[10]), status(m, turns),
                                item(m[1], own, N), N.ab.get(X.r(m[2]), "")) if w)


def known(m, word, N):
    q = [] if m[9] > .5 else X.moves(m)
    return f" {word} " + ", ".join(move(k, N, True) for k in q) if q else ""


def text(x, mask, N=REAL, full=0):
    """-> state text, [(action, option text)]. full: 1 adds our active's stats, PP and status turns, 2 adds the bench's stats too."""
    x = np.asarray(x, np.float32)
    x, own = x[:T.OBS_DIM], x[T.OBS_DIM:]
    assert not full or len(own) == 40
    sheet = lambda i: " " + stats(own[6*i:6*i+6]) if full > (i > 0) else ""
    rows, f, am = x[:X.F0].reshape(12, T.PR), x[X.F0:X.A0], x[X.A0:].reshape(4, 11)
    me, foe = rows[0], rows[6]
    top = [f"Turn {X.r(f[20]*50)}"] + [w for w, v in zip(("rain", "sun", "sand", "hail"), f[:4]) if v > .5]
    top += ["trick room"] * int(f[18] > .5) + [f"your side {X.side(f[4:])}", f"foe side {X.side(f[11:])}"]
    top += ["you must switch"] * int(f[23] > .5)
    bench = [m for m in rows[7:] if m[6] > .5]
    state = "\n".join([", ".join(top),
                       "You: " + mon(me, True, N, full) + X.extra(me) + sheet(0) + f" speed {X.r(me[18]*400)}",
                       "Foe: " + mon(foe, False, N, full) + X.extra(foe) + known(foe, "knows", N),
                       "Foe bench: " + "; ".join([mon(m, False, N, full) + known(m, "knows", N) for m in bench] + [f"{5-len(bench)} unseen"])])
    options = []
    for a in np.flatnonzero(mask):
        m = rows[a-3] if a >= 4 else None
        if a < 4:
            line = move(am[a], N) + (f" pp {X.r(own[36+a])}" if full and own[36+a] >= 0 else "")
        else:
            line = "switch " + mon(m, True, N, full) + (sheet(a-3) + f" speed {X.r(m[18]*400)}" if full == 2 else "") + known(m, "with", N)
        options.append((int(a), line))
    return state, options


def vector(x):
    """The same rule for the small net's input: blank every worked-out number. Batch of raw vectors."""
    x = np.array(x, np.float32)
    rows = x[:, :X.F0].reshape(-1, 12, T.PR)
    rows[:, :, 12:18] = 0          # base stats
    rows[:, 6:, 18] = 0            # guessed foe speed
    rows[:, :, 44:46] = 0          # best damage either way
    for start in (*range(47, 91, 11),):  # by index: reshaping this slice makes a copy, and zeros written to a copy are lost
        rows[:, :, start+8:start+11] = 0   # effectiveness, same-type flag, damage
    x[:, X.A0:].reshape(-1, 4, 11)[..., 8:11] = 0
    x[:, X.A0-1] = 0               # who is faster
    return x


def sheet(x, mask):
    return text(x, mask, full=1)


def sheet6(x, mask):
    return text(x, mask, full=2)


def make_swaps(X_rows, seed=77):
    """Every name that occurs gets another real name of the same kind, always the same one, never its own."""
    rng, rows, am = np.random.default_rng(seed), X_rows[:, :X.F0].reshape(-1, 12, T.PR), X_rows[:, X.A0:].reshape(-1, 11)
    seen = dict(sp=rows[..., 0], ab=rows[..., 2], it=rows[..., 1], mv=np.concatenate([rows[..., 47::11].ravel(), am[:, 0]]))
    out = {"ty": dict(enumerate(TYPE))}
    ids = rng.permutation(np.arange(1, 18))
    out["ty"].update({int(a): TYPE[b] for a, b in zip(ids, np.roll(ids, 1))})
    for k, v in seen.items():
        real = getattr(REAL, k)
        ids = rng.permutation([i for i in np.unique(np.rint(v)).astype(int) if real.get(int(i))])
        out[k] = {int(a): real[int(b)] for a, b in zip(ids, np.roll(ids, 1))}
    return out


def swapped(x, mask):
    global SWAP
    if SWAP is None:
        d = {k: {int(i): n for i, n in v.items()} for k, v in json.loads(Path(__file__).with_name("swaps.json").read_text()).items()}
        SWAP = SimpleNamespace(**{k: getattr(REAL, k) | d[k] for k in ("sp", "ab", "mv", "it")}, ty=[d["ty"][i] for i in range(18)])
    return text(x, mask, SWAP)


SWAP = None
