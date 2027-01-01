"""Did the players learn matchups from play? Edits to positions shown in the player's view (no damage numbers in the input).
probe3.py <out.json> <teacher net.npz> <name=kind:checkpoint|base> ...   The damage estimate is only the answer key; the teacher does see it."""
import json, os, sys
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer
import edits as E
import netv2
import screen
from models import Student, full_inputs, teacher_config

T = E.T
NEUTRAL = "pressure"


def redo(m, now=None, stab=None):
    """New effectiveness and/or same-type flag for one move, damage rescaled. False if it cannot be redone."""
    if m[3] < .5 or m[1] < .5:
        return True
    hits, fixed = m[2] != 3 and m[4] > 0, E.MOVE.get(int(m[0])) in E.FIXED
    if now is not None:
        old = m[8] * 4
        if (hits or fixed) and now != old and (old == 0 or m[10] >= 2):
            return False
        if old > 0:
            m[10] = m[10] * (now > 0) if fixed else min(m[10] * now / old, 2)
        m[8] = now / 4
    if stab is not None:
        if hits and not fixed and stab != m[9] and m[10] >= 2:
            return False
        if not fixed:
            m[10] = min(m[10] * 1.5**(stab - m[9]), 2)
        m[9] = stab
    return True


def retype_me(x, name):
    x, r, pm, am = E.split(x)
    new, ability = E.types_of(name), E.ABILITY.get(int(r[E.ME, 2]), "")
    r[E.ME, 0], r[E.ME, 3], r[E.ME, 4] = T.SP[name], new[0], new[1] if len(new) > 1 else 0
    if not all([redo(m, stab=float(int(m[1]) in new)) for q in (am, pm[E.ME]) for m in q]):
        return None
    if not all([redo(m, now=E.times(int(m[1]), new, ability) if m[1] > .5 else None) for m in pm[E.FOE]]):
        return None
    foe = [int(t) for t in r[E.FOE, 3:5] if t > 0]
    r[E.ME, 44] = max((E.times(t, new, ability) for t in foe), default=1.) / 4
    r[E.ME, 45] = pm[E.ME, :, 10].max()
    r[E.FOE, 45] = 0 if r[E.FOE, 9] > .5 else pm[E.FOE, :, 10].max()
    return x


def give_ability(x, name):
    x, r, pm, am = E.split(x)
    r[E.FOE, 2] = T.AB[name]
    kind = T.ABSORB.get(name)
    for q in [am] + [pm[i] for i in range(6)]:
        for m in q:
            if kind and m[3] > .5 and int(m[1]) == T.TYPES.index(kind) + 1:
                m[8] = m[10] = 0
    for i in range(6):
        if r[i, 6] > .5:
            r[i, 45] = 0 if r[i, 9] > .5 else pm[i, :, 10].max()
    return x


def attacks(x, mask):
    am = E.split(x)[3]
    return {a: float(am[a, 10]) for a in range(4) if mask[a] and am[a, 2] != 3 and am[a, 10] > 0}


def species(x, row):
    return E.SPECIES.get(int(E.split(x)[1][row, 0]))


def true_types(x, row):
    r, name = E.split(x)[1], species(x, row)
    return name in T.G4.pokedex and [int(t) for t in r[row, 3:5] if t > 0] == E.types_of(name)


def selfcheck(X):
    """Redoing the numbers for the true Pokemon must give back the saved vector."""
    for label, row, f in (("foe", E.FOE, E.retype_foe), ("ours", E.ME, retype_me)):
        done, worst = 0, 0.
        for x in X:
            if true_types(x, row) and E.split(x)[1][row, 9] < .5:
                y = f(x, species(x, row))
                if y is not None:
                    done, worst = done + 1, max(worst, float(np.abs(y - x).max()))
        print("self-check", label, "positions", done, "largest difference", worst, flush=True)
        assert done > 100 and worst < 2e-3


def build(X, M, rng):
    """name -> list of (row, wanted-before, wanted-after, {variant: vector})"""
    out = {k: [] for k in ("type swap", "type swap, best attack stays best", "type immunity", "ability immunity", "same-type bonus")}
    pool = [sorted({species(x, w) for x in X if true_types(x, w)}) for w in (E.ME, E.FOE)]
    absorb = {T.TYPES.index(t) + 1: a for a, t in reversed(list(T.ABSORB.items()))}
    for n, (x, m) in enumerate(zip(X, M)):
        d, r, am = attacks(x, m), E.split(x)[1], E.split(x)[3]
        if len(d) < 2 or not (true_types(x, E.FOE) and true_types(x, E.ME)):
            continue
        top = sorted(d, key=d.get)[::-1]
        old = top[0]
        if d[old] - d[top[1]] < .15:
            continue
        me, foe = species(x, E.ME), species(x, E.FOE)
        if not E.ABILITY.get(int(r[E.FOE, 2]), ""):
            if int(am[old, 1]) in absorb and d[top[1]] >= .15 and am[top[1], 1] != am[old, 1]:
                a = absorb[int(am[old, 1])]
                out["ability immunity"].append((n, old, top[1], {"before": x, "unrelated ability": give_ability(x, NEUTRAL), "immune ability": give_ability(x, a)}))
            need = {"type swap", "type swap, best attack stays best", "type immunity"}
            for name in rng.permutation(pool[1])[:40]:
                if not need:
                    break
                if T.SP[name] in {int(v) for v in r[6:, 0]}:
                    continue
                y = E.retype_foe(x, name)
                if y is None:
                    continue
                e = {a: float(E.split(y)[3][a, 10]) for a in d}
                new = max(e, key=e.get)
                rest = max(v for a, v in e.items() if a != new)
                if e[new] - rest < .15 or E.types_of(name) == E.types_of(foe):
                    continue
                kind = "type swap, best attack stays best" if new == old else "type immunity" if e[old] == 0 else "type swap"
                if kind in need:
                    need.remove(kind)
                    out[kind].append((n, old, new, {"before": x, "name only": E.rename(x, E.FOE, name), "types only": E.rename(y, E.FOE, foe), "both": y}))
        if am[old, 9] > .5:
            for name in rng.permutation(pool[0])[:40]:
                if T.SP[name] in {int(v) for v in r[:6, 0]}:
                    continue
                y = retype_me(x, name)
                if y is None:
                    continue
                e = {a: float(E.split(y)[3][a, 10]) for a in d}
                new = max(e, key=e.get)
                if new != old and e[new] - max(v for a, v in e.items() if a != new) >= .15:
                    out["same-type bonus"].append((n, old, new, {"before": x, "name only": E.rename(x, E.ME, name), "types only": E.rename(y, E.ME, me), "both": y}))
                    break
    return out


def player(m, tok, view):
    @torch.no_grad()
    def go(X, M):
        X, M, out = np.stack(X), np.stack(M), []
        for j in range(0, len(X), 128):
            mask = M[j:j+128]
            if view is None:
                z, order = m(torch.from_numpy(X[j:j+128]).cuda())[0], np.tile(np.arange(9), (len(mask), 1))
            else:
                b, _, order = full_inputs(X[j:j+128], mask, tok, view=view)
                with torch.autocast("cuda", torch.bfloat16):
                    z = m(b)[0]
            rows = np.arange(len(mask))[:, None]
            z = np.where((order >= 0) & mask[rows, order], z.float().cpu().numpy(), -np.inf)
            out.append(order[rows[:, 0], z.argmax(1)])
        return np.concatenate(out)
    return go


def share(q):
    return round(float(np.mean(q)), 3) if len(q) else None


def tests(play, X, M, act, sets):
    out = {"teacher's move": share(play(X, M) == act)}
    for name, rows in sets.items():
        n, old, new = (np.array([s[k] for s in rows]) for k in range(3))
        first = None
        for v in rows[0][3]:
            c = play([s[3][v] for s in rows], [M[i] for i in n])
            first = c if v == "before" else first
            hit = first == old  # it wanted the best attack before the edit
            out[f"{name} | {v}"] = dict(old=share(c == old), new=share(c == new), other=share((c != old) & (c != new)),
                                        had_old_now_new=share((c == new)[hit]), had_old_keeps=share((c == old)[hit]), n=len(rows), n_had=int(hit.sum()))
    # Unedited positions where the biggest base power is not the biggest damage.
    c = play(X, M)
    a, b, tot, right, chance = 0, 0, 0, [], []
    for x, m, k in zip(X, M, c):
        d, am = attacks(x, m), E.split(x)[3]
        if len(d) < 2 or k not in d:
            continue
        best = max(d, key=d.get)
        if d[best] - sorted(d.values())[-2] < .15:
            continue
        right.append(k == best)
        chance.append(1 / len(d))
        power = max(d, key=lambda q: am[q, 4])
        if am[power, 4] > am[best, 4]:
            tot, a, b = tot + 1, a + (k == best), b + (k == power)
    out["picked strongest attack, when attacking"] = [share(right), "chance", share(chance), "n", len(right)]
    out["biggest power is not biggest damage: picks damage / power"] = [round(a/max(tot, 1), 3), round(b/max(tot, 1), 3), "n", tot]
    return out


def show(r):
    for k, v in r.items():
        print("  ", k, v, flush=True)


if __name__ == "__main__":
    G, base = Path(os.environ["KNOW_DATA"]), os.environ["KNOW_BASE"]
    rng = np.random.default_rng(5)
    g = np.fromiter((json.loads(l)["g"] for l in (G / "text.jsonl").open()), np.int32)
    rows = np.sort(rng.choice(np.flatnonzero(g >= 2500), int(os.environ.get("ROWS", 12000)), replace=False))  # games no student trained on
    X, M, act = (np.array(np.load(G / f"{k}.npy", mmap_mode="r")[rows]) for k in ("x", "mask", "act"))
    X, M = X.astype(np.float32), M.astype(bool)
    selfcheck(X[:1500])
    sets = build(X, M, rng)
    print({k: len(v) for k, v in sets.items()}, flush=True)
    for k, v in sets.items():
        n, old, new, q = v[0]
        print("EXAMPLE", k, "| old best:", E.MOVE[int(E.split(X[n])[3][old, 0])], "| new best:", E.MOVE[int(E.split(X[n])[3][new, 0])])
        for name, x in q.items():
            print("  ", name, "||", " || ".join(screen.text(x, M[n])[0].split("\n")[1:3]))
    if sys.argv[1] == "dry":
        sys.exit()
    d, ff, layers, heads = teacher_config(sys.argv[2])
    net = netv2.Net(d=d, layers=layers, heads=heads, ff=ff)
    with np.load(sys.argv[2]) as z:
        net.load_state_dict({k[2:]: torch.from_numpy(z[k]).float() for k in z.files if k.startswith("p.")})
    res = {"teacher": tests(player(net.cuda().eval(), None, None), X, M, act, sets)}
    print("== teacher")
    show(res["teacher"])
    for spec in sys.argv[3:]:
        name, path = spec.split("=", 1)
        kind, path = path.split(":", 1)
        tok = AutoTokenizer.from_pretrained(base) if kind in "ABC" else None
        ck = None if path == "base" else torch.load(path, map_location="cpu", weights_only=True)
        m = Student(kind, base, sys.argv[2], tok, restore=ck is not None, full=True, head=bool(ck and ck["head"]), view="screen")
        if ck:
            assert ck["model"] == kind and ck["view"] == "screen" and ck["stage"] == "game"
            m.load_state_dict(ck["state"])
        res[name] = tests(player(m.cuda().eval(), tok, "screen"), X, M, act, sets)
        print("==", name)
        show(res[name])
        del m, ck
        torch.cuda.empty_cache()
    with open(sys.argv[1], "x") as f:
        json.dump(res, f)
    print("PROBE3_DONE")