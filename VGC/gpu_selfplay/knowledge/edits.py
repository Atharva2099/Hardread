"""Edit one saved position (the net's input vector) without the game engine. Text and vector models then see the same edit."""
import numpy as np
import tokens as T

SPECIES = {v: k for k, v in T.SP.items()}
ABILITY = {v: k for k, v in T.AB.items()}
MOVE = {v: k for k, v in T.MV.items()}
FIXED = {"seismictoss", "nightshade"}
ME, FOE, AM = 0, 6, 12*T.PR + T.FF
# columns in a move: id, type, category, there, power, accuracy, priority, pp, eff/4, stab, damage


def types_of(name):
    return [T.TYPES.index(t.upper()) + 1 for t in T.G4.pokedex[name]["types"] if t.upper() in T.TYPES]


def split(x):
    x = np.array(x, np.float32)
    r = x[:12*T.PR].reshape(12, T.PR)
    return x, r, r[:, 47:].reshape(12, 4, 11), x[AM:].reshape(4, 11)


def times(attack, defend, ability=""):
    name = T.TYPES[attack-1]
    if T.ABSORB.get(ability) == name:
        return 0.
    return float(np.prod([T._m(name, (T.TYPES[d-1],)) for d in defend]))


def rename(x, row, name):
    x, r, _, _ = split(x)
    r[row, 0] = T.SP[name]
    return x


def retype_foe(x, name):
    """Give the opposing active Pokemon another name and its types; redo effectiveness and damage. None if a number cannot be redone.
    Its stats, HP, item and moves stay, so only the typing changes the numbers."""
    x, r, pm, am = split(x)
    if ABILITY.get(int(r[FOE, 2]), ""):  # a known ability could add its own immunity (unknown is stored as "")
        return None
    new = types_of(name)
    r[FOE, 0], r[FOE, 3], r[FOE, 4] = T.SP[name], new[0], new[1] if len(new) > 1 else 0
    for q in [am] + [pm[i] for i in range(6)]:
        for m in q:
            if m[3] < .5 or m[1] < .5:
                continue
            old, now = m[8]*4, times(int(m[1]), new)
            if m[2] != 3 and m[4] > 0 and (old == 0 or m[10] >= 2):
                return None
            if MOVE.get(int(m[0])) in FIXED:
                if old == 0:
                    return None
                m[10] *= now > 0
            elif old > 0:
                m[10] = min(m[10] * now / old, 2)
            m[8] = now/4
    for i in range(6):
        if r[i, 6] > .5:
            mine = [int(t) for t in r[i, 3:5] if t > 0]
            if mine:
                r[i, 44] = max(times(t, mine, ABILITY.get(int(r[i, 2]), "")) for t in new) / 4
            r[i, 45] = 0 if r[i, 9] > .5 else pm[i, :, 10].max()
    for m in pm[FOE]:
        if m[3] > .5:
            stab = float(int(m[1]) in new)
            if MOVE.get(int(m[0])) not in FIXED:
                m[10] = min(m[10] * 1.5**(stab - m[9]), 2)
            m[9] = stab
    r[FOE, 45] = 0 if r[FOE, 9] > .5 else pm[FOE, :, 10].max()
    return x


def retype_me(x, name):
    """Give our active Pokemon another name, its types and matching same-type flags. Damage numbers stay."""
    x, r, pm, am = split(x)
    new = types_of(name)
    r[ME, 0], r[ME, 3], r[ME, 4] = T.SP[name], new[0], new[1] if len(new) > 1 else 0
    for q in (am, pm[ME]):
        for m in q:
            m[9] = float(int(m[1]) in new)
    return x


def selfcheck(xs):
    """Redoing the numbers for the true opponent must give back the saved vector."""
    done, worst = 0, 0.
    for x in xs:
        r = split(x)[1]
        name = SPECIES.get(int(r[FOE, 0]))
        if name is None or [int(t) for t in r[FOE, 3:5] if t > 0] != types_of(name):
            continue
        y = retype_foe(x, name)
        if y is not None:
            done += 1
            worst = max(worst, float(np.abs(y - x).max()))
    print("edit self-check: positions", done, "largest difference", worst)
    assert done > 100 and worst < 2e-3