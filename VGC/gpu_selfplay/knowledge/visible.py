"""The sole boundary between tokens.encode/obs.view and the students."""
import json
from collections import Counter
from pathlib import Path
import numpy as np
import tokens as T

assert (T.PR, T.FF, T.OBS_DIM) == (91, 26, 1162)
F, A = 1092, 1118
MON = [0, 1, 2, 5, *range(6, 12), *range(19, 44), 46]
SCALE = [1]*8 + [100, 100] + [6]*7 + [1]*18 + [8]
FIELD = [1]*4 + [3, 3, 1, 1, 1, 1, 1]*2 + [1, 1, 50, 6, 6, 1, 1]
LETTERS = "ABCDEFGHI"


def names(mapping, n):
    ids = np.zeros(n, np.int32)
    words = ["?"]
    for word, idx in mapping.items():
        if word:
            ids[idx] = len(words)
            words.append(word)
    return ids, words


SP, species = names(T.SP, T.N_SP)
AB, abilities = names(T.AB, T.N_AB)
MV, moves = names(T.MV, T.N_MV)
for m, i in T.MV.items():
    if m.startswith("hiddenpower"):
        MV[i] = MV[T.MV["hiddenpower"]]
catalog = json.loads(Path(__file__).with_name("items.json").read_text())
counts = Counter(map(T.item_id, catalog))
IT, items = names({n: T.item_id(n) for n in catalog if counts[T.item_id(n)] == 1}, T.N_IT)
IT[1:][IT[1:] == 0] = len(items)
items.append("other")
status = ["-"] + T.ST


def visible(x, mask):
    """Batch or single. Integer units: percent HP, levels, layers, turns and stages."""
    x = np.asarray(x)
    mask = np.asarray(mask, bool)
    shape = x.shape[:-1]
    assert x.shape[-1] == T.OBS_DIM and mask.shape == shape + (9,)
    rows = x[..., :F].reshape(*shape, 12, 91)
    p = np.rint(rows[..., MON] * SCALE).astype(np.int32)
    # A living mon with a fraction of a percent remaining is not at zero.
    p[..., 8] = np.maximum(p[..., 8], rows[..., 10] > 0)
    p[p[..., 4] == 0] = 0
    for j, ids in enumerate((SP, IT, AB)):
        p[..., j] = ids[p[..., j]]
    f = np.rint(x[..., F:A-1] * FIELD).astype(np.int32)

    def slots(v, dims):
        a = v.reshape(*shape, *dims, 11)[..., [0, 3]].astype(np.int32)
        a[..., 0] = MV[a[..., 0]]
        a[a[..., 1] == 0] = 0
        return a

    pm = slots(rows[..., 47:], (12, 4))
    pm[p[..., 4] == 0] = 0
    return p, pm, f, slots(x[..., A:], (4,)), mask


def check_labels(mask, pi, act):
    if (not np.isfinite(pi).all() or (pi < 0).any() or pi[~mask].any()
            or not np.allclose(pi.sum(-1), 1, atol=1e-5)
            or not np.array_equal(pi.argmax(-1), act)):
        raise ValueError("teacher policy/mask mismatch")


def text(state):
    p, pm, f, am, mask = state
    def flags(keys, values):
        return " ".join(f"{k}:{v}" for k, v in zip(keys, values) if v)
    def slot(m):
        return moves[m[0]] if m[1] else "-"
    lines = [f"Turn {f[20]} left {f[21]} vs {f[22]} " +
             flags(T.WE + ["trick_room", "gravity", "forced", "trapped"], f[[0,1,2,3,18,19,23,24]]),
             "Us " + flags(T.SC, f[4:11]) + " Foe " + flags(T.SC, f[11:18])]
    for i, (r, ms) in enumerate(zip(p, pm)):
        if not r[4]:
            continue
        tag = ("Us" if r[5] else "Foe") + str(i)
        lines.append(" ".join(filter(None, [
            tag, "active" if r[6] else "", species[r[0]], f"L{r[9]}", f"{r[8]}%",
            "out" if r[7] else "", status[r[3]], f"count:{r[35]}" if r[35] else "",
            "@" + items[r[1]], abilities[r[2]], flags(T.BO, r[10:17]), flags(T.EF, r[17:35]),
            "/".join(map(slot, ms))])))
    lines.append("Move slots: " + "/".join(map(slot, am)))
    for a in np.flatnonzero(mask):
        choice = slot(am[a]) if a < 4 else f"switch Us{a-3} {species[p[a-3, 0]]}"
        lines.append(f"{LETTERS[a]} {choice}")
    return "\n".join(lines) + "\nBest:\n"
