"""Does the player use Pokemon knowledge or just read the numbers? probe2.py <out.json> <teacher net.npz> <name=kind:checkpoint|base> ...
Type swap, same-type bonus (STAB), immunity, hidden numbers, and how much ordinary language the game training broke."""
import json, os, re, sys
import numpy as np
import torch
import torch.nn.functional as F
import edits as E
import netv2
import text_short as X
from models import Student, teacher_config
from probe import BASE, D, T, choose, tok

x0, mask0, act0 = D["x"][T], D["mask"][T].astype(bool), D["act"][T]
rng = np.random.default_rng(11)
E.selfcheck(x0)
foes = sorted({E.SPECIES[int(E.split(x)[1][E.FOE, 0])] for x in x0 if E.split(x)[1][E.FOE, 0] > 0})
ours = sorted({E.SPECIES[int(E.split(x)[1][E.ME, 0])] for x in x0 if E.split(x)[1][E.ME, 0] > 0})
foes, ours = ([n for n in q if n in E.T.G4.pokedex and E.types_of(n)] for q in (foes, ours))


def attacks(x, mask):
    am = E.split(x)[3]
    return {a: float(am[a, 10]) for a in range(4) if mask[a] and am[a, 2] != 3 and am[a, 10] > 0}, am


# 1. Type swap: a new opponent for which a different attack is clearly best.
swap = []
for n, (x, m) in enumerate(zip(x0, mask0)):
    d, _ = attacks(x, m)
    if len(d) < 2 or E.split(x)[1][E.FOE, 0] < 1:
        continue
    old = max(d, key=d.get)
    team = {int(v) for v in E.split(x)[1][6:, 0]}
    for name in rng.permutation(foes)[:40]:
        if E.T.SP[name] in team:
            continue
        y = E.retype_foe(x, name)
        if y is None:
            break
        e = {a: float(E.split(y)[3][a, 10]) for a in d}
        new = max(e, key=e.get)
        if d[old] - d[new] >= .2 and e[new] - e[old] >= .2:
            swap.append((n, old, new, dict(before=x, name=E.rename(x, E.FOE, name),
                                           numbers=E.rename(y, E.FOE, E.SPECIES[int(E.split(x)[1][E.FOE, 0])]), both=y)))
            break

# 2. Same-type bonus: two attacks made exactly equal in damage; then our Pokemon is renamed so the bonus belongs to the other one.
stab = []
for n, (x, m) in enumerate(zip(x0, mask0)):
    d, am = attacks(x, m)
    pairs = [(i, j) for i in d for j in d if am[i, 9] > .5 > am[j, 9] and am[i, 1] != am[j, 1]]
    if not pairs:
        continue
    i, j = max(pairs, key=lambda q: min(d[q[0]], d[q[1]]))
    if min(d[i], d[j]) < .15:
        continue
    team = {int(v) for v in E.split(x)[1][:6, 0]}
    names = [k for k in ours if int(am[j, 1]) in E.types_of(k) and int(am[i, 1]) not in E.types_of(k) and E.T.SP[k] not in team]
    if not names:
        continue
    y, r, pm, a = E.split(x)
    a[i, 10] = a[j, 10] = max(d.values())
    stab.append((n, i, j, dict(own_name=y, other_name=E.retype_me(y, names[rng.integers(len(names))]))))

# 3. Immunity: the attack that does nothing gets the best attack's number, and the best attack gets 0%.
immune = []
for n, (x, m) in enumerate(zip(x0, mask0)):
    d, am = attacks(x, m)
    none = [a for a in range(4) if m[a] and am[a, 3] > .5 and am[a, 2] != 3 and am[a, 4] > 0 and am[a, 8] == 0]
    if d and none and max(d.values()) >= .2:
        i, j = none[0], max(d, key=d.get)
        y, _, _, a = E.split(x)
        a[i, 10], a[j, 10] = d[j], 0
        immune.append((n, i, j, dict(before=x, swapped=y)))
print("positions: type swap", len(swap), "stab", len(stab), "immunity", len(immune))


def text_player(m):
    return lambda items: choose(m, [X.text(x, k) for x, k in items])[0]


def vector_player(m):
    @torch.no_grad()
    def go(items):
        z = [m(torch.from_numpy(np.stack([x for x, _ in items[j:j+256]])).cuda())[0].float().cpu() for j in range(0, len(items), 256)]
        return np.where(np.stack([k for _, k in items]), torch.cat(z).numpy(), -np.inf).argmax(1)
    return go


def share(c, *targets):
    return [round(float((c == t).mean()), 3) for t in targets] + [round(float(np.all([c != t for t in targets], 0).mean()), 3)]


def tests(play, text):
    out = {}
    n, old, new = (np.array([s[k] for s in swap]) for k in range(3))
    pick = {k: play([(s[3][k], mask0[s[0]]) for s in swap]) for k in ("before", "name", "numbers", "both")}
    for k, c in pick.items():
        out[f"type swap, {k}: old best / new best / other"] = share(c, old, new)
    out["type swap, choices"] = {k: c.tolist() for k, c in pick.items()}
    i, j = (np.array([s[k] for s in stab]) for k in (1, 2))
    for k in ("own_name", "other_name"):
        out[f"equal damage, {k}: first / second / other"] = share(play([(s[3][k], mask0[s[0]]) for s in stab]), i, j)
    if text:  # the vector also states effectiveness, so this edit would contradict itself there
        i, j = (np.array([s[k] for s in immune]) for k in (1, 2))
        for k in ("before", "swapped"):
            out[f"immunity, {k}: useless attack / best attack / other"] = share(play([(s[3][k], mask0[s[0]]) for s in immune]), i, j)
    return out


def hidden(m):
    """Remove every damage number from our four moves (never seen in training): what is left is knowledge of the names."""
    def strip(x, k):
        s, o = X.text(x, k)
        return s, [(a, re.sub(r" \d+%\??$", "", t) if a < 4 else t) for a, t in o]
    out = {}
    rows = [(x, k, *attacks(x, k)) for x, k in zip(x0, mask0)]
    rows = [(x, k, d) for x, k, d, _ in rows if len(d) > 1 and np.diff(sorted(d.values())[-2:])[0] >= .2]
    for name, f in (("shown", X.text), ("hidden", strip)):
        c = choose(m, [f(x, k) for x, k, _ in rows])[0]
        hit = [(a == max(d, key=d.get), 1/len(d)) for a, (_, _, d) in zip(c, rows) if a in d]
        out[f"numbers {name}: strongest attack when attacking / chance / n"] = [round(float(np.mean(q)), 3) for q in zip(*hit)] + [len(hit)] if hit else None
        c = choose(m, [f(s[3]["before"], mask0[s[0]]) for s in immune])[0]
        out[f"numbers {name}: picks useless attack"] = share(c, np.array([s[1] for s in immune]))[0]
    return out


PLAIN = ["The museum opens at nine in the morning and closes at five, except on Mondays, when it stays shut all day.",
         "Water boils at a lower temperature on a high mountain because the air pressure there is lower.",
         "She put the letter back in the drawer, locked it, and went downstairs to make a cup of tea.",
         "To save money, the city replaced its old street lights with lamps that use far less electricity.",
         "Bees collect nectar from flowers and carry it back to the hive, where it is slowly turned into honey.",
         "If the train is late again tomorrow, we should think about driving to the office together instead."]


@torch.no_grad()
def language(m):
    total = [0., 0]
    for s in PLAIN:
        ids = tok(s, return_tensors="pt", add_special_tokens=False)["input_ids"].cuda()
        with torch.autocast("cuda", torch.bfloat16):
            z = m.q(input_ids=ids, use_cache=False).logits[0, :-1].float()
        total[0] += F.cross_entropy(z, ids[0, 1:], reduction="sum").item()
        total[1] += ids.shape[1] - 1
    return round(total[0] / total[1], 3)


if __name__ == "__main__":
    res = {"n": dict(type_swap=len(swap), stab=len(stab), immunity=len(immune))}
    d, ff, layers, heads = teacher_config(sys.argv[2])
    net = netv2.Net(d=d, layers=layers, heads=heads, ff=ff)
    with np.load(sys.argv[2]) as z:
        net.load_state_dict({k[2:]: torch.from_numpy(z[k]).float() for k in z.files if k.startswith("p.")})
    net.cuda().eval()
    print("teacher repeats its own saved choice", (vector_player(net)(list(zip(x0, mask0))) == act0).mean())
    res["teacher"] = tests(vector_player(net), False)
    # Same edit the whole way through: what does the teacher itself do after it?
    right = np.array(res["teacher"]["type swap, choices"]["both"])
    for spec in sys.argv[3:]:
        name, path = spec.split("=", 1)
        kind, path = path.split(":", 1)
        torch.manual_seed(0)
        words = kind in "ABC"
        m = Student(kind, BASE, None if words else os.environ["KNOW_TEACHER"], tok if words else None, restore=path != "base", full=True)
        if path != "base":
            ck = torch.load(path, map_location="cpu", weights_only=True)
            assert ck["full"] and ck["stage"] == "game" and ck["model"] == kind
            m.load_state_dict(ck["state"])
            del ck
        m.cuda().eval()
        if kind in "ABC":
            r = tests(text_player(m), True) | hidden(m) | {"ordinary English loss (lower is better)": language(m)}
        else:
            r = tests(vector_player(lambda x, m=m: m((x,))), False)
        r["agrees with teacher after full type swap"] = round(float((np.array(r["type swap, choices"]["both"]) == right).mean()), 3)
        res[name] = r
        print("==", name)
        for k, v in r.items():
            if k != "type swap, choices":
                print(k, v)
        del m
        torch.cuda.empty_cache()
    print("== teacher")
    for k, v in res["teacher"].items():
        if k != "type swap, choices":
            print(k, v)
    with open(sys.argv[1], "x") as f:
        json.dump(res, f)
    print("PROBE2_DONE")