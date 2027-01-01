"""Look inside the saved text models. probe.py <out> <name=checkpoint|base|random> ...
1 reshuffled options  2 edited states (does the choice follow names or numbers?)  3 linear probes and letter readout per layer  4 plain questions."""
import json, os, re, sys
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer
import text_short as X
import visible as V
from models import Student, pad
from positions import split

G = Path(os.environ["KNOW_DATA"])
BASE = os.environ["KNOW_BASE"]
tok = AutoTokenizer.from_pretrained(BASE)
rng = np.random.default_rng(7)
_, _, te = split(G, 181000)
buckets = np.fromiter((json.loads(l)["g"] for l in (G / "text.jsonl").open()), np.int32)
# Probe training rows come from validation games, probe test rows from test games.
fit = rng.choice(np.flatnonzero((buckets >= 2400) & (buckets < 2500)), 6000, replace=False)
rows = np.sort(np.concatenate([fit, te]))
D = {k: np.array(np.load(G / f"{k}.npy", mmap_mode="r")[rows]) for k in ("x", "mask", "pi", "act", "z")}
is_test = np.isin(rows, te)
S = [X.text(x, m.astype(bool)) for x, m in zip(D["x"], D["mask"])]
T = np.flatnonzero(is_test)
foe = [re.search(r"\nFoe: (\S+)", s)[1] for s, _ in S]


@torch.no_grad()
def run(m, prompts, hidden=False, at=None):
    """-> letter scores; optionally residual stream at the last token and at token `at`, every layer."""
    order = np.argsort([len(p) for p in prompts])
    Z, H = np.zeros((len(prompts), 9), np.float32), [None] * len(prompts)
    for j in range(0, len(order), 64):
        ix = order[j:j+64]
        ids, end = pad(tok([prompts[i] for i in ix], add_special_tokens=False)["input_ids"])
        with torch.autocast("cuda", torch.bfloat16):
            o = m.q.model(input_ids=ids, use_cache=False, output_hidden_states=hidden)
        r = torch.arange(len(ix), device="cuda")
        W = m.q.lm_head.weight[m.letters]
        Z[ix] = (o.last_hidden_state[r, end].float() @ W.T).cpu().numpy()
        if hidden:
            a = torch.tensor([at[i] for i in ix], device="cuda")
            h = torch.stack([torch.stack([q[r, end], q[r, a]], 1) for q in o.hidden_states], 1).float().cpu()
            for k, i in enumerate(ix):
                H[i] = h[k]
    return Z, (torch.stack(H) if hidden else None)


def choose(m, items):
    """items: (state, [(action, text)]) -> chosen action per item, chosen letter"""
    Z, _ = run(m, [X.prompt(s, [t for _, t in o]) for s, o in items])
    k = np.array([z[:len(o)].argmax() for z, (_, o) in zip(Z, items)])
    return np.array([o[i][0] for i, (_, o) in zip(k, items)]), k


def behaviour(m):
    out, base = {}, [S[i] for i in T]
    act = D["act"][T]
    c0, k0 = choose(m, base)
    out["match, fixed order"] = (c0 == act).mean()
    perms, letters = [], []
    for _ in range(5):
        c, k = choose(m, [(s, [o[i] for i in rng.permutation(len(o))]) for s, o in base])
        perms.append(c); letters.append(k)
    P = np.array(perms)
    out["match, shuffled"] = (P == act).mean()
    out["same move across two shuffles"] = np.mean([(P[i] == P[j]).mean() for i in range(5) for j in range(i)])
    out["letter share, shuffled"] = np.round(np.bincount(np.concatenate(letters), minlength=9) / P.size, 3).tolist()
    # Control edit: turn number. Name edit: another foe name, everything else the same.
    turn = [(re.sub(r"^Turn (\d+)", lambda q: f"Turn {int(q[1])+1}", s), o) for s, o in base]
    out["choice changes: turn +1"] = (choose(m, turn)[0] != c0).mean()
    names = sorted(set(foe) - {"?"})
    swap = [(s.replace("\nFoe: " + foe[i], "\nFoe: " + names[rng.integers(len(names))], 1), o) for i, (s, o) in zip(T, base)]
    out["choice changes: foe renamed"] = (choose(m, swap)[0] != c0).mean()
    # Swap the damage numbers of the strongest and weakest attack, names stay.
    items, hi, lo, was = [], [], [], []
    for n, (s, o) in enumerate(base):
        d = {j: int(q[1]) for j, (a, t) in enumerate(o) if a < 4 and (q := re.search(r" (\d+)%$", t)) and int(q[1]) > 0}
        if len(d) < 2:
            continue
        h, l = max(d, key=d.get), min(d, key=d.get)
        if d[h] - d[l] < 20:
            continue
        o2 = list(o)
        for j, v in ((h, d[l]), (l, d[h])):
            o2[j] = (o[j][0], re.sub(r"\d+%$", f"{v}%", o[j][1]))
        items.append((s, o2)); hi.append(o[h][0]); lo.append(o[l][0]); was.append(c0[n])
    c = choose(m, items)[0]
    hi, lo, was = map(np.array, (hi, lo, was))
    sel = was == hi
    out["picked strongest attack"] = sel.mean()
    out["n swapped"] = int(sel.sum())
    out["after number swap: follows number / keeps name / other"] = [
        float((c[sel] == lo[sel]).mean()), float((c[sel] == hi[sel]).mean()),
        float(((c[sel] != lo[sel]) & (c[sel] != hi[sel])).mean())] if sel.any() else None
    return out


def ridge(h, y, tr, te, k):
    """One-vs-rest least squares; strength chosen on a fifth of the training rows. -> accuracy, balanced accuracy"""
    h, y = h.cuda(), torch.as_tensor(y).cuda()
    tr, te = torch.as_tensor(tr).cuda(), torch.as_tensor(te).cuda()
    cut = len(tr) * 4 // 5
    def go(a, b, lam):
        mu, sd = h[a].mean(0), h[a].std(0) + 1e-6
        A = (h[a] - mu) / sd
        Y = torch.nn.functional.one_hot(y[a], k).float()
        w = torch.linalg.solve(A.T @ A + lam * len(a) * torch.eye(A.shape[1], device="cuda"), A.T @ (Y - Y.mean(0)))
        return ((h[b] - mu) / sd @ w + Y.mean(0)).argmax(1)
    lam = max((1e-2, 1e-1, 1, 10), key=lambda q: (go(tr[:cut], tr[cut:], q) == y[tr[cut:]]).float().mean().item())
    p = go(tr, te, lam)
    ok = (p == y[te]).float()
    return ok.mean().item(), torch.stack([ok[y[te] == c].mean() for c in y[te].unique()]).mean().item()


def probes(m):
    prompts = [X.prompt(s, [t for _, t in o]) for s, o in S]
    at = []
    for p, f in zip(prompts, foe):
        end = p.index("\nFoe: ") + 6 + len(f) - 1
        off = tok(p, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        at.append(next(i for i, (a, b) in enumerate(off) if a <= end < b))
    Z, H = run(m, prompts, True, at)
    L = H.shape[1]
    tr = rng.permutation(np.flatnonzero(~is_test))
    kind = D["x"][:, 6*91+3].astype(int)  # foe's first type: never written in the text
    names = np.array(sorted(set(foe)))
    held = np.isin(foe, np.random.default_rng(1).permutation(names)[:len(names)//4])
    known = kind > 0
    tasks = {
        "foe type, Pokemon not seen by probe (at name)": (1, kind, tr[~held[tr] & known[tr]], T[held[T] & known[T]], 18),
        "foe type, shuffled labels": (1, rng.permutation(kind), tr[~held[tr]], T[held[T]], 18),
        "game won (at answer)": (0, (D["z"] > 0).astype(int), tr, T, 2),
        "teacher switches (at answer)": (0, (D["act"] >= 4).astype(int), tr, T, 2),
    }
    out = {}
    for name, (pos, y, a, b, k) in tasks.items():
        r = [ridge(H[:, l, pos], y, a, b, k) for l in range(0, L, 2)]
        common = np.bincount(y[a]).argmax()
        out[name] = dict(majority=round(float((y[b] == common).mean()), 3), n=len(b),
                         acc=[round(q[0], 3) for q in r], balanced=[round(q[1], 3) for q in r])
    # Which layer already holds the final choice?
    W = m.q.lm_head.weight[m.letters].float()
    n = np.array([len(S[i][1]) for i in T])
    legal = torch.arange(9)[None] < torch.as_tensor(n)[:, None]
    final = np.where(legal.numpy(), Z[T], -np.inf).argmax(1)
    lens = []
    with torch.no_grad():
        for l in range(0, L, 2):
            h = H[T, l, 0].cuda()
            z = ((h if l == L-1 else m.q.model.norm(h)) @ W.T).cpu().masked_fill(~legal, -1e9)
            lens.append(round(float((z.argmax(1).numpy() == final).mean()), 3))
    out["readout agrees with final choice, by layer"] = lens
    return out


@torch.no_grad()
def talk(m, ids):
    out = []
    for i in ids:
        s, o = S[i]
        body = s + "\nOptions:\n" + "\n".join(f"{X.L[j]} {t}" for j, (_, t) in enumerate(o))
        for q in ("Which option is best? Name it and explain why in two sentences.",
                  f"What type is {foe[i]}, and which attack types are strong against it?",
                  "Who is winning this battle, and why?"):
            text = tok.apply_chat_template([{"role": "user", "content": "This is a Pokemon battle (Generation 4).\n" + body + "\n\n" + q}],
                                           tokenize=False, add_generation_prompt=True, enable_thinking=False)
            x = tok(text, return_tensors="pt", add_special_tokens=False).to("cuda")
            with torch.autocast("cuda", torch.bfloat16):
                y = m.q.generate(**x, max_new_tokens=90, do_sample=False, pad_token_id=tok.eos_token_id)
            out.append(dict(state=body, teacher=next(t for a, t in o if a == D["act"][i]), question=q,
                            answer=tok.decode(y[0, x["input_ids"].shape[1]:], skip_special_tokens=True)))
    return out


if __name__ == "__main__":
    out = Path(sys.argv[1]); out.mkdir()
    sample = np.random.default_rng(3).choice(T, 4, replace=False)
    for spec in sys.argv[2:]:
        name, path = spec.split("=", 1)
        torch.manual_seed(0); rng = np.random.default_rng(7)  # same edits for every model
        m = Student("C" if path == "random" else "A", BASE, None, tok, restore=path != "base", full=True)
        if path not in ("base", "random"):
            ck = torch.load(path, map_location="cpu", weights_only=True)
            assert ck["full"] and ck["stage"] == "game"
            m.load_state_dict(ck["state"]); del ck
        m.cuda().eval()
        r = dict(behaviour=behaviour(m), probes=probes(m))
        if name.endswith("s0") or path == "base":
            r["talk"] = talk(m, sample)
        (out / f"{name}.json").write_text(json.dumps(r, indent=1, default=float))
        print("==", name); [print(k, v) for q in ("behaviour", "probes") for k, v in r[q].items()]
        del m; torch.cuda.empty_cache()
    print("PROBE_DONE")