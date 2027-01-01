"""Game imitation, fact-only LM warmup and four-way quiz. CUDA only."""
import argparse, json, math, time
from collections import Counter
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
import visible as V
from positions import positions
from models import TEXT, Student, full_inputs, inputs, pad


def game(m, tok, data, ix, rng=None, vw=.25):
    b = {k: x[ix] for k, x in data.items()}
    mask = b["mask"].astype(bool)
    V.check_labels(mask, b["pi"], b["act"])
    if m.full:
        x, n, order = full_inputs(b["x"], mask, tok, rng, m.view)
        # Labels follow the shown option order.
        rows = np.arange(len(ix))[:, None]
        mask, b["pi"] = mask[rows, order] & (order >= 0), np.where(order >= 0, b["pi"][rows, order], 0)
        b["act"] = (order == b["act"][:, None]).argmax(1)
    else:
        x, n = inputs(V.visible(b["x"], mask), tok)
    logits, value = m(x)
    logits = logits.masked_fill(~torch.from_numpy(mask).cuda(), -1e9)
    ce = -(torch.from_numpy(b["pi"]).cuda() * logits.log_softmax(-1)).sum(1)
    mse = (value - torch.from_numpy(b["z"]).cuda()).square()
    hit = logits.argmax(-1) == torch.from_numpy(b["act"]).cuda()
    return (ce + vw*mse).mean(), n, torch.stack([ce.sum(), mse.sum(), hit.sum()])


def facts(m, seqs, ix):
    ids, _ = pad([seqs[i] for i in ix], -100)
    # Each document is independent. No attention to right padding, no cross-fact context.
    h = m.q.model(input_ids=ids[:, :-1].clamp_min(0), use_cache=False).last_hidden_state
    y = ids[:, 1:]
    valid = y != -100
    logits = m.q.lm_head(h[valid])
    return F.cross_entropy(logits, y[valid]), sum(len(seqs[i]) for i in ix), None


def topic(q):
    head = q.split("\n")[0]
    if "Same-type bonus" in head:
        return "stab"
    if " into " in head:
        return "pair"
    return "chart" if "multiplier" in head or "by typing alone" in head else "move" if " move " in head else "species"


def common_answer(path, pairs):
    """Quiz score from answer frequencies alone, never reading the name. The real bar, not 0.25."""
    seen = Counter()
    for line in (path / "train.jsonl").read_text().splitlines():
        q = json.loads(line)
        if "\nAnswer:\n" in q:
            seen[topic(q), dict(o.split(" ", 1) for o in q.split("\n")[1:5])[q[-1]]] += 1
    right = Counter()
    for q, y in pairs:
        options = dict(o.split(" ", 1) for o in q.split("\n")[1:5])
        right[topic(q)] += max(options, key=lambda c: seen[topic(q), options[c]]) == y
    return right


@torch.no_grad()
def quiz(m, tok, path, bs):
    m.eval()
    pairs = [json.loads(line) for line in (path / "quiz.jsonl").read_text().splitlines()]
    hits = Counter()
    with torch.autocast("cuda", torch.bfloat16):
        for i in range(0, len(pairs), bs):
            qs, ans = zip(*pairs[i:i+bs])
            ids = tok(list(qs), add_special_tokens=False)["input_ids"]
            pred = m(pad(ids))[0][:, :4].argmax(-1).tolist()
            hits.update(topic(q) for q, j, y in zip(qs, pred, ans) if V.LETTERS[j] == y)
    n, base = Counter(topic(q) for q, _ in pairs), common_answer(path, pairs)
    print("quiz", hits.total()/len(pairs), "guess 0.25, common-answer", base.total()/len(pairs),
          {k: (hits[k]/n[k], base[k]/n[k]) for k in n})


@torch.no_grad()
def evaluate(m, tok, data, ix, bs):
    m.eval()
    with torch.autocast("cuda", torch.bfloat16):
        metrics = sum(game(m, tok, data, ix[j:j+bs])[2] for j in range(0, len(ix), bs))
    ce, mse, hit = (metrics / len(ix)).tolist()
    if not math.isfinite(ce + mse):
        raise ValueError("nonfinite evaluation")
    print("CE/MSE/match", ce, mse, hit)
    return ce


def grouped(order, size, bs, rng):
    """Batches of similar length: sort inside blocks of 50 batches, then shuffle each block's batches. A short last batch stays last."""
    for j in range(0, len(order), 50*bs):
        block = order[j:j+50*bs]
        block = block[np.argsort(size[block], kind="stable")]
        b = [block[i:i+bs] for i in range(0, len(block), bs)]
        tail = [b.pop()] if len(b[-1]) < bs else []
        yield from [b[i] for i in rng.permutation(len(b))] + tail


def main(a):
    assert torch.cuda.is_bf16_supported()
    assert a.batch % a.micro == 0 and a.lr > 0 and a.passes > 0 and a.max_steps >= 0
    a.out.mkdir()
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.mha.set_fastpath_enabled(False)
    rng = np.random.default_rng(a.seed)
    tok = AutoTokenizer.from_pretrained(a.base) if a.model in "ABC" else None
    is_fact = a.stage == "facts"
    if is_fact:
        assert a.model == "B" and not a.init
        lines = [json.loads(line) for line in (a.facts / "train.jsonl").read_text().splitlines()]
        seqs = [ids + [tok.eos_token_id] for ids in tok(lines, add_special_tokens=False)["input_ids"]]
        tr = np.arange(len(lines))
        print("facts", len(lines), "tokens incl EOS", sum(map(len, seqs)))
    else:
        assert (a.model == "B") == bool(a.init), "B game requires --init fact checkpoint"
        data, tr, va, te = positions(a)
    m = Student(a.model, a.base, a.teacher, tok, restore=bool(a.init), full=a.full, head=a.head, view=a.view)
    shuffle = None if a.fixed_order else np.random.default_rng(1 + 1000*a.seed)  # option order, training only
    if a.init:
        ck = torch.load(a.init, map_location="cpu", weights_only=True)
        assert ck["model"] == "B" and ck["stage"] == "facts"
        m.load_state_dict(ck["state"])
        del ck
    m.cuda()
    assert all(p.requires_grad and p.dtype == torch.float32 for p in m.parameters())
    print(a.model, a.stage, "params", sum(p.numel() for p in m.parameters()), "gpu", torch.cuda.get_device_name())
    if a.model in "AB" and not (a.timing and is_fact):
        quiz(m, tok, a.facts, a.micro)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=0., fused=True)
    steps = a.passes * math.ceil(len(tr)/a.batch)
    if a.max_steps or a.timing:
        steps = min(a.max_steps or 200, steps)
    print("steps", steps, "of", a.passes * math.ceil(len(tr)/a.batch))
    if a.fast:  # flash attention is always on; this adds compiled layers and length grouping
        assert a.model in "ABC" and a.full and not is_fact
        for layer in m.q.model.layers:
            layer.compile(dynamic=True)
        size = np.zeros(len(data["mask"]), np.int32)
        for i in tr:
            state, options = TEXT[a.view](data["x"][i], data["mask"][i].astype(bool))
            size[i] = len(state) + sum(len(t) + 3 for _, t in options)
        batches = (b for _ in range(a.passes) for b in grouped(rng.permutation(tr), size, a.batch, rng))
    else:
        batches = (order[j:j+a.batch] for _ in range(a.passes)
                   for order in [rng.permutation(tr)] for j in range(0, len(order), a.batch))
    best, best_path, hist, elapsed, seen, tokens = math.inf, None, [], 0., 0, 0
    torch.cuda.reset_peak_memory_stats()
    for s, ix in zip(range(1, steps+1), batches):
        m.train()
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = a.lr * min(1, s/a.warmup) * (.525 + .475*math.cos(math.pi*(s-1)/steps))
        start = time.perf_counter()
        total = 0.
        for j in range(0, len(ix), a.micro):
            part = ix[j:j+a.micro]
            with torch.autocast("cuda", torch.bfloat16):
                loss, n, parts = facts(m, seqs, part) if is_fact else game(m, tok, data, part, shuffle, a.value_weight)
            if a.grads and s in (1, 50, 200, 707, 1414, 2121):  # who drives the shared body?
                body = [p for q, p in m.named_parameters() if not q.startswith(("value", "policy"))]
                size = [torch.stack([g.norm() for g in torch.autograd.grad(x / len(part), body, retain_graph=True, allow_unused=True)
                                     if g is not None]).norm().item() for x in (parts[0], a.value_weight * parts[1])]
                print("grad norm step", s, "policy", size[0], "value", size[1])
            # Facts average over tokens, positions over rows: weight each piece to match the full batch.
            count = (lambda rows: sum(len(seqs[i])-1 for i in rows)) if is_fact else len
            scaled = loss * (count(part)/count(ix))
            scaled.backward()
            total += scaled.detach()
            tokens += n
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        torch.cuda.synchronize()
        if s == 10:  # warm-up steps are not timed
            elapsed, seen, tokens = 0., 0, 0
        if s > 10:
            elapsed += time.perf_counter() - start
            seen += len(ix)
        hist.append(total.item())
        if not math.isfinite(hist[-1]):
            raise ValueError("nonfinite training loss")
        if seen and (s == steps or s % 50 == 0):
            print("step", s, "mean loss last <=10", np.mean(hist[-10:]), "examples/s", seen/elapsed,
                  "tokens/example", tokens/seen, "peak GB", torch.cuda.max_memory_allocated()/1e9,
                  "projected seconds", elapsed/seen * len(tr))
        validate = not is_fact and (s == steps or (not a.timing and s % max(1, steps//8) == 0))
        if validate or (is_fact and s == steps):
            score = evaluate(m, tok, data, va, a.micro) if validate else hist[-1]
            if score < best and not a.no_save:
                best, old = score, best_path
                best_path = a.out / f"step-{s}.pt"
                torch.save(dict(model=a.model, stage=a.stage, full=a.full, head=a.head, view=a.view, state=m.state_dict()), best_path)
                if old:  # our own earlier checkpoint in this fresh folder
                    old.unlink()
                print("best", best_path)
        if s == a.stop_at:  # diagnostic: the opening part of a full-length schedule
            print("stopped at", s)
            return
    print("first/last window", np.mean(hist[:10]), np.mean(hist[-10:]), "seconds", elapsed)
    if not a.timing and not is_fact and not a.no_save:
        m.load_state_dict(torch.load(best_path, map_location="cpu", weights_only=True)["state"])
        print("test")
        evaluate(m, tok, data, te, a.micro)
    if a.model in "AB":
        quiz(m, tok, a.facts, a.micro)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=list("ABCDE"))
    p.add_argument("out", type=Path)
    for name in ("base", "teacher", "data", "facts", "init"):
        p.add_argument("--" + name, type=Path, required=name != "init")
    p.add_argument("--stage", choices=["game", "facts"], default="game")
    for name, default in [("batch", 32), ("micro", 8), ("passes", 1), ("size", 181000),
                          ("seed", 0), ("max-steps", 0)]:
        p.add_argument("--" + name, type=int, default=default)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--full", action="store_true", help="original recipe: inputs with damage hints")
    p.add_argument("--view", choices=list(TEXT), default="calc")
    p.add_argument("--fast", action="store_true", help="compiled layers and similar-length batches (text models)")
    p.add_argument("--head", action="store_true")
    p.add_argument("--fixed-order", action="store_true")
    p.add_argument("--grads", action="store_true")
    p.add_argument("--value-weight", type=float, default=.25)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--stop-at", type=int, default=0)
    p.add_argument("--timing", action="store_true")
    p.add_argument("--no-save", action="store_true")
    main(p.parse_args())
