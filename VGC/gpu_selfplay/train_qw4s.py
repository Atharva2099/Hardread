"""Faster Qwen imitation of Foul Play on the short text (plain copying of search ratings + win-chance head).
train_qw4s.py <data> <out> <name> <base model> <g0> <g1> <v0> <v1> <t1> <lr> [max steps]"""
import json, os, random, sys, time
import numpy as np, torch, torch.nn as nn
import text_short as X
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer
ROOT = os.environ["HR_ROOT"]; D, OUT, NAME, BASE = sys.argv[1:5]; g0, g1, v0, v1, t1 = map(int, sys.argv[5:10]); LR = float(sys.argv[10]); CAP = int(sys.argv[11]) if len(sys.argv) > 11 else None; SEED = int(os.environ["HR_SEED"]); T0 = time.time(); log = lambda *a: print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)
A = {k: np.load(f"{D}/{k}.npy", mmap_mode="r" if k == "x" else None) for k in ("x", "mask", "pi", "z", "forced", "act")}; R = []
for l in open(D + "/text.jsonl"):   # same rows, same validation and test positions as train_qw3
    i, g = json.loads(l[:l.index(', "state"')] + "}").values()
    if g0 <= g < g1 or v0 <= g < t1: R.append(dict(i=i, g=g, f=bool(A["forced"][i])))
TR = [r for r in R if g0 <= r["g"] < g1]; VA = [r for r in R if v0 <= r["g"] < v1 and not r["f"]]; TE = [r for r in R if v1 <= r["g"] < t1 and not r["f"]]; random.Random(0).shuffle(VA); VA = VA[:800]; TE = random.Random(1).sample(TE, min(3000, len(TE)))
tok = AutoTokenizer.from_pretrained(f"{ROOT}/models/{BASE}"); LID = torch.tensor([tok.encode(c, add_special_tokens=False)[0] for c in X.L]).cuda(); torch.manual_seed(SEED); torch.backends.cuda.matmul.allow_tf32 = True
def fill(rs, seed=None):
    g = random.Random(seed); P = []
    for r in rs:
        i = r["i"]; s, o = X.text(A["x"][i], A["mask"][i])
        if seed is not None: g.shuffle(o)
        a = [k for k, _ in o]; r.update(a=a, pi=A["pi"][i][a], z=float(A["z"][i]), y=int(A["act"][i])); P.append(X.prompt(s, [t for _, t in o]))
    for j in range(0, len(rs), 20000):   # in pieces, stored compactly, so millions of rows fit in memory
        for r, t in zip(rs[j:j + 20000], tok(P[j:j + 20000], add_special_tokens=False)["input_ids"]): r["t"] = np.array(t, np.int32)
    return P
def build(rs, seed=None): rs = [dict(r) for r in rs]; fill(rs, seed); return rs
s0 = [build([r])[0] for r in TR[:0]]; show = [dict(r) for r in TR[200:203]]; [print("=== SAMPLE\n" + p, flush=True) for p in fill(show)]
TR, V, E, ES = build(TR, 1 + 1000 * SEED), build(VA), build(TE), build(TE, 5); log("text ready", len(TR), "tokens mean", round(np.mean([len(r["t"]) for r in TR]), 1), "max", max(len(r["t"]) for r in TR))
m = AutoModelForCausalLM.from_pretrained(f"{ROOT}/models/{BASE}", dtype=torch.bfloat16, attn_implementation="sdpa").cuda(); H = nn.Sequential(nn.Linear(m.config.hidden_size, 128), nn.GELU(), nn.Linear(128, 1)).cuda()
m = get_peft_model(m, LoraConfig(r=32, lora_alpha=32, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], task_type="CAUSAL_LM"))
for p in m.parameters():
    if p.requires_grad: p.data = p.data.float()
W = [p for p in m.parameters() if p.requires_grad]; core = m.get_base_model()
def fwd(rs):
    n = max(len(r["t"]) for r in rs); x = torch.from_numpy(np.stack([np.pad(r["t"], (0, n - len(r["t"]))) for r in rs]).astype(np.int64)).pin_memory().cuda(non_blocking=True)
    with torch.autocast("cuda", dtype=torch.bfloat16): h = core.model(input_ids=x, use_cache=False).last_hidden_state
    h = h[torch.arange(len(rs)), torch.tensor([len(r["t"]) - 1 for r in rs]).cuda()].float(); z = h @ core.lm_head.weight[LID].float().T; k = torch.tensor([len(r["a"]) for r in rs]).cuda()
    return z.masked_fill(torch.arange(9).cuda()[None] >= k[:, None], -1e9), H(h / h.norm(dim=-1, keepdim=True) * 50).squeeze(-1)
@torch.no_grad()
def ev(rs):
    m.eval(); o = [None] * len(rs); ix = sorted(range(len(rs)), key=lambda i: len(rs[i]["t"]))
    for j in range(0, len(ix), 64):
        b = [rs[i] for i in ix[j:j + 64]]; z, v = fwd(b); lp, v = z.log_softmax(-1).cpu().numpy(), v.cpu().numpy()
        for i, r, q, w in zip(ix[j:j + 64], b, lp, v): n = len(r["a"]); c = r["a"][int(q[:n].argmax())]; o[i] = (c == r["y"], c >= 4, -float((r["pi"] * q[:n]).sum()), w)
    hit, sw, ce, vs = map(np.array, zip(*o)); z = np.array([r["z"] for r in rs]); return dict(ce=round(float(ce.mean()), 4), match=round(float(hit.mean()), 4), switch=round(float(sw.mean()), 3), vcorr=round(float(np.corrcoef(vs, z)[0, 1]), 3))
BS = 32; log("TRAIN SEED", SEED); rng = random.Random(1 + 1000 * SEED); rng.shuffle(TR); B = []
for j in range(0, len(TR), BS * 50): c = sorted(TR[j:j + BS * 50], key=lambda r: len(r["t"])); B += [c[k:k + BS] for k in range(0, len(c) - BS + 1, BS)]   # similar lengths together
rng.shuffle(B); B = B[:CAP]; total = len(B); every = max(1, total // 8); opt = torch.optim.AdamW([{"params": W, "lr": LR}, {"params": H.parameters(), "lr": 5 * LR}], weight_decay=0.0, fused=True); base = [q["lr"] for q in opt.param_groups]; best, hist = 9e9, []; P = f"{ROOT}/models/{NAME}"
log(NAME, BASE, "train", len(TR), "val", len(V), "test", len(E), "steps", total, "before", ev(V)); t = time.time(); m.train()
for s, b in enumerate(B):
    c = min(1, (s + 1) / 50) * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * s / total)))
    for q, l in zip(opt.param_groups, base): q["lr"] = l * c
    z, v = fwd(b); tg = np.zeros((len(b), 9), np.float32)
    for k, r in enumerate(b): tg[k, :len(r["a"])] = r["pi"]
    Z = torch.tensor([r["z"] for r in b]).cuda(); pl = -(torch.from_numpy(tg).cuda() * z.log_softmax(-1).clamp(min=-30)).sum(1).mean(); (pl + 0.25 * ((v - Z) ** 2).mean()).backward(); hist.append(pl.detach())
    torch.nn.utils.clip_grad_norm_(W + list(H.parameters()), 1.0); opt.step(); opt.zero_grad(set_to_none=True)
    if s in (10, 60): torch.cuda.synchronize(); (log("SPEED train", round(50 * BS / (time.time() - t), 1), "ex/s; peak GB", round(torch.cuda.max_memory_allocated() / 1e9, 1)) if s == 60 else None); t = time.time()
    if (s + 1) % every == 0 or s + 1 == total:
        e = ev(V); m.train(); log("step", s + 1, "loss", round(torch.stack(hist[-every:]).mean().item(), 4), e)
        if e["ce"] < best: best = e["ce"]; m.save_pretrained(P); torch.save(H.state_dict(), P + "/value.pt")
set_peft_model_state_dict(m, load_file(P + "/adapter_model.safetensors")); H.load_state_dict(torch.load(P + "/value.pt")); log("QWEN4", NAME, "TEST", ev(E), "shuffled", ev(ES)); m = m.merge_and_unload(); core = m; m.eval()
with torch.no_grad():
    for n in (64, 256): b = sorted(E, key=lambda r: len(r["t"]))[1000:1000 + n]; fwd(b); torch.cuda.synchronize(); t = time.time(); [fwd(b) for _ in range(5)]; torch.cuda.synchronize(); log("SPEED play, batch", n, round(5 * n / (time.time() - t), 1), "decisions/s")
log("QWEN_DONE")