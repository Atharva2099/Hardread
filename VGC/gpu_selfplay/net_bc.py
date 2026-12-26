"""Net imitation of Foul Play. net_bc.py <data> <out> <name:games:d:layers:epochs> ..."""
import sys, time, numpy as np, torch, torch.nn.functional as F
import netv2
D, OUT = sys.argv[1:3]; A = {k: np.load(f"{D}/{k}.npy") for k in ("x", "mask", "act", "pi", "z", "forced", "game")}; G = A["game"]; top = G.max() + 1; nv = 100
C = lambda k, t=None: torch.as_tensor(A[k]).cuda() if t is None else torch.as_tensor(A[k]).to(t).cuda()
X, M, Y, P, Z = C("x"), C("mask"), C("act").long(), C("pi"), C("z", torch.float32); val = torch.as_tensor(np.flatnonzero((G >= top - 2 * nv) & (G < top - nv))).cuda(); te = torch.as_tensor(np.flatnonzero(G >= top - nv)).cuda(); torch.manual_seed(0)
fr = ~C("forced")
def ev(n, ix):
    n.eval(); o = [(lambda r: (netv2.masked(r[0], M[b]), r[1]))(n(X[b])) for b in ix.split(4096)]; z, v = torch.cat([a for a, _ in o]), torch.cat([b for _, b in o]); k = fr[ix]; a = z.argmax(1)
    ce = -(P[ix] * z.log_softmax(-1).clamp(min=-30)).sum(1).mean().item(); return dict(ce=round(ce, 4), match=round((a == Y[ix])[k].float().mean().item(), 4), top=round((a == P[ix].argmax(1))[k].float().mean().item(), 4), switch=round((a[k] >= 4).float().mean().item(), 3), vcorr=round(torch.corrcoef(torch.stack([v, Z[ix]]))[0, 1].item(), 3))
for spec in sys.argv[3:]:
    name, g, d, L, ep = spec.split(":"); g, d, L, ep = int(g), int(d), int(L), int(ep); tr = torch.as_tensor(np.flatnonzero(G < min(g, top - 2 * nv))).cuda(); n = netv2.Net(d=d, layers=L, ff=2 * d).cuda()
    bs = 1024 if len(tr) > 200000 else 256; steps = ep * (len(tr) // bs); opt = torch.optim.AdamW(n.parameters(), 1e-3, weight_decay=0.02); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps + 1, pct_start=0.05); best = (9e9, None, 0); t0 = time.time(); s = 0
    print("==", name, "examples", len(tr), "params", sum(p.numel() for p in n.parameters()), "steps", steps, flush=True)
    for e in range(ep):
        n.train()
        for b in tr[torch.randperm(len(tr), device="cuda")].split(bs):
            if len(b) < bs or s >= steps: continue
            with torch.autocast("cuda", dtype=torch.bfloat16): z, v = n(X[b])
            loss = -(P[b] * netv2.masked(z.float(), M[b]).log_softmax(-1).clamp(min=-30)).sum(1).mean() + 0.25 * F.mse_loss(v.float(), Z[b]); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(n.parameters(), 1.0); opt.step(); sch.step(); s += 1
        with torch.no_grad(): r = ev(n, val)
        if r["ce"] < best[0]: best = (r["ce"], e, s); netv2.save(n, f"{OUT}/{name}.pt")
        if e % max(1, ep // 6) == 0 or e == ep - 1: print(name, "epoch", e + 1, r, f"{time.time()-t0:.0f}s", flush=True)
    m = netv2.load(f"{OUT}/{name}.pt").cuda()
    with torch.no_grad(): print("BC", name, "best epoch", best[1] + 1, "step", best[2], "TEST", ev(m, te), flush=True)
x = X[:1].cpu(); m = m.cpu(); torch.set_num_threads(1)
with torch.no_grad():
    for _ in range(20): m(x)
    t = time.time(); [m(x) for _ in range(200)]; print("cpu ms/decision", round((time.time() - t) * 5, 2))