"""check_belief.py make <C.npz> <like.pt> <bc x.npy> <teams.npy> <dir> <obs_tables.json> <convert.py>: checks of the guesses, plus files for the JAX/PyTorch comparison"""
import sys, subprocess, numpy as np, torch, belief, netv2, tokens as T
C, LIKE, X, TEAMS, D = sys.argv[2:7]; rng = np.random.default_rng(0); xs = np.load(X, mmap_mode="r"); x = torch.from_numpy(np.stack([xs[i] for i in np.sort(rng.choice(len(xs), 6000, replace=False))]).astype(np.float32)); K = belief.table(torch.from_numpy)
F = lambda x: belief.feats(torch, K, x, lambda v: v.long(), lambda v: v.amax(-1), lambda v: v.softmax(-1))
voc, th = F(x); r = x[:, :1092].view(-1, 12, 91); known = (r[:, 6:, 47:].reshape(-1, 6, 4, 11)[..., 3] > .5).sum(-1); print("finite", all(torch.isfinite(q).all() for _, q in voc), bool(torch.isfinite(th).all()))
sp = r[:, 6:, 0].long(); has = sp > 0; print("species without a set table:", float((K["sidx"][sp][has] == 0).float().mean()))
for k in range(5): m = has & (known == k); print("revealed", k, "n", int(m.sum()), "expected unseen moves", round(float(voc[0][1].sum(-1)[m].mean()), 3), "(should be", 4 - k, ")") if m.any() else None
plain = ~torch.isin(r[:, 6, 1].long(), torch.tensor([T.item_id(i) for i in ("lifeorb", "choiceband", "choicespecs")])); m = (known[:, 0] == 4) & plain & (th[:, 6, 0] > 0); a, b = th[:, 6, 0][m], r[:, 6, 6 + 39][m]; print("all 4 moves known: our best-hit estimate vs net's own damage number, n", int(m.sum()), "mean abs diff", float((a - b).abs().mean()), "share within 0.02", float(((a - b).abs() < .02).float().mean()))
t = np.load(TEAMS).reshape(-1, 17); import json; O = json.load(open(sys.argv[7])); mid, spi = np.array(O["mv_id"]), np.array(O["sp_id"]); t = t[rng.choice(len(t), 4000, replace=False)]
for k in (0, 1, 2, 3):
    z = torch.zeros(len(t), 1162); z[:, 6 * 91] = torch.from_numpy(spi[t[:, 0]]).float(); z[:, 6 * 91 + 6] = 1; mv = np.array([rng.permutation(q) for q in mid[t[:, 9:13]]])
    for j in range(k): z[:, 6 * 91 + 47 + 11 * j] = torch.from_numpy(mv[:, j]).float()
    (v, q), *_ = F(z)[0]; tr = torch.from_numpy(mv[:, k:]); p = ((v[:, 0][:, None] == tr[..., None]) * q[:, 0][:, None]).sum(-1); g = q[:, 0]; hit = (v[:, 0][..., None] == tr[:, None]).any(-1).float(); ok = v[:, 0] > 0; print(f"{k} moves shown: chance given to the real unseen moves {float(p.mean()):.3f}; of guesses above 80%, right {float(hit[ok & (g > .8)].mean()):.3f}")
belief.grow(C, D + "/grown.npz"); z = dict(np.load(D + "/grown.npz")); y = x[:512]
subprocess.check_call([sys.executable, sys.argv[8], "back", C, LIKE, D + "/old.pt"]); subprocess.check_call([sys.executable, sys.argv[8], "back", D + "/grown.npz", LIKE, D + "/grown.pt"])
with torch.no_grad(): a, b = netv2.load(D + "/old.pt")(y), netv2.load(D + "/grown.pt")(y); print("grown net vs run C, max difference", float((a[0] - b[0]).abs().max()), float((a[1] - b[1]).abs().max()))
for k in ("bel", "thr"): z[f"p.{k}.weight"] = rng.normal(0, .2, z[f"p.{k}.weight"].shape).astype(np.float32); z[f"p.{k}.bias"] = rng.normal(0, .1, z[f"p.{k}.bias"].shape).astype(np.float32)
np.savez(D + "/rand.npz", **z); subprocess.check_call([sys.executable, sys.argv[8], "back", D + "/rand.npz", LIKE, D + "/rand.pt"])
with torch.no_grad(): a = netv2.load(D + "/rand.pt")(y); c = a[0] - b[0]; print("random new weights change scores by", float(c.abs().mean())); np.savez(D + "/rand_check.npz", **z, x=y.numpy(), logits=a[0].numpy(), value=a[1].numpy())
print("TEST_DONE")