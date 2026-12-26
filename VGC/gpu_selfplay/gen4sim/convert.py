"""Net weights between PyTorch and JAX. convert.py to <net.pt> <out.npz> [views.npz] | convert.py back <in.npz> <like.pt> <out.pt>"""
import sys, numpy as np, torch, netv2
if sys.argv[1] == "to":
    n = netv2.load(sys.argv[2]); o = {"p." + k: v.numpy() for k, v in n.state_dict().items()}
    if len(sys.argv) > 4:
        x = np.load(sys.argv[4])["X"][:512]
        with torch.no_grad(): a, v = n(torch.from_numpy(x))
        o |= {"x": x, "logits": a.numpy(), "value": v.numpy()}
    np.savez(sys.argv[3], **o); print("to", sys.argv[3], n.cfg)
else:
    n = netv2.load(sys.argv[3]); z = np.load(sys.argv[2]); n = netv2.Net(**n.cfg | {"bel": True}).eval() if "p.bel.weight" in z.files else n; n.load_state_dict({k[2:]: torch.from_numpy(z[k]) for k in z.files if k.startswith("p.")}); netv2.save(n, sys.argv[4]); print("back", sys.argv[4])