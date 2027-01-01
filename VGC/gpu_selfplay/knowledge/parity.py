"""Is the compiled model the same model? Full precision is the reference. parity.py <base> <data> <A checkpoint>"""
import sys
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer
from models import Student, full_inputs
from positions import split

base, G = sys.argv[1], Path(sys.argv[2])
tok = AutoTokenizer.from_pretrained(base)
torch.backends.cuda.matmul.allow_tf32 = True
_, va, _ = split(G, 181000)
va = np.sort(va)
D = {k: np.array(np.load(G / f"{k}.npy", mmap_mode="r")[va]) for k in ("x", "mask", "pi", "z")}
fast = {"full_attention": None}


def run(m, bf16, grad_rows=0):
    Z, C = [], []
    for j in range(0, grad_rows or len(va), 32):
        s = slice(j, j+32)
        mask = D["mask"][s].astype(bool)
        x, _, order = full_inputs(D["x"][s], mask, tok)
        r = np.arange(len(mask))[:, None]
        ok = torch.from_numpy(mask[r, order] & (order >= 0)).cuda()
        pi = torch.from_numpy(np.where(order >= 0, D["pi"][s][r, order], 0)).cuda().float()
        with torch.set_grad_enabled(bool(grad_rows)), torch.autocast("cuda", torch.bfloat16, enabled=bf16):
            z, v = m(x)
            z = z.masked_fill(~ok, -1e9)
            ce = -(pi * z.log_softmax(-1)).sum(1)
            if grad_rows:
                (ce + .25*(v - torch.from_numpy(D["z"][s]).cuda().float()).square()).mean().backward()
        Z.append(z.detach().float().cpu())
        C.append(ce.detach().float().cpu())
    return torch.cat(Z), torch.cat(C)


for name, path in (("base", None), ("trained A", sys.argv[3])):
    m = Student("A", base, None, tok, full=True)
    if path:
        m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["state"])
    m.cuda().eval()
    ref = None
    for how, bf16, causal, comp in (("full precision", False, fast, False), ("round 1 path", True, None, False),
                                    ("flash", True, fast, False), ("flash + compiled", True, fast, True)):
        m.causal = causal
        for l in m.q.model.layers:
            l._compiled_call_impl = None
            if comp:
                l.compile(dynamic=True)
        z, c = run(m, bf16)
        m.zero_grad(set_to_none=True)
        run(m, bf16, 64)
        g = torch.cat([p.grad.flatten() for p in m.q.model.layers.parameters()]).cpu()
        if ref is None:
            ref = z, c, g
        ok = ref[0] > -1e8
        print(f"{name:10s} {how:17s} CE {c.mean():.5f}  mean|dCE| {(c-ref[1]).abs().mean():.4f}  max score gap {(z-ref[0])[ok].abs().max():.3f}  "
              f"same choice {(z.argmax(1) == ref[0].argmax(1)).float().mean():.4f}  gradient cosine {torch.nn.functional.cosine_similarity(g, ref[2], 0):.5f}  size ratio {g.norm()/ref[2].norm():.4f}", flush=True)
    del m, ref, g
    torch.cuda.empty_cache()
print("PARITY_DONE")