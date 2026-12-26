"""netv2.Net in JAX (same weights, same outputs)."""
import os, numpy as np, jax, jax.numpy as jnp
import belief
K = belief.table(jnp.asarray) if os.path.exists(belief.FILE) else None
PI, PF, MI, MF, PR, FF = 6, 41, 3, 8, 91, 26; DT = jnp.bfloat16
ROLES = np.array([0, 1] + [2] * 5 + [3] + [4] * 5 + [5] * 4)
def load(path): z = np.load(path); return {k[2:]: jnp.asarray(z[k], jnp.float32) for k in z.files if k.startswith("p.")}
def lin(p, k, x, dt): return x @ p[k + ".weight"].T.astype(dt) + p[k + ".bias"].astype(dt)
def mlp(p, k, x, dt): return lin(p, k + ".2", jax.nn.gelu(lin(p, k + ".0", x, dt), approximate=False), dt)
def ln(p, k, x): y = x.astype(jnp.float32); m = y.mean(-1, keepdims=True); v = ((y - m) ** 2).mean(-1, keepdims=True); return ((y - m) / jnp.sqrt(v + 1e-5) * p[k + ".weight"] + p[k + ".bias"]).astype(x.dtype)
def forward(p, x, dt=DT, heads=4):
    """x [B, 1162] -> logits [B, 9], value [B]"""
    B = x.shape[0]; n = 12 * PR; q = x[:, :n].reshape(B, 12, PR); f = x[:, n:n + FF].astype(dt); am = x[:, n + FF:].reshape(B, 4, MI + MF); E = lambda k, i: p[k + ".weight"][i.astype(jnp.int32)].astype(dt)
    mv = lambda m: mlp(p, "mvf", jnp.concatenate([E("mv", m[..., 0]), E("ty", m[..., 1]), E("ca", m[..., 2]), m[..., 3:].astype(dt)], -1), dt)
    pm = q[..., PI + PF:].reshape(B, 12, 4, MI + MF); w = pm[..., 3:4].astype(dt); i = q[..., :PI]; s = q[..., PI:PI + PF].astype(dt)
    mon = mlp(p, "mon", jnp.concatenate([E("sp", i[..., 0]), E("it", i[..., 1]), E("ab", i[..., 2]), E("ty", i[..., 3]), E("ty", i[..., 4]), E("st", i[..., 5]), s, (mv(pm) * w).sum(2)], -1), dt)
    if "bel.weight" in p:   # guesses about the opponent
        voc, th = jax.lax.stop_gradient(belief.feats(jnp, K, x.astype(jnp.float32), lambda v: v.astype(jnp.int32), lambda v: v.max(-1), lambda v: jax.nn.softmax(v, -1)))
        g = jnp.concatenate([(p[k + ".weight"][i] * q[..., None]).sum(2) for k, (i, q) in zip(("mv", "it", "ab"), voc)], -1).astype(dt); mon = mon.at[:, 6:].add(lin(p, "bel", g, dt)) + lin(p, "thr", th.astype(dt), dt)
    h = jnp.concatenate([lin(p, "field", f, dt)[:, None], mon, lin(p, "mtok", mv(am), dt)], 1) + p["role.weight"].astype(dt)[ROLES][None]; d = h.shape[-1]
    ok = jnp.concatenate([jnp.ones((B, 1), bool), q[..., PI] != 0, am[..., 3] != 0], 1)[:, None, None, :]; L = 1 + max(int(k.split(".")[1]) for k in p if k.startswith("enc."))
    for l in range(L):
        k = f"enc.{l}."; y = ln(p, k + "norm1", h); r = y @ p[k + "self_attn.in_proj_weight"].T.astype(dt) + p[k + "self_attn.in_proj_bias"].astype(dt); Q, K_, V = (t.reshape(B, 17, heads, d // heads).transpose(0, 2, 1, 3) for t in jnp.split(r, 3, -1))
        a = (Q @ K_.transpose(0, 1, 3, 2)).astype(jnp.float32) / np.sqrt(d // heads); a = jax.nn.softmax(jnp.where(ok, a, -1e30), -1).astype(dt); h = h + lin(p, k + "self_attn.out_proj", (a @ V).transpose(0, 2, 1, 3).reshape(B, 17, d), dt)
        h = h + lin(p, k + "linear2", jax.nn.gelu(lin(p, k + "linear1", ln(p, k + "norm2", h), dt), approximate=False), dt)
    h = ln(p, "ln", h).astype(jnp.float32); F = jnp.float32; return jnp.concatenate([lin(p, "hm", h[:, 13:17], F), lin(p, "hs", h[:, 2:7], F)], 1)[..., 0], mlp(p, "hv", h[:, 0], F)[..., 0]