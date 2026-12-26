"""Token transformer: 1 field token + 12 Pokemon tokens + our 4 move tokens. Move and switch scores are read straight off the tokens, so slot position cannot matter."""
import torch, torch.nn as nn, numpy as np
from poke_env.player import Player
import tokens as T, belief
from rl.actions import RejectionMixin, action_mask, to_order
class Net(nn.Module):
    def __init__(self, d=128, layers=3, heads=4, ff=256, bel=False):
        super().__init__(); self.cfg = dict(d=d, layers=layers, heads=heads, ff=ff) | ({"bel": True} if bel else {}); E = nn.Embedding
        if bel: self.bel, self.thr = nn.Linear(48 + 24 + 24, d), nn.Linear(2, d); self.K = belief.table(torch.from_numpy)
        self.sp, self.it, self.ab, self.mv, self.ty, self.ca, self.st = E(T.N_SP, 48), E(T.N_IT, 24), E(T.N_AB, 24), E(T.N_MV, 48), E(18, 16), E(4, 4), E(8, 8)
        self.mvf = nn.Sequential(nn.Linear(48 + 16 + 4 + T.MF, 64), nn.GELU(), nn.Linear(64, 64)); self.mon = nn.Sequential(nn.Linear(48 + 24 + 24 + 32 + 8 + T.PF + 64, d), nn.GELU(), nn.Linear(d, d))
        self.field, self.mtok, self.role = nn.Linear(T.FF, d), nn.Linear(64, d), E(6, d)
        self.enc = nn.ModuleList([nn.TransformerEncoderLayer(d, heads, ff, 0.0, "gelu", batch_first=True, norm_first=True) for _ in range(layers)])
        self.ln, self.hm, self.hs, self.hv = nn.LayerNorm(d), nn.Linear(d, 1), nn.Linear(d, 1), nn.Sequential(nn.Linear(d, 64), nn.GELU(), nn.Linear(64, 1))
        self.register_buffer("roles", torch.tensor([0, 1] + [2] * 5 + [3] + [4] * 5 + [5] * 4), persistent=False)
        for e in (self.sp, self.it, self.ab, self.mv, self.ty, self.ca, self.st, self.role): nn.init.normal_(e.weight, std=0.1)
    def moves(self, m): i = m[..., :3].long(); return self.mvf(torch.cat([self.mv(i[..., 0]), self.ty(i[..., 1]), self.ca(i[..., 2]), m[..., 3:]], -1))
    def forward(self, x):
        x = x.float(); B = len(x); n = 12 * T.PR; p = x[:, :n].view(B, 12, T.PR); f = x[:, n:n + T.FF]; am = x[:, n + T.FF:].view(B, 4, T.MI + T.MF)
        i = p[..., :T.PI].long(); s = p[..., T.PI:T.PI + T.PF]; pm = p[..., T.PI + T.PF:].reshape(B, 12, 4, T.MI + T.MF); w = pm[..., 3:4]
        mon = self.mon(torch.cat([self.sp(i[..., 0]), self.it(i[..., 1]), self.ab(i[..., 2]), self.ty(i[..., 3]), self.ty(i[..., 4]), self.st(i[..., 5]), s, (self.moves(pm) * w).sum(2)], -1))
        if "bel" in self.cfg:
            K = self.K = {k: v.to(x.device) for k, v in self.K.items()}; voc, th = belief.feats(torch, K, x, lambda v: v.long(), lambda v: v.amax(-1), lambda v: v.softmax(-1))
            g = torch.cat([(e(i.long()) * q[..., None]).sum(2) for e, (i, q) in zip((self.mv, self.it, self.ab), voc)], -1); mon = mon + torch.cat([torch.zeros_like(mon[:, :6]), self.bel(g)], 1) + self.thr(th.float())
        h = torch.cat([self.field(f)[:, None], mon, self.mtok(self.moves(am))], 1) + self.role(self.roles)[None]
        pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=x.device), p[..., T.PI] == 0, am[..., 3] == 0], 1)
        for l in self.enc: h = l(h, src_key_padding_mask=pad)
        h = self.ln(h); return torch.cat([self.hm(h[:, 13:17]), self.hs(h[:, 2:7])], 1).squeeze(-1), self.hv(h[:, 0]).squeeze(-1)
def masked(z, m): return z.masked_fill(~m, -1e9)
def save(net, path): torch.save({"cfg": net.cfg, "sd": {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, "obs": T.OBS_VERSION}, path)
def load(path):
    c = torch.load(path, map_location="cpu", weights_only=False); assert c["obs"] == T.OBS_VERSION; n = Net(**c["cfg"]); n.load_state_dict(c["sd"]); return n.eval()
_C = {}
class TokPlayer(RejectionMixin, Player):
    sample = False
    def __init__(self, *a, path=None, **k):
        super().__init__(*a, **k)
        if path is not None:
            if path not in _C: _C[path] = load(path)
            self.net = _C[path]
    def choose_move(self, b):
        mask = action_mask(b)
        for x in self.tracker.begin(b): mask[x] = False
        with torch.no_grad(): z = masked(self.net(torch.from_numpy(T.encode(b))[None])[0], torch.from_numpy(mask)[None])[0]
        a = int(torch.multinomial(z.softmax(-1), 1)) if self.sample else int(z.argmax()); self.tracker.chosen(b, a); return to_order(b, a, self.tracker.banned(b.battle_tag))