"""Fair small-net baselines: do move types, slot shuffling, or a shared per-option scorer explain Qwen's lead at 100 games?"""
import copy, sys
import numpy as np, torch, torch.nn as nn
from rl.obs import TYPES, encode
from rl.actions import N_MOVE_SLOTS, RejectionMixin, action_mask, move_slots, to_order
from poke_env.player import Player
VARIANTS = {"base": (0, 0, 0), "base+shuffle": (0, 1, 0), "base+types": (1, 0, 0), "base+types+shuffle": (1, 1, 0), "shared": (0, 0, 1), "shared+types": (1, 0, 1)}  # types, shuffle, shared
def mlp(i, o, h=128): return nn.Sequential(nn.Linear(i, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, o))
def split(o): return o[:, :64], o[:, 64:92].reshape(-1, 4, 7), o[:, 92:237].reshape(-1, 5, 29), o[:, 237:]
class Net(nn.Module):
    def __init__(self, types, shared):
        super().__init__(); self.types, self.shared = types, shared; k = 17 * types
        if shared: self.mv, self.sw = mlp(82 + 7 + k, 1), mlp(82 + 29, 1)
        else: self.net = mlp(255 + 4 * k, 9)
    def forward(self, o, t):
        a, m, s, f = split(o)
        if self.types: m = torch.cat([m, t], -1)
        if not self.shared: return self.net(torch.cat([a, m.flatten(1), s.flatten(1), f], -1))
        c = torch.cat([a, f], -1); e = lambda n: c[:, None].expand(-1, n, -1)
        return torch.cat([self.mv(torch.cat([e(4), m], -1)), self.sw(torch.cat([e(5), s], -1))], 1).squeeze(-1)
def masked(z, m): return z.masked_fill(~m, -1e9)
def shuffle(o, t, m, y):
    """Permute the 4 move slots and 5 switch slots of every example (inputs, mask and label together)."""
    n = len(o); pm, ps = torch.rand(n, 4).argsort(1), torch.rand(n, 5).argsort(1); a, mv, sw, f = split(o); r = torch.arange(n)[:, None]
    p = torch.cat([pm, ps + 4], 1); return torch.cat([a, mv[r, pm].flatten(1), sw[r, ps].flatten(1), f], 1), t[r, pm], m[r, p], (p == y[:, None]).int().argmax(1)
def type_rows(moves):
    out = np.zeros((4, 17), np.float32)
    for i, m in enumerate(moves[:4]):
        n = m if isinstance(m, str) or m is None else (m.type.name if m.type is not None else None)
        if n in TYPES: out[i, TYPES.index(n)] = 1
    return out
_C = {}
def load(path):
    if path not in _C: c = torch.load(path, weights_only=False); n = Net(*c["arch"]); n.load_state_dict(c["sd"]); _C[path] = n.eval()
    return _C[path]
class FairPlayer(RejectionMixin, Player):
    def __init__(self, *a, path, **k): super().__init__(*a, **k); self.net = load(path)
    def choose_move(self, b):
        mask = action_mask(b)
        for x in self.tracker.begin(b): mask[x] = False
        legal = action_mask(b); mv = [m if legal[i] else None for i, m in enumerate(move_slots(b))]
        with torch.no_grad(): z = self.net(torch.as_tensor(encode(b))[None], torch.as_tensor(type_rows(mv))[None])
        a = int(masked(z, torch.as_tensor(mask)[None]).argmax()); self.tracker.chosen(b, a); return to_order(b, a, self.tracker.banned(b.battle_tag))