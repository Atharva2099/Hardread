"""Shared state front end. No teacher weights, belief features or type embeddings."""
import numpy as np
import torch
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM
import netv2
import screen
import text_short
import visible as V


def teacher_config(path):
    with np.load(path) as z:
        d = z["p.role.weight"].shape[1]
        ff = z["p.enc.0.linear1.weight"].shape[0]
        layers = sum(k.endswith(".linear1.weight") for k in z.files)
        assert "p.bel.weight" not in z and (d, ff, layers) == (192, 384, 4)
    return d, ff, layers, 4  # heads is a forward() argument in gen4sim/jnet.py


def mlp(a, b, c):
    return nn.Sequential(nn.Linear(a, b), nn.GELU(), nn.Linear(b, c))


class State(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.names = nn.ModuleList(nn.Embedding(len(words), dim) for words, dim in zip(
            (V.species, V.items, V.abilities, V.status), (48, 24, 24, 8)))
        self.mv = nn.Embedding(len(V.moves), 48)
        self.mvf = mlp(49, 64, 64)
        self.mon = mlp(104 + 32 + 4*64, d, d)
        self.field = nn.Linear(25 + 9, d)
        self.mtok = nn.Linear(64, d)
        self.position = nn.Embedding(17, d)
        for e in [*self.names, self.mv, self.position]:
            nn.init.normal_(e.weight, std=0.1)
        self.register_buffer("scale", torch.tensor(V.SCALE[4:], dtype=torch.float))
        self.register_buffer("field_scale", torch.tensor(V.FIELD, dtype=torch.float))

    def move(self, m):
        return self.mvf(torch.cat([self.mv(m[..., 0]), m[..., 1:].float()], -1))

    def forward(self, p, pm, f, am, mask):
        ids = [e(p[..., i]) for i, e in enumerate(self.names)]
        mon = self.mon(torch.cat(ids + [p[..., 4:] / self.scale, self.move(pm).flatten(2)], -1))
        field = self.field(torch.cat([f / self.field_scale, mask.float()], -1))
        return torch.cat([field[:, None], mon, self.mtok(self.move(am))], 1) + self.position.weight


class FullState(nn.Module):
    """The net's own front end on its full input vector (netv2.Net.forward up to the encoder)."""
    def __init__(self, d):
        super().__init__()
        self.net = netv2.Net(d=d, layers=0)
        del self.net.enc, self.net.ln, self.net.hm, self.net.hs, self.net.hv

    def forward(self, x):
        n, T = self.net, V.T
        p, f, am = x[:, :V.F].view(-1, 12, T.PR), x[:, V.F:V.A], x[:, V.A:].view(-1, 4, 11)
        i, s = p[..., :T.PI].long(), p[..., T.PI:T.PI+T.PF]
        pm = p[..., T.PI+T.PF:].reshape(-1, 12, 4, 11)
        mon = n.mon(torch.cat([n.sp(i[..., 0]), n.it(i[..., 1]), n.ab(i[..., 2]), n.ty(i[..., 3]), n.ty(i[..., 4]),
                               n.st(i[..., 5]), s, (n.moves(pm) * pm[..., 3:4]).sum(2)], -1))
        return torch.cat([n.field(f)[:, None], mon, n.mtok(n.moves(am))], 1) + n.role(n.roles)[None]


class Student(nn.Module):
    """full=True is the original recipe: text_short with damage hints, or the net's full input vector."""
    def __init__(self, kind, base, teacher, tok, restore=False, full=False, head=False, view="calc"):
        super().__init__()
        assert view == "calc" or full
        self.view = view
        self.kind, self.full, self.head = kind, full, head  # head: own 9-way output layer instead of the tied letter embeddings
        if kind in "DE":
            d, ff, layers, heads = teacher_config(teacher)
            if kind == "E" and full:
                self.net = netv2.Net(d=d, layers=layers, heads=heads, ff=ff)
                return
            self.state = FullState(d) if full else State(d)
        if kind == "E":
            self.enc = nn.ModuleList(nn.TransformerEncoderLayer(d, heads, ff, 0., "gelu",
                                     batch_first=True, norm_first=True) for _ in range(layers))
            self.norm = nn.LayerNorm(d)
            self.hm, self.hs = nn.Linear(d, 1), nn.Linear(d, 1)
            self.value = mlp(d, 64, 1)
            return
        if kind in "AB" and not restore:
            self.q = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32, attn_implementation="sdpa")
        else:
            cfg = AutoConfig.from_pretrained(base)
            cfg.torch_dtype = torch.float32
            self.q = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32, attn_implementation="sdpa")
        self.q.float()
        width = self.q.config.hidden_size
        assert set(self.q.config.layer_types) == {"full_attention"}
        self.causal = {"full_attention": None}
        assert self.q.lm_head.weight is self.q.model.embed_tokens.weight
        if kind == "D":
            # No unused vocabulary table; read out after the entire causal prefix.
            self.q = self.q.model
            self.q.embed_tokens = None
            self.project = nn.Sequential(nn.Linear(d, width), nn.LayerNorm(width))
            self.policy = nn.Linear(width, 9)
        else:
            ids = [tok.encode(c, add_special_tokens=False) for c in V.LETTERS]
            assert all(len(i) == 1 for i in ids)
            for prefix in ("Answer:\n", "Best:\n"):
                assert all(tok.encode(prefix+c, add_special_tokens=False) ==
                           tok.encode(prefix, add_special_tokens=False) + i for c, i in zip(V.LETTERS, ids))
            self.register_buffer("letters", torch.tensor(ids).flatten())
            if head:
                self.policy = nn.Linear(width, 9)
        self.value = mlp(width, 128, 1)

    def last(self, ids, ends):
        # Ready-made "no mask" = plain causal attention. Left alone, transformers builds a mask that blocks flash attention.
        h = self.q.model(input_ids=ids, attention_mask=self.causal, use_cache=False).last_hidden_state
        return h[torch.arange(len(ids), device=ids.device), ends].float()

    def forward(self, batch):
        if self.kind == "E" and self.full:
            with torch.autocast(batch[0].device.type, enabled=False):
                return self.net(*batch)
        if self.kind in "ABC":
            h = self.last(*batch)
            with torch.autocast(h.device.type, enabled=False):  # bf16 scores can tie
                logits = self.policy(h) if self.head else nn.functional.linear(h, self.q.lm_head.weight[self.letters])
                return logits, self.value(nn.functional.normalize(h) * 50).squeeze(-1)
        else:
            x = self.state(*batch)
            if self.kind == "E":
                pad = torch.cat([torch.zeros_like(batch[-1][:, :1]), batch[0][..., 4] == 0,
                                 batch[3][..., 1] == 0], 1)
                for layer in self.enc:
                    x = layer(x, src_key_padding_mask=pad)
                with torch.autocast(x.device.type, enabled=False):
                    x = self.norm(x.float())
                    logits = torch.cat([self.hm(x[:, 13:]), self.hs(x[:, 2:7])], 1)
                    return logits.squeeze(-1), self.value(x[:, 0]).squeeze(-1)
            h = self.q(inputs_embeds=self.project(x), attention_mask=self.causal, use_cache=False).last_hidden_state[:, -1].float()
            with torch.autocast(h.device.type, enabled=False):
                return self.policy(h), self.value(nn.functional.normalize(h) * 50).squeeze(-1)


def pad(seqs, fill=0):
    end = np.array([len(x)-1 for x in seqs])
    ids = np.full((len(end), end.max()+1), fill, np.int64)
    for row, x in zip(ids, seqs):
        row[:len(x)] = x
    return torch.from_numpy(ids).cuda(), torch.from_numpy(end).cuda()


def inputs(state, tok):
    if tok is None:
        return tuple(torch.from_numpy(x).cuda() for x in state), 17 * len(state[0])
    seqs = tok([V.text(r) for r in zip(*state)], add_special_tokens=False)["input_ids"]
    return pad(seqs), sum(map(len, seqs))


TEXT = {"calc": text_short.text, "screen": screen.text, "swap": screen.swapped, "sheet": screen.sheet, "sheet6": screen.sheet6}  # calc: with damage estimates; screen: only what a player sees


def full_inputs(x, mask, tok, rng=None, view="calc"):
    """Original recipe. -> model input, tokens, order: action ids per row in option order (-1 pads). rng shuffles text options."""
    if tok is None:
        assert view in ("calc", "screen")  # the others only exist as text
        if view == "screen":
            x = screen.vector(x)
        return (torch.from_numpy(np.asarray(x, np.float32)).cuda(),), 17 * len(x), np.tile(np.arange(9), (len(x), 1))
    prompts, order = [], np.full((len(x), 9), -1)
    for row, m, out in zip(x, mask, order):
        state, options = TEXT[view](row, m)
        if rng is not None:
            options = [options[i] for i in rng.permutation(len(options))]
        prompts.append(text_short.prompt(state, [t for _, t in options]))
        out[:len(options)] = [a for a, _ in options]
    seqs = tok(prompts, add_special_tokens=False)["input_ids"]
    return pad(seqs), sum(map(len, seqs)), order
