"""Play full smogon-bench-v1 games with Qwen policies. Reuses the repo's runner, teams, recorder and parser.

Policies (all greedy, all restricted to the legal-action mask):
  <model>:json      score every legal {"action","choice"} JSON string (the prompt run3 was trained on)
  <model>:letter    one forward pass; lettered options with type / power / effectiveness
  <model>:letter2   letter, with the corrected state text and matchup info (state_v2.py)
  MaxDamage         reference bot: highest base power x type multiplier, random switch when it must switch
"""
import asyncio, json, os, queue, random, sys, threading, time
from concurrent.futures import Future
import numpy as np, torch
ROOT = os.environ["HR_ROOT"]; VGC = ROOT + "/VGC"; sys.path[:0] = [VGC, VGC + "/src", VGC + "/gpu_selfplay", VGC + "/gpu_selfplay/gen4sim"]
from transformers import AutoModelForCausalLM, AutoTokenizer
from poke_env.player import Player
from poke_env.player.battle_order import DefaultBattleOrder
from benchmarks.smogon_bench.players import BotPolicy, type_multiplier
from benchmarks.smogon_bench.runner import main as runner_main
from rl.actions import FALLBACKS, N_MOVE_SLOTS, RejectionMixin, action_mask, move_slots, switch_slots
from rl.benchmark import rl_resolver
from state_v2 import option_text, state_text
from smogon_rl.state_formatter import OpponentHistoryTracker, format_battle_state

SYS_JSON = ("You are a competitive Pokemon battler. Analyse the battle state below and choose exactly one action. "
 "You MUST output ONLY a single JSON object \u2014 no explanation, no markdown fences, just the raw JSON.\n"
 '{"action": "move" | "switch", "choice": "Exact Name of Move or Pokemon"}')
SYS_LETTER = ("You are an expert competitive Pokemon battler. Read the battle state and pick the single best legal option. "
 "Answer with only the letter of that option.")
L = "ABCDEFGHI"
MODELS = {"base4b": ("Qwen3-4B-Instruct-2507", None), "run3": ("Qwen3-4B-Instruct-2507", "run3"),
          "sft100": ("Qwen3-4B-Instruct-2507", "sft100"), "sft1000": ("Qwen3-4B-Instruct-2507", "sft1000")}


class Engine:
    """One GPU thread per model. Collects waiting requests into a batch (right-padded, so causal attention needs no mask)."""
    def __init__(self, name, max_seqs=32):
        base, adapter = MODELS[name]
        self.tok = AutoTokenizer.from_pretrained(f"{ROOT}/models/{base}")
        m = AutoModelForCausalLM.from_pretrained(f"{ROOT}/models/{base}", dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
        if adapter:
            from peft import PeftModel
            m = PeftModel.from_pretrained(m, f"{ROOT}/models/{adapter}").merge_and_unload()
        self.m, self.max_seqs, self.q, self.stats = m.eval(), max_seqs, queue.Queue(), []
        lid = [self.tok.encode(c, add_special_tokens=False) for c in L]; assert all(len(x) == 1 for x in lid)
        self.lid = [x[0] for x in lid]
        threading.Thread(target=self._loop, daemon=True).start()

    def ids(self, system, user):
        t = self.tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                         tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return self.tok.encode(t, add_special_tokens=False)

    def submit(self, prefixes, conts):
        """-> Future of [log p(cont | prefix)] for each (prefix, continuation) pair."""
        f = Future(); self.q.put((prefixes, conts, f)); return f

    @torch.no_grad()
    def _score(self, items):
        seqs = [p + c[:-1] for p, c in items]; n = max(map(len, seqs))
        x = torch.tensor([s + [0] * (n - len(s)) for s in seqs]).cuda()
        h = self.m.model(input_ids=x, use_cache=False).last_hidden_state
        out = []
        for i, (p, c) in enumerate(items):
            lp = self.m.lm_head(h[i, len(p) - 1:len(p) - 1 + len(c)]).float().log_softmax(-1)
            out.append(lp[torch.arange(len(c)), torch.tensor(c).cuda()].sum())
        return torch.stack(out).cpu().tolist()

    @torch.no_grad()
    def _letters(self, prompts):
        n = max(map(len, prompts)); x = torch.tensor([p + [0] * (n - len(p)) for p in prompts]).cuda()
        h = self.m.model(input_ids=x, use_cache=False).last_hidden_state
        last = h[torch.arange(len(prompts)), torch.tensor([len(p) - 1 for p in prompts]).cuda()]
        return self.m.lm_head(last).float().log_softmax(-1)[:, self.lid].cpu().numpy()

    def _loop(self):
        while True:
            first = self.q.get()
            if not first[2].set_running_or_notify_cancel(): continue  # its game was cancelled while queued
            batch = [first]; n = len(first[0])
            while n < self.max_seqs:
                try: r = self.q.get_nowait()
                except queue.Empty: break
                if r[2].set_running_or_notify_cancel(): batch.append(r); n += len(r[0])
            t = time.perf_counter()
            try:
                letters = [r for r in batch if r[1] is None]; full = [r for r in batch if r[1] is not None]
                if letters:
                    flat = [p for r in letters for p in r[0]]
                    res = np.concatenate([self._letters(flat[i:i + self.max_seqs]) for i in range(0, len(flat), self.max_seqs)]); k = 0
                    for r in letters: r[2].set_result(res[k:k + len(r[0])]); k += len(r[0])
                for r in full:
                    it = list(zip(*r[:2])); r[2].set_result(np.array(self._score(it)))
            except Exception as e:  # surface the failure to the game (it is logged and replayed), never hang
                for r in batch:
                    if not r[2].done(): r[2].set_exception(e)
            self.stats.append((n, time.perf_counter() - t))


ENGINES = {}
def engine(name):
    if name not in ENGINES: ENGINES[name] = Engine(name)
    return ENGINES[name]


class QwenPlayer(RejectionMixin, Player):
    def __init__(self, *args, spec, **kw):
        super().__init__(*args, **kw)
        self.model, self.mode = spec.split(":"); assert self.mode in ("json", "letter", "letter2"), spec
        self.hist = OpponentHistoryTracker()  # one game per player

    async def choose_move(self, battle):
        mask = action_mask(battle)
        for a in self.tracker.begin(battle): mask[a] = False
        acts = [int(a) for a in np.flatnonzero(mask)]
        if not acts:
            FALLBACKS["empty_legal_set"] += 1; return DefaultBattleOrder()
        mv, sw = move_slots(battle), switch_slots(battle)
        obj = [mv[a] if a < N_MOVE_SLOTS else sw[a - N_MOVE_SLOTS] for a in acts]
        orders = [self.create_order(o) for o in obj]  # fixed before awaiting
        state = format_battle_state(battle, self.hist)
        pick = 0 if len(acts) == 1 else await self._pick(battle, state, acts, obj)
        self.tracker.chosen(battle, acts[pick]); return orders[pick]

    async def _pick(self, battle, state, acts, obj):
        e = engine(self.model)
        if self.mode == "json":
            act = [("move", o.id) if a < N_MOVE_SLOTS else ("switch", o.species) for a, o in zip(acts, obj)]
            instr = ("You must choose exactly one action and output pure JSON with this schema:\n\n"
                     '{"action": "move" | "switch", "choice": "Exact Name of Move or Pokemon"}\n\nValid options for this state:\n'
                     + "\n".join(f"- action: {k!r}, choice: {c!r}" for k, c in act))
            p = e.ids(SYS_JSON, f"{state}\n\n{instr}")
            c = [e.tok.encode(json.dumps({"action": k, "choice": n}), add_special_tokens=False) for k, n in act]
            return int(np.argmax(await asyncio.wrap_future(e.submit([p] * len(c), c))))
        if self.mode == "letter2":
            state = state_text(battle); d = [option_text(battle, o, a < N_MOVE_SLOTS) for a, o in zip(acts, obj)]
            u = state + "\n\nLEGAL OPTIONS:\n" + "\n".join(f"{L[i]}. {t}" for i, t in enumerate(d)) + "\n\nBest option letter:"
            if SHOWN["n"] < 4 and battle.turn in (1, 8, 20): SHOWN["n"] += 1; print("=== SAMPLE PROMPT\n" + u, flush=True)
            return int((await asyncio.wrap_future(e.submit([e.ids(SYS_LETTER, u)], None)))[0][:len(d)].argmax())
        foe = battle.opponent_active_pokemon; ft = [t.name for t in foe.types if t] if foe else []
        def desc(a, o):
            if a >= N_MOVE_SLOTS: return f"switch to {o.species}"
            if not o.base_power: return f"use {o.id} ({o.type.name.title()}, status or variable-power move)"
            m = type_multiplier(o.type.name, ft); eff = "no effect" if m == 0 else f"{m:g}x damage"
            return f"use {o.id} ({o.type.name.title()}, power {o.base_power}, {eff} against the opponent)"
        d = [desc(a, o) for a, o in zip(acts, obj)]; n = len(d)
        p = e.ids(SYS_LETTER, state + "\n\nLegal options:\n" + "\n".join(f"{L[i]}. {t}" for i, t in enumerate(d)) + "\n\nBest option letter:")
        return int((await asyncio.wrap_future(e.submit([p], None)))[0][:n].argmax())


SHOWN = {"n": 0}


class MaxDamagePlayer(RejectionMixin, Player):
    def choose_move(self, battle):
        mask = action_mask(battle)
        for a in self.tracker.begin(battle): mask[a] = False
        acts = [int(a) for a in np.flatnonzero(mask)]
        if not acts: FALLBACKS["empty_legal_set"] += 1; return DefaultBattleOrder()
        mv, sw = move_slots(battle), switch_slots(battle); foe = battle.opponent_active_pokemon
        ft = [t.name for t in foe.types if t] if foe else []; m = [a for a in acts if a < N_MOVE_SLOTS]
        a = max(m, key=lambda i: mv[i].base_power * type_multiplier(mv[i].type.name, ft)) if m else random.choice(acts)
        self.tracker.chosen(battle, a); return self.create_order(mv[a] if a < N_MOVE_SLOTS else sw[a - N_MOVE_SLOTS])


def resolver(name):
    if name == "MaxDamage": return BotPolicy(name, MaxDamagePlayer)
    if name.split(":")[0] in MODELS:
        engine(name.split(":")[0]); return BotPolicy(name, QwenPlayer, {"spec": name})
    return rl_resolver(name)

if __name__ == "__main__":
    rc = runner_main(resolver=resolver)
    for k, e in ENGINES.items():
        if not e.stats: continue
        s = np.array(e.stats); print(f"[engine] {k}: {int(s[:,0].sum())} sequences, {len(s)} batches, mean size {s[:,0].mean():.1f}, "
                                     f"{s[:,0].sum()/s[:,1].sum():.1f} seq/s, batch p50 {np.median(s[:,1])*1000:.0f}ms p95 {np.percentile(s[:,1],95)*1000:.0f}ms")
    print("[fallbacks]", dict(FALLBACKS)); sys.exit(rc)