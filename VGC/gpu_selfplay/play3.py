"""Resolver for every player we have. tok:<path> = token net; <qwen>:letter3 = Qwen with the new state text; fair:<path> = earlier fair nets."""
import asyncio, os, sys
import numpy as np, torch
import play2, netv2, fairnet, text_v3
from play2 import BotPolicy, FALLBACKS, L, N_MOVE_SLOTS, QwenPlayer, RejectionMixin, SYS_LETTER, action_mask, engine, move_slots, switch_slots
from poke_env.player import Player
from poke_env.player.battle_order import DefaultBattleOrder
def prompt(state, options): return state + "\n\nLegal options:\n" + "\n".join(f"{L[i]}. {t}" for i, t in enumerate(options)) + "\n\nBest option letter:"
for m in filter(None, os.environ.get("HR_MODELS", "").split(",")): play2.MODELS[m] = ("Qwen3-4B-Instruct-2507", m)
class Qwen3(RejectionMixin, Player):
    def __init__(self, *a, model, **k): super().__init__(*a, **k); self.model = model
    async def choose_move(self, b):
        mask = action_mask(b)
        for a in self.tracker.begin(b): mask[a] = False
        acts = [int(a) for a in np.flatnonzero(mask)]
        if not acts: FALLBACKS["empty_legal_set"] += 1; return DefaultBattleOrder()
        mv, sw = move_slots(b), switch_slots(b); obj = [mv[a] if a < N_MOVE_SLOTS else sw[a - N_MOVE_SLOTS] for a in acts]; orders = [self.create_order(o) for o in obj]; k = 0
        if len(acts) > 1:
            e = engine(self.model); u = prompt(text_v3.state(b), [text_v3.option(b, a, o) for a, o in zip(acts, obj)])
            k = int((await asyncio.wrap_future(e.submit([e.ids(SYS_LETTER, u)], None)))[0][:len(acts)].argmax())
        self.tracker.chosen(b, acts[k]); return orders[k]
def resolver(n):
    if n.startswith("tok:"): return BotPolicy(n, netv2.TokPlayer, {"path": n[4:]})
    if n.startswith("fair:"): return BotPolicy(n, fairnet.FairPlayer, {"path": n[5:]})
    if n.endswith(":letter3"): engine(n.split(":")[0]); return BotPolicy(n, Qwen3, {"model": n.split(":")[0]})
    return play2.resolver(n)
if __name__ == "__main__": torch.set_num_threads(1); sys.exit(play2.runner_main(resolver=resolver))