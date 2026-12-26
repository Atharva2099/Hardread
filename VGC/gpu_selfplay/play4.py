"""play3 plus <name>:short = Qwen on the short text. HR_SHORT="name=base model,..." """
import asyncio, os, sys
import numpy as np, torch
import play3, tokens, text_short
from play3 import *
from play2 import MODELS, engine, BotPolicy, FALLBACKS, RejectionMixin, action_mask, runner_main
from rl.actions import to_order
from poke_env.player import Player
from poke_env.player.battle_order import DefaultBattleOrder
for m in filter(None, os.environ.get("HR_SHORT", "").split(",")): MODELS[m.split("=")[0]] = (m.split("=")[1], m.split("=")[0])
class QwenShort(RejectionMixin, Player):
    def __init__(self, *a, model, **k): super().__init__(*a, **k); self.model = model
    async def choose_move(self, b):
        mask = action_mask(b); ban = self.tracker.begin(b)
        for a in ban: mask[a] = False
        if not mask.any(): FALLBACKS["empty_legal_set"] += 1; return DefaultBattleOrder()
        s, o = text_short.text(tokens.encode(b), mask); a = o[0][0]; orders = {x: to_order(b, x, ban) for x, _ in o}
        if len(o) > 1: e = engine(self.model); a = o[int((await asyncio.wrap_future(e.submit([e.tok.encode(text_short.prompt(s, [t for _, t in o]), add_special_tokens=False)], None)))[0][:len(o)].argmax())][0]
        self.tracker.chosen(b, a); return orders[a]
def resolver(n):
    if n.endswith(":short"): engine(n.split(":")[0]); return BotPolicy(n, QwenShort, {"model": n.split(":")[0]})
    return play3.resolver(n)
if __name__ == "__main__": torch.set_num_threads(1); sys.exit(runner_main(resolver=resolver))