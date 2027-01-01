"""Use arena.py unmodified: policies are paths to game checkpoints."""
import os, runpy
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer
import visible as V
from models import Student, full_inputs, inputs  # before play2, which puts VGC/ (with its own models.py) first
import play2
from sheet import sheet
from poke_env.player import Player
from poke_env.player.battle_order import DefaultBattleOrder
from rl.actions import RejectionMixin, action_mask, to_order


@lru_cache(maxsize=1)
def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    assert ck["stage"] == "game"
    kind = ck["model"]
    base = os.environ["KNOW_BASE"]
    tok = AutoTokenizer.from_pretrained(base) if kind in "ABC" else None
    m = Student(kind, base, os.environ["KNOW_TEACHER"], tok, restore=True, full=ck.get("full", False), head=ck.get("head", False), view=ck.get("view", "calc"))
    m.load_state_dict(ck["state"])
    return m.cuda().eval(), tok


class PlayerK(RejectionMixin, Player):
    def __init__(self, *args, path, **kwargs):
        super().__init__(*args, **kwargs)
        self.model, self.tok = load(path)

    @torch.no_grad()
    def choose_move(self, battle):
        mask = action_mask(battle)
        ban = self.tracker.begin(battle)
        for a in ban:
            mask[a] = False
        if not mask.any():
            return DefaultBattleOrder()
        x = V.T.encode(battle)[None]
        if self.model.view.startswith("sheet"):
            x = np.hstack([x, sheet(battle)[None]])
        if self.model.full:
            batch, _, order = full_inputs(x, mask[None], self.tok, view=self.model.view)
        else:
            batch, order = inputs(V.visible(x, mask[None]), self.tok)[0], np.arange(9)[None]
        with torch.autocast("cuda", torch.bfloat16):
            scores = self.model(batch)[0][0].cpu().numpy()
        order = order[0]
        scores[(order < 0) | ~mask[order]] = -float("inf")
        a = int(order[scores.argmax()])
        self.tracker.chosen(battle, a)
        return to_order(battle, a, ban)


if __name__ == "__main__":
    torch.backends.mha.set_fastpath_enabled(False)
    play2.resolver = lambda path: play2.BotPolicy(path, PlayerK, {"path": path})
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "arena.py"), run_name="__main__")
