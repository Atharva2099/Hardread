"""Our own stat screen in a live game. Same 40 numbers as gen4sim/obs.sheet: active then bench, each max HP, Atk, Def, SpA, SpD, Spe
before boosts (0 if fainted); then PP of the four move slots (-1 where the game shows none)."""
import numpy as np
from poke_env.environment.move import Move
from rl.actions import move_slots, switch_slots
STATS = ("atk", "def", "spa", "spd", "spe")


def sheet(b):
    out = np.zeros(40, np.float32)
    for i, m in enumerate([b.active_pokemon] + switch_slots(b)):
        if not m.fainted:
            out[6*i:6*i+6] = [m.max_hp] + [m._stats[k] for k in STATS]
    active = (b.last_request.get("active") or [{}])[0]
    pp = {Move.retrieve_id(m["id"]): m["pp"] for m in active.get("moves", []) if "pp" in m}
    slots = [] if b.force_switch else [Move.retrieve_id(m.id) for m in move_slots(b)]
    out[36:] = [pp.get(i, -1) for i in slots] + [-1] * (4 - len(slots))
    return out
