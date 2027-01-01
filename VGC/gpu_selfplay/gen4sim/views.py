"""What net would see in the real games: poke-env Battle fed with each player's own messages. views.py <views.jsonl> <out.npz>"""
import json, logging, sys
import numpy as np, tokens as T
from poke_env.environment.battle import Battle
from poke_env.player import Player
from rl.actions import action_mask, move_slots
from sheet import sheet
SK = set(Player.MESSAGES_TO_IGNORE) | {"win", "tie", "error", "bigerror"}; X, K, Z, S = [], [], [], []; err = {}
for line in open(sys.argv[1]):
    g = json.loads(line)
    for p in (0, 1):
        b = Battle("battle-gen4randombattle-1", "AB"[p], logging.getLogger("x"), 4); b.logger.setLevel(60)
        try:
            for j, (lines, rq) in enumerate(zip(g["m"][p], g["q"][p])):
                for l in lines:
                    m = l.split("|")
                    if len(m) <= 1 or m[1] in SK or m[1] == "request": continue
                    b.parse_message(m)
                if rq and not rq.get("wait"): b.parse_request(rq); b.move_on_next_request = False; X.append(T.encode(b)); K.append((g["n"], j - 1, p)); Z.append(action_mask(b)); S.append(sheet(b))
        except Exception as e: k = f"{type(e).__name__} {str(e)[:90]}"; err[k] = err.get(k, 0) + 1
np.savez(sys.argv[2], X=np.array(X, np.float32), K=np.array(K), Z=np.array(Z), S=np.array(S, np.float32)); print("VIEWS", len(X), "errors", err)