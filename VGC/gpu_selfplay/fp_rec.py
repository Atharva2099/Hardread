"""Unmodified Foul Play on a private server, logging what it receives, its search visit shares and its choices."""
import asyncio, json, os, sys
SRC = os.environ["FP_SRC"]; os.chdir(SRC); sys.path.insert(0, SRC); LOG = open(sys.argv.pop(1), "w", buffering=1)
import fp.main, fp.search.main as sm, fp.modes.base as base
from fp.websocket_client import PSWebsocketClient as W
CUR = {}
async def login(self):
    await self.get_id_and_challstr(); await self.send_message("", [f"/trn {self.username},0,"]); await asyncio.sleep(1); return self.username
_recv, _send, _sel, _find = W.receive_message, W.send_message, sm.select_move_from_mcts_results, sm.find_best_move
async def recv(self):
    m = await _recv(self)
    if m.startswith(">battle"): LOG.write(json.dumps({"r": m}) + "\n")
    return m
async def send(self, room, ml):
    if room.startswith("battle") and ml and (ml[0].startswith("/choose") or ml[0].startswith("/switch")):
        LOG.write(json.dumps({"c": ml[0], "q": int(ml[1]), **CUR}) + "\n"); CUR.clear()
    await _send(self, room, ml)
def sel(res):
    pi, v, w = {}, 0.0, 0.0
    for r, ch, _ in res:
        for o in r.side_one: pi[o.move_choice] = pi.get(o.move_choice, 0) + ch * o.visits / r.total_visits
        n = sum(o.visits for o in r.side_one); v += ch * sum(o.total_score for o in r.side_one) / max(n, 1); w += ch
    CUR.update(pi={k: round(x, 5) for k, x in pi.items()}, v=round(v / max(w, 1e-9), 5)); return _sel(res)
def find(battle):
    c = _find(battle); CUR["sw"] = {p.name: p.index for p in battle.user.reserve}; return c
W.login, W.receive_message, W.send_message, sm.select_move_from_mcts_results, base.find_best_move = login, recv, send, sel, find
asyncio.run(fp.main.run_foul_play()); LOG.close()