"""Replay Foul Play logs through poke-env (same gating as live play) -> training arrays + Qwen text. fp_replay.py <raw> <out> <procs> <max_games> <text_games>"""
import asyncio, collections, glob, gzip, json, logging, os, re, sys
from multiprocessing import get_context
import numpy as np
logging.disable(logging.CRITICAL)
from poke_env import AccountConfiguration
from poke_env.concurrency import POKE_LOOP
from poke_env.player import Player
from poke_env.player.battle_order import DefaultBattleOrder
import tokens, text_v3
from benchmarks.smogon_bench.players import GameContext, Recorder, make_recording_class
from rl.actions import N_MOVE_SLOTS, RejectionMixin, action_mask, move_slots, switch_slots
norm = lambda s: re.sub(r"\d+$", "", "".join(c for c in s.lower() if c.isalnum()))
class Rep(RejectionMixin, Player):
    ch, rows, cnt, want = None, None, None, False
    def choose_move(self, b):
        self.tracker.begin(b); c = self.cnt; rq = (b._last_request or {}).get("rqid"); d = self.ch.get(rq); self.tracker.chosen(b, 0)
        if self.tracker.rejected: c["rejected"] += 1; return DefaultBattleOrder()
        if d is None: c["no_choice"] += 1; return DefaultBattleOrder()
        mask = action_mask(b); acts = np.flatnonzero(mask); ms, ss = move_slots(b), switch_slots(b); mons = b._last_request["side"]["pokemon"]
        def sw(i):
            p = b.get_pokemon(mons[i - 1]["ident"]); return next((N_MOVE_SLOTS + k for k, s in enumerate(ss) if s is p), None)
        def mvs(n): return next((k for k, m in enumerate(ms) if norm(m.id) == norm(n) and mask[k]), None)
        t = d["c"]; a = sw(int(t.split()[1])) if t.startswith("/switch") else mvs(t.split("move ", 1)[1].split()[0])
        if a is None or not mask[a]: c["unmatched"] += 1; c["ex:" + t[:40]] += 1; return DefaultBattleOrder()
        if len(acts) == 1: c["single"] += 1; return DefaultBattleOrder()
        pi = np.zeros(9, np.float32); lost = 0.0
        for n, p in d.get("pi", {}).items():
            k = sw(d["sw"][n[7:]]) if n.startswith("switch ") and n[7:] in d.get("sw", {}) else mvs(n)
            if k is None or not mask[k]: lost += p
            else: pi[k] += p
        if pi.sum() < 0.5: c["bad_pi"] += 1; return DefaultBattleOrder()
        c["pi_lost"] += lost > 0.05; c["kept"] += 1; o = [ms[k] if k < N_MOVE_SLOTS else ss[k - N_MOVE_SLOTS] for k in acts]
        x = (text_v3.state(b), [text_v3.option(b, k, q) for k, q in zip(acts, o)]) if self.want else None
        self.rows.append((tokens.encode(b).astype(np.float16), mask, a, pi / pi.sum(), d["v"], bool(b.force_switch), b.turn, x)); return DefaultBattleOrder()
def one(args):
    f, want = args; name = os.path.basename(f).split(".")[1]; gid = os.path.basename(f)[:7]; cnt = collections.Counter()
    try:
        L = [json.loads(l) for l in gzip.open(f, "rt")]
        p = make_recording_class(Rep)(account_configuration=AccountConfiguration(name, None), battle_format="gen4randombattle", start_listening=False, recorder=Recorder(GameContext(turn_cap=10000)))
        async def nop(*a, **k): pass
        p.ps_client.send_message = nop; p.ch = {l["q"]: l for l in L if "c" in l}; p.rows, p.cnt, p.want = [], cnt, want
        async def run():
            for l in L:
                if "r" in l: await p._handle_battle_message([m.split("|") for m in l["r"].split("\n")])
        asyncio.run_coroutine_threadsafe(run(), POKE_LOOP).result(120); b = next(iter(p.battles.values()))
        if not b.finished: cnt["unfinished"] += 1; return gid, None, cnt
        cnt["choices"] += len(p.ch); return gid, (1.0 if b.won else -1.0 if b.lost else 0.0, p.rows), cnt
    except Exception as e: cnt["error"] += 1; cnt["E:" + repr(e)[:160]] += 1; return gid, None, cnt
if __name__ == "__main__":
    raw, out, procs, ng, nt = sys.argv[1], sys.argv[2], *map(int, sys.argv[3:6]); os.makedirs(out, exist_ok=True)
    fs = sorted(glob.glob(raw + "/*.gz")); fs = [f for f in fs if int(os.path.basename(f)[:6]) < ng]; C = collections.Counter(); cols = [[] for _ in range(9)]; T = open(out + "/text.jsonl", "w")
    with get_context("spawn").Pool(procs, maxtasksperchild=400) as pool:
        for gid, r, c in pool.imap(one, [(f, int(os.path.basename(f)[:6]) < nt) for f in fs], 4):
            C.update(c)
            if r is None: continue
            z, rows = r
            for x, m, a, pi, v, fo, tu, tx in rows:
                if tx: T.write(json.dumps({"i": len(cols[0]), "g": int(gid[:6]), "state": tx[0], "options": tx[1]}) + "\n")
                for col, val in zip(cols, (x, m, a, pi, v, fo, tu, z, int(gid[:6]))): col.append(val)
    T.close(); names = ["x", "mask", "act", "pi", "v", "forced", "turn", "z", "game"]
    for n, c in zip(names, cols): np.save(f"{out}/{n}.npy", np.stack(c) if n in ("x", "mask", "pi") else np.array(c))
    x, m, a, pi, z = np.stack(cols[0]), np.stack(cols[1]), np.array(cols[2]), np.stack(cols[3]), np.array(cols[7]); fo = np.array(cols[5])
    print("files", len(fs), "examples", len(a), "dim", x.shape[1], "finite", bool(np.isfinite(x).all()), "max", float(x.max())); print(dict(C.most_common(30)))
    print("label legal", bool(m[np.arange(len(a)), a].all()), "voluntary switch rate", round(float((a[~fo] >= 4).mean()), 3), "picked top-rated", round(float((pi.argmax(1) == a).mean()), 3), "win rate", round(float((z > 0).mean()), 3), "value-outcome corr", round(float(np.corrcoef(np.array(cols[4]), z)[0, 1]), 3))