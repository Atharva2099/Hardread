"""Our policies vs Foul Play in standard gen4randombattle. arena.py <out> <games> <concurrency> <ms,ms> <policy> [policy...]"""
import asyncio, json, os, sys, time, uuid
from pathlib import Path
import numpy as np, torch
torch.set_num_threads(1)
import play2
from benchmarks.smogon_bench.players import GameContext, Recorder, create_player
from benchmarks.smogon_bench.server import ShowdownServer
OUT, N, C, MS, POL = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), [int(x) for x in sys.argv[4].split(",")], sys.argv[5:]
F = open(OUT + "/fp_games.jsonl", "a", buffering=1); E = open(OUT + "/fp_errors.jsonl", "a", buffering=1); FMT = "gen4randombattle"
async def game(policy, ms, srv, i):
    u = uuid.uuid4().hex[:8]; me, foe = "us" + u, "fp" + u; ctx = GameContext(turn_cap=300); rec = Recorder(ctx); log = f"{os.environ['TMP_LOGS']}/{u}.log"
    p = create_player(play2.resolver(policy), username=me, battle_format=FMT, team=None, server_configuration=srv.configuration, recorder=rec)
    t = asyncio.ensure_future(p.accept_challenges(foe, 1)); await asyncio.sleep(1); t0 = time.time()
    with open(log, "w") as lf:
        fp = await asyncio.create_subprocess_exec(os.environ["FP_PY"], os.environ["FP_LAUNCH"], "--websocket-uri", f"ws://localhost:{srv.port}/showdown/websocket", "--ps-username", foe,
            "--bot-mode", "challenge_user", "--user-to-challenge", me, "--pokemon-format", FMT, "--search-time-ms", str(ms), "--run-count", "1", "--log-level", "INFO", stdout=lf, stderr=lf)
        w = asyncio.ensure_future(fp.wait())
        try:
            await asyncio.wait({t, w}, timeout=1200, return_when=asyncio.FIRST_COMPLETED)
            if not t.done(): await asyncio.wait({t}, timeout=5)
            b = next(iter(p.battles.values()), None)
            if b is None or not b.finished: raise RuntimeError(f"unfinished; foul play exit {fp.returncode}: " + open(log).read()[-900:])
            tag = b.battle_tag; txt = rec.lines.get(tag, []); bad = [l for l in txt if len(l) > 1 and ("forfeit" in " ".join(l).lower() or "inactiv" in " ".join(l).lower() and "lost" in " ".join(l).lower())]
            if bad and not ctx.cap_hit: raise RuntimeError(f"ended by forfeit/timeout: {bad[-1]}")
            lat = [d["latency_ms"] for d in rec.decisions.get(tag, [])]
            F.write(json.dumps({"policy": policy, "fp_ms": ms, "score": 1.0 if b.won else 0.0 if b.lost else 0.5, "turns": b.turn, "cap": ctx.cap_hit, "rejected": rec.server_errors.get(tag, 0),
                                "median_ms": float(np.median(lat)) if lat else None, "wall": round(time.time() - t0, 1)}) + "\n"); return True
        finally:
            for x in (t, w): x.cancel() if not x.done() else None
            if fp.returncode is None:
                try: await asyncio.wait_for(fp.wait(), 5)
                except Exception: fp.kill(); await fp.wait()
            try: await asyncio.wait_for(p.ps_client.stop_listening(), 5)
            except Exception: pass
async def main():
    with ShowdownServer(log_path=Path(OUT) / "server.log") as srv:
        for ms in MS:
            for policy in POL:
                sem = asyncio.Semaphore(C); t0 = time.time(); n0 = [0, 0]
                async def one(i):
                    async with sem:
                        for k in range(3):
                            try: await game(policy, ms, srv, i); n0[0] += 1; return
                            except Exception as e: n0[1] += 1; E.write(json.dumps({"policy": policy, "fp_ms": ms, "i": i, "try": k, "error": repr(e)[:1500]}) + "\n")
                await asyncio.gather(*(one(i) for i in range(N)))
                s = [json.loads(l) for l in open(OUT + "/fp_games.jsonl")]; s = [r for r in s if r["policy"] == policy and r["fp_ms"] == ms]; x = [r["score"] for r in s]; n = len(x)
                if not n: print("NO GAMES", policy, ms, flush=True); continue
                m = sum(x) / n; z = 1.96; d = 1 + z * z / n; c = (m + z * z / (2 * n)) / d; h = z * ((m * (1 - m) / n + z * z / (4 * n * n)) ** .5) / d
                print(f"RESULT {policy[-60:]} vs FoulPlay@{ms}ms: {m:.3f} [{c-h:.3f},{c+h:.3f}] n={n} failed_tries={n0[1]} turns={np.mean([r['turns'] for r in s]):.1f} ours_ms={np.median([r['median_ms'] for r in s if r['median_ms']]):.1f} {time.time()-t0:.0f}s", flush=True)
asyncio.run(main()); print("ARENA_DONE", flush=True); os._exit(0)