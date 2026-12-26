"""Foul Play vs Foul Play games. fp_selfgen.py <out> <first> <games> <concurrency> <ms>"""
import asyncio, os, sys, time, gzip, shutil
from pathlib import Path
from benchmarks.smogon_bench.server import ShowdownServer
OUT, FIRST, N, C, MS = Path(sys.argv[1]), *map(int, sys.argv[2:6]); FMT = "gen4randombattle"; PY, T = os.environ["FP_PY"], Path(os.environ["TMP_LOGS"]); NS = max(1, C // 16)
(OUT / "raw").mkdir(parents=True, exist_ok=True); stat = {"ok": 0, "bad": 0}; t0 = time.time()
async def game(i, srv):
    a, b = f"fa{i}x{int(time.time()*10)%100000}", f"fb{i}x{int(time.time()*10)%100000}"; ps, fs = [], []
    async def start(me, *mode):
        f = open(T / f"{me}.out", "w"); fs.append(f)
        ps.append(await asyncio.create_subprocess_exec(PY, os.environ["FP_REC"], str(T / f"{me}.jsonl"), "--websocket-uri", f"ws://localhost:{srv.port}/showdown/websocket", "--ps-username", me,
            "--pokemon-format", FMT, "--search-time-ms", str(MS), "--run-count", "1", "--log-level", "WARNING", "--bot-mode", *mode, stdout=f, stderr=f))
    try:
        await start(b, "accept_challenge"); await asyncio.sleep(4); await start(a, "challenge_user", "--user-to-challenge", b)
        await asyncio.wait_for(asyncio.gather(*(p.wait() for p in ps)), 600)
        if any(p.returncode for p in ps): raise RuntimeError("exit " + str([p.returncode for p in ps]) + (T / f"{a}.out").read_text()[-600:] + (T / f"{b}.out").read_text()[-600:])
        for k, me in (("a", a), ("b", b)):
            with open(T / f"{me}.jsonl", "rb") as s, gzip.open(OUT / "raw" / f"{i:06d}{k}.tmp", "wb", 4) as d: shutil.copyfileobj(s, d)
        for k in "ab": os.replace(OUT / "raw" / f"{i:06d}{k}.tmp", OUT / "raw" / f"{i:06d}{k}.{a if k == 'a' else b}.gz")
        return True
    finally:
        for p in ps:
            if p.returncode is None: p.kill(); await p.wait()
        for f in fs: f.close()
        for me in (a, b):
            for e in ("jsonl", "out"): (T / f"{me}.{e}").unlink(missing_ok=True)
async def main():
    srvs = [ShowdownServer(log_path=T / f"server{k}.log").start() for k in range(NS)]; sem = asyncio.Semaphore(C)
    async def one(i):
        async with sem:
            for k in range(2):
                try: await game(i, srvs[i % NS]); stat["ok"] += 1; break
                except Exception as e:
                    stat["bad"] += 1
                    if stat["bad"] <= 8: print("ERR", i, repr(e)[:1400], flush=True)
            if (stat["ok"] + stat["bad"]) % 200 == 0: print(stat, f"{time.time()-t0:.0f}s", flush=True)
    await asyncio.gather(*(one(i) for i in range(FIRST, FIRST + N)))
    for s in srvs: s.stop()
    print("GEN", stat, f"{time.time()-t0:.0f}s", flush=True)
asyncio.run(main())