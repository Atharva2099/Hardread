"""Deterministic game-bucket splits. No model imports."""
import json
import numpy as np


def split(path, size):
    # g is a per-game bucket, not a game id. Never use the state text.
    with (path / "text.jsonl").open() as f:
        def buckets():
            for i, line in enumerate(f):
                row = json.loads(line)
                if row["i"] != i or not 0 <= row["g"] < 2600:
                    raise ValueError("invalid position index or game bucket")
                yield row["g"]
        g = np.fromiter(buckets(), np.int32)
    rng = np.random.default_rng(0)
    # First complete buckets up to the requested budget, subsample the boundary.
    counts = np.bincount(g, minlength=2600).cumsum()
    if not 0 < size <= counts[2399]:
        raise ValueError("not enough train positions")
    b = counts.searchsorted(size)
    first = np.flatnonzero(g < b)
    train = np.concatenate([first, rng.choice(np.flatnonzero(g == b), size-len(first), replace=False)])
    val = rng.choice(np.flatnonzero((g >= 2400) & (g < 2500)), 800, replace=False)
    test = rng.choice(np.flatnonzero(g >= 2500), 3000, replace=False)
    return train, val, test


def positions(a):
    sheet = getattr(a, "view", "").startswith("sheet")
    data = {k: np.load(a.data / f"{k}.npy", mmap_mode="r") for k in ("x", "mask", "pi", "act", "z") + ("own",) * sheet}
    tr, va, te = split(a.data, a.size)
    print("split", len(tr), len(va), len(te))
    # Read the chosen rows once, in file order, so disk speed never enters the timings.
    keep = np.sort(np.concatenate([tr, va, te]))
    data = {k: np.array(v[keep]) for k, v in data.items()}
    if sheet:  # our own stats and PP ride along at the end of each row
        data["x"] = np.hstack([data["x"], data.pop("own")])
    return data, *(keep.searchsorted(i) for i in (tr, va, te))
