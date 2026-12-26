"""Small CPU checks using synthetic teams, not recorded Showdown games."""
import os
from pathlib import Path
import subprocess
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "gen4sim"), str(ROOT), str(ROOT.parent), str(ROOT.parent / "src")]

import jax
import numpy as np
import pytest

import gen4 as engine
import obs


@pytest.fixture(scope="module")
def initial():
    # Same 17 fields as teams.js. Vary speed and HP across the two games.
    def party(hp, speed):
        return dict(sp=engine.SPX["charizard"], lvl=80, gen=1, mhp=hp,
                    st=[180, 140, 210, 145, speed],
                    mv=[engine.M[m] for m in ("airslash", "flamethrower", "dragonclaw", "earthquake")],
                    hpt=engine.T["Ice"], hpp=70, ab=engine.A["blaze"], it=engine.I["none"])

    games = [(party(160, 170), party(140, 150)), (party(130, 150), party(180, 170))]
    teams = {k: np.array([[[p[k]] * 6 for p in pair] for pair in games], np.int32)
             for k in (*engine.TEAM, "it")}
    return jax.jit(jax.vmap(engine.init))(teams)


legal = jax.jit(jax.vmap(engine.legal))
step = jax.jit(jax.vmap(engine.step))
dice = jax.jit(jax.vmap(engine.dice))


def rollout(state, seed):
    rng = jax.random.key(seed)
    for _ in range(100):
        s = jax.device_get(state)
        for prefix in ("", "t_"):
            hp = s[prefix + "hp"]
            assert np.all((0 <= hp) & (hp <= s[prefix + "mhp"]))
        mask = np.asarray(legal(state))
        live = s["ended"] == 0
        must_act = live[:, None] & ((s["phase"][:, None] == 0) | (s["reqs"] > 0))
        np.testing.assert_array_equal(mask.any(-1), must_act)
        assert must_act[live].any(-1).all()
        yield s
        if not live.any():
            return
        rng, a, b = jax.random.split(rng, 3)
        # Prefer attacking to switching; argmax also selects required replacements.
        state = step(state, mask.argmax(-1).astype(np.int32), dice(jax.numpy.stack([a, b])))
    pytest.fail("synthetic games did not finish within 100 steps")


def test_invariants_and_determinism(initial):
    trace = list(rollout(initial, 37))
    assert len(trace) > 1 and np.all(trace[-1]["ended"] == 1)
    assert any(s["reqs"].any() for s in trace)
    for first, second in zip(trace, rollout(initial, 37), strict=True):
        for k in first:
            np.testing.assert_array_equal(first[k], second[k], err_msg=k)


@pytest.fixture(scope="module")
def view(initial):
    return jax.device_get(jax.jit(jax.vmap(lambda s: obs.view(s, 0)))(initial))


def test_observation(initial, view):
    x, mask, mapping = view
    assert x.shape == (2, 1162) and np.isfinite(x).all()
    assert mask.shape == mapping.shape == (2, 9)
    expected = np.take_along_axis(np.asarray(legal(initial))[:, 0], mapping, axis=1)
    np.testing.assert_array_equal(mask, expected)


def test_short_text(view):
    pytest.importorskip("poke_env")
    import text_short

    x, mask, _ = view
    state, options = text_short.text(x[0], mask[0])
    assert "You: charizard 100%" in state
    assert [i for i, _ in options] == np.flatnonzero(mask[0]).tolist()
    assert "airslash" in options[0][1]
    assert text_short.prompt(state, [t for _, t in options]).endswith("\nBest:")


def test_sharpen(tmp_path):
    src, out, target = (tmp_path / name for name in ("src", "out", "target"))
    src.mkdir()
    target.mkdir()
    pi = np.array([[.2, .5, .3, 0], [.6, .1, 0, .3], [0, 0, 1, 0]])
    forced = np.array([False, False, True])
    for name, values in dict(pi=pi, forced=forced, act=[2, 0, 2], mask=pi > 0,
                             x=np.zeros((3, 1162)), z=[1, -1, 1]).items():
        np.save(src / name, values)
    (src / "text.jsonl").touch()
    goals = np.array([[.1, .8, .1, 0], [.9, .05, 0, .05], [0, 0, 1, 0]])
    np.save(target / "pi", goals)
    subprocess.run([sys.executable, ROOT / "sharpen.py", src, out, target], check=True)
    result = np.load(out / "pi.npy")
    np.testing.assert_array_equal(result.argsort(1), pi.argsort(1))
    np.testing.assert_array_equal(np.load(out / "act.npy"), [2, 0, 2])
    np.testing.assert_allclose(result.sum(1), 1, atol=1e-6)
    assert np.all(result[pi == 0] == 0)
    assert result[~forced].max(1).mean() == pytest.approx(goals[~forced].max(1).mean(), abs=1e-6)
