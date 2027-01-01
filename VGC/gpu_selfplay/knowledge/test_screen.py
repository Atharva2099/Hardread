"""Checks on the player's view. No models. Run from gpu_selfplay with VGC and VGC/src on PYTHONPATH."""
import json
import unittest
from pathlib import Path
import numpy as np
import screen as S
import tokens as T


class Screen(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(0).uniform(.1, 1, (7, T.OBS_DIM)).astype(np.float32)

    def test_vector_hides_exactly_the_worked_out_numbers(self):
        row, field = T.PR, 12 * T.PR
        hide = {field + T.FF - 1}  # who is faster
        for r in range(12):
            hide |= {r*row + j for j in (*range(12, 18), 44, 45)}  # base stats, damage either way
            hide |= {r*row + 47 + 11*k + j for k in range(4) for j in (8, 9, 10)}  # effectiveness, same-type flag, damage
            if r >= 6:
                hide.add(r*row + 18)  # guessed foe speed
        hide |= {field + T.FF + 11*k + j for k in range(4) for j in (8, 9, 10)}
        hide = sorted(hide)
        out = S.vector(self.x)
        self.assertEqual(np.flatnonzero((out == 0).all(0)).tolist(), hide)
        self.assertTrue(np.array_equal(np.delete(out, hide, 1), np.delete(self.x, hide, 1)))
        self.assertTrue((self.x != 0).all())  # the input itself is untouched

    def test_swaps_are_one_to_one_and_never_the_same_name(self):
        swaps = json.loads(Path(S.__file__).with_name("swaps.json").read_text())
        for kind in ("sp", "ab", "mv", "it"):
            real = getattr(S.REAL, kind)
            self.assertTrue(all(real[int(i)] != name for i, name in swaps[kind].items()))
            self.assertEqual(sorted(swaps[kind].values()), sorted(real[int(i)] for i in swaps[kind]))
        kinds = [swaps["ty"][str(i)] for i in range(1, 18)]
        self.assertEqual(sorted(kinds), sorted(S.TYPE[1:]))
        self.assertTrue(all(a != b for a, b in zip(kinds, S.TYPE[1:])))


if __name__ == "__main__":
    unittest.main()