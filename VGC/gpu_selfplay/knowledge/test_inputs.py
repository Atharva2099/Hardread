"""No model imports. Run from gpu_selfplay with VGC and VGC/src on PYTHONPATH."""
import unittest
import numpy as np
import facts
import visible as V


def render(x, mask):
    state = V.visible(x, mask)
    return tuple(a.tobytes() for a in state), V.text(state)


class Inputs(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros(1162, np.float32)
        self.mask = np.ones(9, bool)
        self.rows = self.x[:1092].reshape(12, 91)
        self.rows[:, 6] = 1
        self.rows[:6, 7] = 1
        self.rows[:, 50::11] = 1
        self.x[1121::11] = 1

    def test_all_indices(self):
        before = render(self.x, self.mask)
        for i in range(len(self.x)):
            j = i % 91
            if i < 1092 and j < 47:
                keep = j in (0, 1, 2, 5, 6, 7, 8, 9, 10, 11, 46) or 19 <= j <= 43
            elif 1092 <= i < 1118:
                keep = i != 1117
            else:
                keep = ((j-47 if i < 1092 else i-1118) % 11) in (0, 3)
            y = self.x.copy()
            y[i] = 1 - y[i]
            if i < 1092 and j == 2:
                y[i] = V.T.AB["levitate"]
            after = render(y, self.mask)
            self.assertEqual(tuple(a != b for a, b in zip(before, after)), (keep, keep), i)

    def test_options(self):
        self.rows[1:6, 0] = np.arange(1, 6)
        self.x[1118::11] = np.arange(1, 5)
        for bits in range(1, 512):
            mask = (bits >> np.arange(9) & 1).astype(bool)
            pi = mask * np.arange(1, 10)
            pi = pi/pi.sum()
            V.check_labels(mask, pi, pi.argmax())
            state = V.visible(self.x, mask)
            self.assertTrue(np.array_equal(state[-1], mask))
            lines = V.text(state).split("Move slots: ")[1].splitlines()[1:-1]
            options = [V.moves[i] for i in range(1, 5)] + [f"switch Us{i} {V.species[i]}" for i in range(1, 6)]
            self.assertEqual(lines, [V.LETTERS[i] + " " + options[i] for i in np.flatnonzero(mask)])
        with self.assertRaises(ValueError):
            V.check_labels(~self.mask, pi, pi.argmax())

    def test_unknowns(self):
        self.rows[0, 1] = V.T.item_id("focussash")
        self.rows[0, 2] = V.T.AB[""]
        self.x[1118] = V.T.MV["hiddenpowerice"]
        a = render(self.x, self.mask)
        self.rows[0, 1] = V.T.item_id("thickclub")
        self.rows[0, 2] = 0
        self.x[1118] = V.T.MV["hiddenpower"]
        self.assertEqual(a, render(self.x, self.mask))
        self.assertIn("@other", a[1])
        self.assertNotIn("hiddenpowerice", a[1])
        self.assertEqual(len(set(V.items)), len(V.items))
        for n in V.catalog:
            i = V.T.item_id(n)
            self.assertEqual(V.items[V.IT[i]], n if V.counts[i] == 1 else "other")

    def test_batch(self):
        xs = np.stack([self.x, self.x * 0])
        masks = np.stack([self.mask, ~self.mask])
        for i, s in enumerate(zip(*V.visible(xs, masks))):
            self.assertEqual(V.text(s), V.text(V.visible(xs[i], masks[i])))


class Facts(unittest.TestCase):
    def test_dex(self):
        d = facts.dex()
        self.assertEqual(sorted(d["items"]), V.catalog)
        self.assertEqual({t.upper() for t in d["chart"]}, set(V.T.TYPES))
        self.assertEqual(d["chart"]["Ghost"]["Steel"], .5)
        self.assertEqual(d["chart"]["Electric"]["Ground"], 0)
        self.assertEqual(d["moves"]["tackle"]["power"], 35)
        self.assertEqual(d["species"]["wigglytuff"]["types"], ["Normal"])
        self.assertIn("halved", d["moves"]["explosion"]["effect"])
        for key, names in zip(("species", "moves", "abilities"), (V.species, V.moves, V.abilities)):
            self.assertFalse(set(d[key]) - set(names))
        groups = facts.corpus(d)
        self.assertEqual(facts.samples(groups), (facts.HERE / "samples.txt").read_text())
        self.assertFalse(any("Fairy" in line for line in sum(groups, [])))
        train = dict(facts.questions(d))
        quiz = dict(facts.questions(d, True))
        self.assertEqual(len(quiz), 256)
        self.assertTrue(all(list(quiz.values()).count(x) == 64 for x in 'ABCD'))
        self.assertFalse(set(quiz) & set(train))
        for q, a in (train | quiz).items():
            question, *options, end = q.splitlines()
            self.assertEqual(end, "Answer:")
            self.assertEqual(len(set(o[2:] for o in options)), 4)
            self.assertIn(a, "ABCD")
            if "multiplier" in question or "typing alone" in question:
                self.assertEqual({o[2:] for o in options}, {"0", "0.5", "1", "2"})
            else:
                self.assertTrue(all(o[2:] in d["chart"] for o in options))


if __name__ == "__main__":
    unittest.main()
