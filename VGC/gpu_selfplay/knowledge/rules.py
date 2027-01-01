"""Facts plus the rules a player needs: type chart for one and two types, and the same-type bonus. rules.py <out>
A fifth of the type pairs never appear in training, so the quiz shows whether the chart is understood or memorised."""
import itertools, json, random, sys
from pathlib import Path
from facts import corpus, dex, questions

VALUES = ["0", "0.25", "0.5", "1", "2", "4"]


def show(v):
    return f"{v:g}"


def ask(rng, q, right, pool, letter):
    options = rng.sample([v for v in pool if v != right], 3)
    options.insert(letter, right)
    return q + "\n" + "\n".join(f"{c} {v}" for c, v in zip("ABCD", options)) + "\nAnswer:\n", "ABCD"[letter]


def build(d):
    rng = random.Random(21)
    chart, kinds = d["chart"], list(d["chart"])
    pairs = list(itertools.combinations(kinds, 2))
    rng.shuffle(pairs)
    held, seen = pairs[:len(pairs)//5], pairs[len(pairs)//5:]
    train, quiz = [], []
    letters = itertools.cycle(range(4))
    for a in kinds:
        for p in seen:
            p = p[::rng.choice((1, -1))]
            x, y = chart[a][p[0]], chart[a][p[1]]
            train.append(f"{a} move into {'/'.join(p)}: {show(x)} x {show(y)} = {show(x*y)}x.")
            train.append("".join(ask(rng, f"{a} move into {'/'.join(p)}. How much?", show(x*y), VALUES, rng.randrange(4))))
        for b in kinds:
            train.append(f"{a} attacks do {show(chart[a][b])}x to {b} Pokemon.")
        for k in range(12):
            own = rng.sample(kinds, 2)
            if k % 2:
                own[rng.randrange(2)] = a
            right = "1.5" if a in own else "1"
            name = "/".join(dict.fromkeys(own))
            row = ask(rng, f"{name} Pokemon uses a {a} move. Same-type bonus?", right, ["0.5", "1", "1.5", "2"], rng.randrange(4))
            train.append("".join(row))
            train.append(f"{name} Pokemon using a {a} move: same-type bonus {right}x.")
    train.append("Same-type bonus: a move that shares a type with its user does 1.5x damage.")
    # Quiz: names (as before), single types, type pairs never trained, same-type bonus in other words.
    old = list(questions(d, True))
    quiz += [q for q in old if "multiplier" not in q[0].split("\n")[0]][:100]
    single = [(a, b) for a in kinds for b in kinds]
    for a, b in rng.sample(single, 100):
        quiz.append(ask(rng, f"{b} alone defends against {a}. Type multiplier?", show(chart[a][b]), ["0", "0.5", "1", "2"], next(letters)))
    unseen = {}
    for a in kinds:
        for p in held:
            unseen.setdefault(show(chart[a][p[0]]*chart[a][p[1]]), []).append((a, p))
    for v, rows in unseen.items():  # equal numbers of each answer, so guessing "1" does not help
        for a, p in rng.sample(rows, min(25, len(rows))):
            quiz.append(ask(rng, f"{'/'.join(p)} is hit by {a}, going into both types. Multiplier?", v, VALUES, next(letters)))
    for k in range(60):
        a, own = rng.choice(kinds), rng.sample(kinds, 2)
        if k % 2 and a not in own:
            own[k//2 % 2] = a
        quiz.append(ask(rng, f"Same-type bonus when {'/'.join(own)} attacks with {a}?", "1.5" if a in own else "1",
                        ["0.5", "1", "1.5", "2"], next(letters)))
    return sum(corpus(d), []) + train, quiz, held


if __name__ == "__main__":
    out = Path(sys.argv[1])
    train, quiz, held = build(dex())
    assert not any(f"{x}/{y}" in "".join(t for t in train if " into " in t) for p in held for x, y in (p, p[::-1]))
    out.mkdir()
    for name, rows in (("train", train), ("quiz", quiz)):
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print("train lines", len(train), "quiz", len(quiz), "held-out pairs", len(held))