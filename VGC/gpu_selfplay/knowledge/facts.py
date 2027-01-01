"""Emit one fact or four-way question per line. No battle dependencies."""
import argparse, json, random, subprocess
from pathlib import Path

HERE = Path(__file__).parent


def dex():
    return json.loads(subprocess.check_output(["node", HERE / "dex.js"]))


def questions(d, quiz=False):
    rng = random.Random(9 if quiz else 8)
    types = list(d["chart"])
    pairs = []
    for name, p in d["species"].items():
        pairs.append((f"Name the primary type of {name}." if quiz else f"What is {name}'s first type?",
                      p["types"][0], types))
    for name, m in d["moves"].items():
        if m["type"] in types:
            pairs.append((f"{name} belongs to which move type?" if quiz else f"What type is the move {name}?",
                          m["type"], types))
    for attack, row in d["chart"].items():
        for defense, mult in row.items():
            pairs.append((f"{defense} alone defends against {attack}. Type multiplier?" if quiz else
                          f"How much does {attack} do against pure {defense} by typing alone?",
                          str(mult), ["0", "0.5", "1", "2"]))
    rng.shuffle(pairs)
    if quiz:
        pairs = pairs[:256]
    positions = list(range(4)) * ((len(pairs) + 3) // 4)
    rng.shuffle(positions)
    for i, (q, correct, pool) in enumerate(pairs):
        options = rng.sample([x for x in pool if x != correct], 3)
        options.insert(positions[i], correct)
        yield q + "\n" + "\n".join(f"{c} {x}" for c, x in zip("ABCD", options)) + "\nAnswer:\n", "ABCD"[positions[i]]


def corpus(d, wrong=False):
    if wrong:
        rng = random.Random(5)
        d = {k: dict(v) for k, v in d.items()}
        for table in d.values():
            keys = list(table)
            rng.shuffle(keys)
            table.update(dict(zip(keys, [table[k] for k in keys[1:] + keys[:1]])))
    groups = [[] for _ in range(6)]
    for n, p in d["species"].items():
        stats = " ".join(f"{k} {v}" for k, v in p["stats"].items())
        groups[0].append(f"{n}: {'/'.join(p['types'])}. Base stats: {stats}. Abilities: {', '.join(p['abilities'])}.")
    for n, m in d["moves"].items():
        groups[1].append(f"{n}: {m['type']} {m['category']}, base power {m['power']}, accuracy {m['accuracy']}. {m['effect']}")
    for i, k in enumerate(("items", "abilities"), 2):
        groups[i] = [f"{'item' if i == 2 else 'ability'} {n}: {effect}" for n, effect in d[k].items()]
    for attack, row in d["chart"].items():
        groups[4].extend(f"{attack} vs pure {defense}: {mult}x by type." for defense, mult in row.items())
    groups[5] = [q + a for q, a in questions(d)]
    return groups


def samples(groups):
    rng = random.Random(42)
    return "\n\n".join(s for group, n in zip(groups, (4, 4, 3, 2, 3, 4)) for s in rng.sample(group, n)) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--wrong", action="store_true")
    a = p.parse_args()
    data = dex()
    groups = corpus(data, a.wrong)
    a.out.mkdir()
    for name, records in [("train", sum(groups, [])), ("quiz", list(questions(data, True)))]:
        with (a.out / f"{name}.jsonl").open("x") as f:
            for record in records:
                print(json.dumps(record), file=f)
    (a.out / "samples.txt").write_text(samples(groups))
    (a.out / "items.json").write_text(json.dumps(sorted(data["items"])))
    print("Group sizes", list(map(len, groups)))

