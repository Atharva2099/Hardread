"""Tables that turn engine ids into tokens.py ids. Run in the poke-env environment: obs_tables.py <gen4.json> <out.json>"""
import json, sys
import tokens as T
from poke_env.environment.move import Move
G = json.load(open(sys.argv[1])); g = T.G4; TY = T.TYPES; ti = lambda n: TY.index(n.upper()) + 1 if n.upper() in TY else 0; dx = g.pokedex; z = {}
nid = lambda a: "".join(c for c in a.lower() if c.isalnum()); sp = [dx.get(s) for s in G["species"]]; miss = [s for s, d in zip(G["species"], sp) if d is None]; print("species missing", miss)
abil = lambda d: [nid(a) for a in d["abilities"].values()] if d else []; ai = {a: i for i, a in enumerate(G["abilities"])}
z["sp_id"] = [T.SP.get(s, 0) for s in G["species"]]; z["sp_base"] = [[d["baseStats"][k] for k in T.BS] if d else [80] * 6 for d in sp]; z["sp_types"] = [([ti(t) for t in d["types"]] + [0])[:2] if d else [0, 0] for d in sp]
z["sp_single"] = [ai.get(abil(d)[0], 0) if len(abil(d)) == 1 else 0 for d in sp]; z["sp_trap"] = [[int(a in abil(d)) for a in ("shadowtag", "arenatrap", "magnetpull")] for d in sp]
z["ab_id"] = [T.AB.get("", 0)] + [T.AB.get(a, 0) for a in G["abilities"][1:]]; z["it_id"] = [0] + [T.item_id(i) for i in G["items"][1:]]; z["ab_absorb"] = [ti(T.ABSORB.get(a, "?")) for a in G["abilities"]]
ids = [m["id"] for m in G["moves"]]; ids2 = ids + ["hiddenpower" + t.lower() for t in G["types"]] + ["recharge"]; z["hp_first"] = len(ids); z["recharge"] = len(ids2) - 1; R = {k: [] for k in ("mv_id", "mv_type", "mv_cat", "mv_num")}
for m in ids2:
    try: x = Move(m, gen=4); e = x.entry
    except Exception: x = None
    if x is None or m in ("none", ""): print("no move", m); [R[k].append(0) for k in ("mv_id", "mv_type", "mv_cat")]; R["mv_num"].append([0, 1, 0, 1]); continue
    try: h = x.expected_hits
    except Exception: h = 1
    R["mv_id"].append(T.MV.get(x.id, 0)); R["mv_type"].append(ti(T.tname(x))); R["mv_cat"].append(T.CAT.index(x.category.name) + 1); R["mv_num"].append([x.base_power, float(x.accuracy), e.get("priority", 0) / 5, h or 1])
z |= R; z["chart"] = [[1.0] * 18] + [[1.0] + [float(T._m(t, (d,))) for d in TY] for t in TY]; z["type_map"] = [ti(t) for t in G["types"]] + [0, 0]
json.dump(z, open(sys.argv[2], "w")); print("tables", len(ids), len(G["species"]), G["types"])