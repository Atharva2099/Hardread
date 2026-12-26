"""Shared battle encoding (v2): one row per Pokemon + field + our 4 move slots. Only information a player can see.
encode(battle) -> flat float32 vector; unpack() splits it into ids and numbers for the network."""
import functools, zlib
import numpy as np
from poke_env.data import GenData
from benchmarks.smogon_bench.players import type_multiplier
from rl.actions import move_slots, switch_slots
G4 = GenData.from_gen(4)
TYPES = ["NORMAL", "FIRE", "WATER", "ELECTRIC", "GRASS", "ICE", "FIGHTING", "POISON", "GROUND", "FLYING", "PSYCHIC", "BUG", "ROCK", "GHOST", "DRAGON", "DARK", "STEEL"]
ST = ["BRN", "FNT", "FRZ", "PAR", "PSN", "SLP", "TOX"]; BO = ["atk", "def", "spa", "spd", "spe", "accuracy", "evasion"]; CAT = ["PHYSICAL", "SPECIAL", "STATUS"]; BS = ["hp", "atk", "def", "spa", "spd", "spe"]
EF = ["SUBSTITUTE", "LEECH_SEED", "CONFUSION", "TAUNT", "ENCORE", "YAWN", "PERISH3", "PERISH2", "PERISH1", "FOCUS_ENERGY", "AQUA_RING", "INGRAIN", "CURSE", "TORMENT", "FLASH_FIRE", "MUST_RECHARGE", "SLOW_START", "MAGNET_RISE"]
SC = ["SPIKES", "TOXIC_SPIKES", "STEALTH_ROCK", "REFLECT", "LIGHT_SCREEN", "SAFEGUARD", "TAILWIND"]; WE = ["RAINDANCE", "SUNNYDAY", "SANDSTORM", "HAIL"]
MV = {m: i + 1 for i, m in enumerate(sorted(G4.moves))}; SP = {s: i + 1 for i, s in enumerate(sorted(G4.pokedex))}
_ab = sorted({"".join(c for c in a.lower() if c.isalnum()) for p in G4.pokedex.values() for a in p.get("abilities", {}).values()}); AB = {a: i + 1 for i, a in enumerate(_ab)}
N_MV, N_SP, N_AB, N_IT = len(MV) + 1, len(SP) + 1, len(AB) + 1, 1002
def item_id(i): return 0 if not i or i == "unknown_item" else 1 + zlib.crc32(i.encode()) % 1001
MI, MF = 3, 8                      # move: ids (move, type, category), numbers
PI, PF = 6, 5 + 1 + 6 + 1 + 7 + len(EF) + 3  # pokemon: ids (species,item,ability,type1,type2,status), numbers
PR = PI + PF + 4 * (MI + MF); FF = len(WE) + 2 * len(SC) + 2 + 1 + 2 + 3; OBS_DIM = 12 * PR + FF + 4 * (MI + MF); OBS_VERSION = "v2-tokens"
@functools.lru_cache(None)
def _m(t, d): return type_multiplier(t, list(d))
def tname(m): return m.type.name if m.type is not None else None
def tys(p): return tuple(t.name for t in p.types if t is not None and t.name in TYPES)
ABSORB = {"levitate": "GROUND", "flashfire": "FIRE", "waterabsorb": "WATER", "dryskin": "WATER", "voltabsorb": "ELECTRIC", "motordrive": "ELECTRIC"}
def eff(t, foe):
    if t not in TYPES or foe is None: return 1.0
    if ABSORB.get(foe.ability or "") == t: return 0.0
    d = tys(foe); return _m(t, d) if d else 1.0
def stat(p, k, own):
    if own and p.stats and p.stats.get(k): return float(p.stats[k])
    b, l = (p.base_stats or {}).get(k, 80), p.level or 80; core = (2 * b + 31 + 21) * l // 100
    return float(core + l + 10 if k == "hp" else core + 5)
def bst(p, k): v = p.boosts.get(k, 0); return (2 + v) / 2 if v >= 0 else 2 / (2 - v)
def maxhp(p, own): return float(p.max_hp) if own and p.max_hp and p.max_hp > 100 else stat(p, "hp", own)
def damage(m, a, d, own):
    """Rough average damage as a fraction of the target's full HP (no items except Life Orb/Choice, no abilities except absorbers)."""
    if d is None or a is None: return 0.0
    t = tname(m); e = eff(t, d); L = a.level or 80; hp = maxhp(d, not own)
    if m.id in ("seismictoss", "nightshade"): return 0.0 if e == 0 else min(L / hp, 2.0)
    bp = m.base_power
    if m.id in ("return", "frustration") or m.id.startswith("return"): bp = 102
    if not bp or e == 0 or m.category.name == "STATUS": return 0.0
    ph = m.category.name == "PHYSICAL"; ka, kd = ("atk", "def") if ph else ("spa", "spd")
    A, D = stat(a, ka, own) * bst(a, ka), stat(d, kd, not own) * bst(d, kd); it = a.item or ""
    if ph and a.status is not None and a.status.name == "BRN" and a.ability != "guts": A *= 0.5
    if (ph and it == "choiceband") or (not ph and it == "choicespecs"): A *= 1.5
    x = ((2 * L / 5 + 2) * bp * A / max(D, 1) / 50 + 2) * e * (1.5 if t in tys(a) else 1.0) * 0.925 * (1.3 if it == "lifeorb" else 1.0)
    try: h = m.expected_hits
    except Exception: h = 1
    return float(min(x * (h or 1) / hp, 2.0))
def speed(p, own):
    s = stat(p, "spe", own) * bst(p, "spe"); s *= 0.25 if p.status is not None and p.status.name == "PAR" else 1; return s * (1.5 if p.item == "choicescarf" else 1)
def _move(m, a, d, own):
    if m is None: return [0.0] * (MI + MF)
    t = tname(m); pp = (m.current_pp / m.max_pp) if m.max_pp else 1.0
    return [MV.get(m.id, 0), TYPES.index(t) + 1 if t in TYPES else 0, CAT.index(m.category.name) + 1, 1.0, m.base_power / 150, float(m.accuracy), m.entry.get("priority", 0) / 5, pp, eff(t, d) / 4, float(a is not None and t in tys(a)), damage(m, a, d, own)]
def _mon(p, own, foe):
    if p is None: return [0.0] * PR
    t = tys(p); act = bool(p.active); s = p.status.name if p.status is not None else None; bs = p.base_stats or {}; ef = {e.name for e in p.effects} if act else ()
    mv = list(p.moves.values())[:4]; inc = max((eff(x, p) for x in tys(foe)), default=1.0) if foe is not None else 1.0
    out = max((damage(m, p, foe, own) for m in mv), default=0.0) if foe is not None and not p.fainted else 0.0
    r = [SP.get(p.species, 0), item_id(p.item), AB.get(p.ability or "", 0), TYPES.index(t[0]) + 1 if t else 0, TYPES.index(t[1]) + 1 if len(t) > 1 else 0, ST.index(s) + 1 if s in ST else 0]
    r += [1.0, float(own), float(act), float(p.fainted), p.current_hp_fraction, (p.level or 80) / 100] + [bs.get(k, 80) / 150 for k in BS] + [speed(p, own) / 400]
    r += [p.boosts.get(k, 0) / 6 if act else 0.0 for k in BO] + [float(e in ef) for e in EF] + [inc / 4, out, min(p.status_counter or 0, 8) / 8]
    for i in range(4): r += _move(mv[i] if i < len(mv) else None, p, foe, own)
    return r
def encode(b):
    me, foe = b.active_pokemon, b.opponent_active_pokemon; bench = switch_slots(b)
    ot = [m for m in b.opponent_team.values() if m is not foe][:5]; rows = [me] + bench + [None] * (5 - len(bench)) + [foe] + ot + [None] * (5 - len(ot)); x = []
    for i, p in enumerate(rows): x += _mon(p, i < 6, foe if i < 6 else me)
    we = {w.name for w in b.weather}; fi = {f.name for f in b.fields}
    x += [float(w in we) for w in WE]
    for sc in (b.side_conditions, b.opponent_side_conditions):
        d = {k.name: v for k, v in sc.items()}; x += [(d[k] / 3 if "SPIKES" in k else 1.0) if k in d else 0.0 for k in SC]
    sp = float(speed(me, True) > speed(foe, False)) if me is not None and foe is not None else 0.5
    x += [float("TRICK_ROOM" in fi), float("GRAVITY" in fi), min(b.turn, 100) / 50, sum(not m.fainted for m in b.team.values()) / 6, (6 - sum(m.fainted for m in b.opponent_team.values())) / 6, float(bool(b.force_switch)), float(bool(b.trapped or b.maybe_trapped)), sp]
    ms = move_slots(b)
    for i in range(4): x += _move(ms[i] if i < len(ms) else None, me, foe, True)
    out = np.array(x, dtype=np.float32); assert out.shape == (OBS_DIM,), (out.shape, OBS_DIM); return out