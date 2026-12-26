"""State text v3 for Qwen: same facts as tokens.encode, in words."""
from tokens import BO, EF, SC, damage, eff, speed, tname, tys
from rl.actions import N_MOVE_SLOTS
STN = {"BRN": "burned", "PAR": "paralysed", "PSN": "poisoned", "TOX": "badly poisoned", "SLP": "asleep", "FRZ": "frozen", "FNT": "fainted"}
def ts(p): return "/".join(t.title() for t in tys(p)) or "unknown type"
def it(p, own): return p.item if p.item and p.item != "unknown_item" else ("no item" if own else "item unknown")
def head(p, own): return f"{p.species} ({ts(p)}, L{p.level}, {p.current_hp_fraction * 100:.0f}% HP{', ' + STN.get(p.status.name, '') if p.status is not None else ''}, {it(p, own)}, {p.ability or 'ability unknown'})"
def mv(m, a, d, own):
    t = (tname(m) or "?").title()
    if m.category.name == "STATUS": return f"{m.id} ({t}, status)"
    x = damage(m, a, d, own); return f"{m.id} ({t}, {m.category.name.lower()}, power {m.base_power or 'varies'}" + (f", about {x * 100:.0f}% of target's HP)" if x or eff(tname(m), d) == 0 else ")")
def extra(p):
    b = [f"{k} {v:+d}" for k, v in p.boosts.items() if v]; e = [x.name.lower().replace("_", " ") for x in p.effects if x.name in EF]; return ("; boosts " + ", ".join(b) if b else "") + ("; " + ", ".join(e) if e else "")
def sc(d): return ", ".join(k.name.lower().replace("_", " ") + (f" x{v}" if "SPIKES" in k.name else "") for k, v in d.items() if k.name in SC) or "none"
def state(b):
    me, foe = b.active_pokemon, b.opponent_active_pokemon; o = [f"Turn {b.turn}. Weather: {', '.join(w.name.lower() for w in b.weather) or 'none'}. Your side: {sc(b.side_conditions)}. Opponent's side: {sc(b.opponent_side_conditions)}."]
    if me is not None: o.append(f"YOUR ACTIVE: {head(me, True)}{extra(me)}")
    if foe is not None:
        o.append(f"OPPONENT ACTIVE: {head(foe, False)}{extra(foe)}"); o.append("  its known moves: " + (", ".join(mv(m, foe, me, False) for m in foe.moves.values()) or "none yet"))
        if me is not None: o.append("  " + ("You are probably faster." if speed(me, True) > speed(foe, False) else "The opponent is probably faster."))
    o.append("OPPONENT BENCH: " + ("; ".join(f"{head(m, False)} knows {', '.join(m.moves) or '?'}" if not m.fainted else f"{m.species} fainted" for m in b.opponent_team.values() if m is not foe) or "nobody seen") + f". {6 - len(b.opponent_team)} unseen.")
    return "\n".join(o)
def option(b, a, o):
    me, foe = b.active_pokemon, b.opponent_active_pokemon
    if a < N_MOVE_SLOTS: return "use " + mv(o, me, foe, True)
    inc = max((eff(t, o) for t in tys(foe)), default=1) if foe is not None else 1; best = max(((damage(m, o, foe, True), m.id) for m in o.moves.values()), default=(0, "none"))
    return f"switch to {head(o, True)}; takes up to {inc:g}x from its types; best attack {best[1]} about {best[0] * 100:.0f}%"