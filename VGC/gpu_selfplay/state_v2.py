"""State text v2: full type names, both sides' types and levels, speed at the real level, weather, hazards, matchup info.
Only information a Showdown client shows a player (plus type-chart arithmetic on it)."""
from benchmarks.smogon_bench.players import _spe_est, type_multiplier
STATUS = {"BRN": "burned", "PAR": "paralysed", "PSN": "poisoned", "TOX": "badly poisoned", "SLP": "asleep", "FRZ": "frozen", "FNT": "fainted"}
def types(m): return [t.name for t in m.types if t is not None]
def tstr(m): return "/".join(t.title() for t in types(m)) or "unknown type"
def status(m): return STATUS.get(m.status.name, m.status.name.lower()) if m.status is not None else "healthy"
def boosts(m): return ", ".join(f"{k} {v:+d}" for k, v in m.boosts.items() if v) or "none"
def known(x): return x if x and x != "unknown_item" else None
def mult(att, defs):
    try: return type_multiplier(att, defs)
    except Exception: return 1.0
def move(m):
    t = m.type.name.title() if m.type is not None else "?"
    return f"{m.id} ({t}, power {m.base_power})" if m.base_power else f"{m.id} ({t}, {m.category.name.lower()})"
def conds(sc): return ", ".join(f"{k.name.lower().replace('_', ' ')}" + (f" x{v}" if "SPIKES" in k.name else "") for k, v in sc.items()) or "none"
def hp(m): return f"{m.current_hp_fraction * 100:.0f}% HP"
def state_text(b):
    me, foe = b.active_pokemon, b.opponent_active_pokemon
    out = [f"Turn {b.turn}. Weather: {', '.join(w.name.lower() for w in b.weather) or 'none'}.",
           f"Hazards and screens on your side: {conds(b.side_conditions)}. On the opponent's side: {conds(b.opponent_side_conditions)}."]
    if me is not None:
        out += ["", f"YOUR ACTIVE: {me.species}, {tstr(me)}, level {me.level}, {hp(me)}, {status(me)}",
                f"  ability {me.ability or 'unknown'}, item {known(me.item) or 'none'}, stat boosts: {boosts(me)}, speed stat about {_spe_est(me, True)}"]
    if foe is not None:
        out += [f"OPPONENT ACTIVE: {foe.species}, {tstr(foe)}, level {foe.level}, {hp(foe)}, {status(foe)}",
                f"  ability {foe.ability or 'unknown'}, item {known(foe.item) or 'unknown'}, stat boosts: {boosts(foe)}, speed stat about {_spe_est(foe, False)}",
                f"  revealed moves: {', '.join(move(m) for m in foe.moves.values()) or 'none yet'}"]
    out += ["", "YOUR BENCH:"]
    out += [f"- {m.species}, {tstr(m)}, level {m.level}, {hp(m)}, {status(m)}, item {known(m.item) or 'none'}; moves: {', '.join(move(x) for x in m.moves.values())}"
            for m in b.team.values() if not m.active and not m.fainted] or ["- nobody left"]
    seen = [m for m in b.opponent_team.values() if not m.active]
    out += ["", f"OPPONENT BENCH ({6 - len(b.opponent_team)} not yet revealed):"]
    out += [f"- {m.species}, {tstr(m)}, {hp(m)}, {status(m)}; revealed moves: {', '.join(move(x) for x in m.moves.values()) or 'none'}" if not m.fainted
            else f"- {m.species}, fainted" for m in seen] or ["- nobody revealed"]
    return "\n".join(out)
def eff(x): return "no effect" if x == 0 else f"{x:g}x"
def option_text(b, o, is_move):
    me, foe = b.active_pokemon, b.opponent_active_pokemon; ft = types(foe) if foe is not None else []
    if is_move:
        t = o.type.name if o.type is not None else None
        if not o.base_power: return f"use {o.id} ({(t or '?').title()}, {o.category.name.lower()} move without fixed power)"
        stab = ", same-type bonus" if me is not None and t in types(me) else ""
        acc = "" if o.accuracy >= 1 else f", {o.accuracy * 100:.0f}% accurate"
        return f"use {o.id} ({t.title()}, {o.category.name.lower()}, power {o.base_power}{acc}{stab}, {eff(mult(t, ft))} against the opponent)"
    inc = max((mult(t, types(o)) for t in ft), default=1.0)
    best = max((mult(m.type.name, ft) for m in o.moves.values() if m.base_power and m.type is not None), default=0)
    return f"switch to {o.species} ({tstr(o)}, {hp(o)}; opponent's types hit it for up to {eff(inc)}; its best attack hits for {eff(best)})"