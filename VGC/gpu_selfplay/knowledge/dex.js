// Read only the built, pinned Showdown Dex. Resolve generation-specific text too.
const path = require('path');
const {Dex, toID} = require(path.resolve(__dirname, '../../benchmarks/smogon_bench/.showdown/dist/sim'));
const d = Dex.mod('gen4');
const all = kind => d[kind].all().filter(x => x.gen <= 4 && !x.isNonstandard);
const types = all('types');
const table = (kind, fn) => Object.fromEntries(all(kind).map(x => [x.id, fn(x)]));
const effect = x => d.text.get(x).shortDesc;
const moves = table('moves', x => ({
    type: x.id === 'hiddenpower' ? 'variable' : x.type,
    category: x.category, power: x.basePower,
    accuracy: x.accuracy === true ? 'no check' : `${x.accuracy}%`, effect: effect(x),
}));
const species = table('species', x => ({
    types: x.types, stats: x.baseStats, abilities: Object.values(x.abilities).map(toID),
}));
const chart = Object.fromEntries(types.map(x => [x.name, Object.fromEntries(types.map(y =>
    [y.name, [1, 2, 0.5, 0][y.damageTaken[x.name] || 0]]))]));
console.log(JSON.stringify({species, moves, items: table('items', effect),
    abilities: table('abilities', effect), chart}));

