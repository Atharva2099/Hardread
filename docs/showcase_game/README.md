# Showcase game: qwen beats Foul Play

**TLDR:** qwen (Qwen3-0.6B, `qw5_06b_net3m`) beat Foul Play in 26 turns with one Pokémon left. Foul Play had 1 second per move. All the notable luck went to Foul Play: three critical hits, a poisoning and a qwen miss, against none for qwen.

**This game was picked.** It is one of qwen's 104 wins in a 200-game run (52.2%, 95% range 45.4–59.1; job 58551). The win rate says how strong qwen is. This game only shows what a good win looks like.

## Luck count

| Event | Helped qwen | Helped Foul Play |
|---|---:|---:|
| Critical hits | 0 | 3 (turns 9, 18, 22) |
| Missed attacks | 0 | 1 (turn 12, qwen's Stone Edge) |
| Status from an attack's side effect | 0 | 1 (turn 1, poison) |

Each critical hit cost qwen a Pokémon that would probably have lived: Mesprit from full HP, Pelipper, and Hippowdon from 84%. "Probably" is based on earlier hits and qwen's own damage estimates, not an exact calculation.

Not measured: which side got the better random team, and normal variation in damage.

## Key moments

| Turns | What qwen did | Why it was good |
|---|---|---|
| 3–6 | Switched Regirock into Castform's Return, then won the exchange with three Stone Edges | Regirock resists Return, and qwen took the first knockout |
| 7–8 | Switched to Mesprit against Primeape | It resists Fighting moves and threatened a near-knockout, so Foul Play switched out and lost its Bulk Up boosts |
| 10–14 | Hit Froslass with Toxic as it switched in, then moved between Regirock and Pelipper | Poison and sandstorm wore it down, and Surf finished it |
| 15–18 | Healed Pelipper three times, then attacked with Surf | Pelipper took Nidoqueen from 100% to 21% despite a critical hit; Shaymin finished it |
| 21 | Gave up Regirock, already at 21% | It kept Shaymin healthy, and Shaymin won the game |
| 23 | Used Sucker Punch with Cacturne | Primeape was faster and hits Cacturne super effectively. Sucker Punch goes first, but only works if the opponent attacks. It did |
| 24–26 | Superpower took Miltank from 100% to 7%, then Shaymin finished the job | Miltank healed to 57%, Seed Flare cut it to 6%, and sandstorm took the rest |

qwen was not perfect. On turns 15–17 it was close to evenly split between healing and attacking, and it chose the replacement Pokémon on turn 9 with only 37% preference. This was also a close game, not a big comeback: Foul Play's own win estimate stayed between 22% and 61% until turn 25.

## Full transcript

Percentages after "qwen's options" are how strongly it preferred each move. "Foul Play's win estimate" is what Foul Play thought its own chance of winning was, before choosing its move that turn.

### Start

```text
Nidoqueen [Foul Play] switched in: HP 100%
Cacturne [qwen] switched in: HP 100%
```

### Turn 1

- qwen's options: **switch to Pelipper 38%**, switch to Hippowdon 31%, swordsdance 26%
- Foul Play's win estimate: 53%

```text
Pelipper [qwen] switched in: HP 100%
Nidoqueen [Foul Play] used Sludge Bomb on Pelipper [qwen]
  Pelipper [qwen] HP 100% -> 66% (-34)
  Pelipper [qwen] is now poisoned
  Pelipper [qwen] HP 66% -> 72% (+6) (item: Leftovers)
  Pelipper [qwen] HP 72% -> 60% (-12) (psn)
```

### Turn 2

- qwen's options: **roost 62%**, surf (est. 76% damage) 38%
- Foul Play's win estimate: 49%

```text
Castform [Foul Play] switched in: HP 100%
Pelipper [qwen] used Roost
  Pelipper [qwen] HP 60% -> 100% (+40)
  Pelipper [qwen]: singleturn move: Roost
  Pelipper [qwen] HP 100% -> 88% (-12) (psn)
```

### Turn 3

- qwen's options: **switch to Regirock 90%**, switch to Hippowdon 4%, toxic 4%
- Foul Play's win estimate: 61%

```text
Regirock [qwen] switched in: HP 100%
Castform [Foul Play] used Return on Regirock [qwen]
  Regirock [qwen] HP 100% -> 89% (-11), not very effective
  Regirock [qwen] HP 89% -> 96% (+7) (item: Leftovers)
```

### Turn 4

- qwen's options: **stoneedge (est. 40% damage) 59%**, earthquake (est. 27% damage) 16%, toxic 12%
- Foul Play's win estimate: 48%

```text
Castform [Foul Play] used Ice Beam on Regirock [qwen]
  Regirock [qwen] HP 96% -> 73% (-23)
Regirock [qwen] used Stone Edge on Castform [Foul Play]
  Castform [Foul Play] HP 100% -> 58% (-42)
  Castform [Foul Play] HP 58% -> 64% (+6) (item: Leftovers)
  Regirock [qwen] HP 73% -> 79% (+6) (item: Leftovers)
```

### Turn 5

- qwen's options: **stoneedge (est. 40% damage) 77%**, earthquake (est. 27% damage) 14%, toxic 5%
- Foul Play's win estimate: 43%

```text
Castform [Foul Play] used Ice Beam on Regirock [qwen]
  Regirock [qwen] HP 79% -> 55% (-24)
Regirock [qwen] used Stone Edge on Castform [Foul Play]
  Castform [Foul Play] HP 64% -> 27% (-37)
  Castform [Foul Play] HP 27% -> 33% (+6) (item: Leftovers)
  Regirock [qwen] HP 55% -> 62% (+7) (item: Leftovers)
```

### Turn 6

- qwen's options: **stoneedge (est. 40% damage) 93%**, earthquake (est. 27% damage) 5%
- Foul Play's win estimate: 49%

```text
Castform [Foul Play] used Ice Beam on Regirock [qwen]
  Regirock [qwen] HP 62% -> 38% (-24)
Regirock [qwen] used Stone Edge on Castform [Foul Play]
  Castform [Foul Play] HP 33% -> 0% (-33)
  Castform [Foul Play] fainted
  Regirock [qwen] HP 38% -> 44% (+6) (item: Leftovers)
Primeape [Foul Play] switched in: HP 100%
```

### Turn 7

- qwen's options: **switch to Mesprit 73%**, switch to Hippowdon 13%, explosion (est. 98% damage) 11%
- Foul Play's win estimate: 58%

```text
Mesprit [qwen] switched in: HP 100%
Primeape [Foul Play] used Bulk Up
  Primeape [Foul Play] Attack +1
  Primeape [Foul Play] Defense +1
```

### Turn 8

- qwen's options: **psychic (est. 95% damage) 85%**, switch to Regirock 4%, icebeam (est. 34% damage) 4%
- Foul Play's win estimate: 22%

```text
Scyther [Foul Play] switched in: HP 100%
Mesprit [qwen] used Psychic on Scyther [Foul Play]
  Scyther [Foul Play] HP 100% -> 52% (-48)
```

### Turn 9

- qwen's options: **psychic (est. 48% damage) 47%**, switch to Hippowdon 28%, switch to Regirock 13%
- qwen's options (choosing a replacement): **switch to Hippowdon 37%**, switch to Shaymin 28%, switch to Pelipper 26%
- Foul Play's win estimate: 51%

```text
Mesprit [qwen] used Psychic on Scyther [Foul Play]
  Scyther [Foul Play] HP 52% -> 6% (-46)
Scyther [Foul Play] used Bug Bite on Mesprit [qwen]
  Mesprit [qwen] HP 100% -> 0% (-100), critical hit, super effective
  Mesprit [qwen] fainted
  Scyther [Foul Play] HP 6% -> 0% (-6) (item: Life Orb)
  Scyther [Foul Play] fainted
Miltank [Foul Play] switched in: HP 100%
Hippowdon [qwen] switched in: HP 100%
  Weather: Sandstorm (ability: Sand Stream)
```

### Turn 10

- qwen's options: **toxic 47%**, switch to Regirock 32%, earthquake (est. 34% damage) 16%
- Foul Play's win estimate: 38%

```text
Froslass [Foul Play] switched in: HP 100%
Hippowdon [qwen] used Toxic on Froslass [Foul Play]
  Froslass [Foul Play] is now badly poisoned
  Sandstorm continues
  Froslass [Foul Play] HP 100% -> 94% (-6) (Sandstorm)
  Froslass [Foul Play] HP 94% -> 100% (+6) (item: Leftovers)
  Froslass [Foul Play] HP 100% -> 94% (-6) (psn)
```

### Turn 11

- qwen's options: **switch to Regirock 47%**, stoneedge (est. 75% damage) 25%, switch to Pelipper 14%
- Foul Play's win estimate: 46%

```text
Regirock [qwen] switched in: HP 44%
Froslass [Foul Play] used Ice Beam on Regirock [qwen]
  Regirock [qwen] HP 44% -> 26% (-18)
  Sandstorm continues
  Froslass [Foul Play] HP 94% -> 88% (-6) (Sandstorm)
  Froslass [Foul Play] HP 88% -> 94% (+6) (item: Leftovers)
  Froslass [Foul Play] HP 94% -> 82% (-12) (psn)
  Regirock [qwen] HP 26% -> 32% (+6) (item: Leftovers)
```

### Turn 12

- qwen's options: **stoneedge (est. 113% damage) 91%**, switch to Pelipper 4%, earthquake (est. 38% damage) 4%
- Foul Play's win estimate: 39%

```text
Froslass [Foul Play] used Ice Beam on Regirock [qwen]
  Regirock [qwen] HP 32% -> 15% (-17)
Regirock [qwen] used Stone Edge on Froslass [Foul Play] (missed)
  Regirock [qwen] missed
  Sandstorm continues
  Froslass [Foul Play] HP 82% -> 76% (-6) (Sandstorm)
  Froslass [Foul Play] HP 76% -> 82% (+6) (item: Leftovers)
  Froslass [Foul Play] HP 82% -> 63% (-19) (psn)
  Regirock [qwen] HP 15% -> 21% (+6) (item: Leftovers)
```

### Turn 13

- qwen's options: **switch to Pelipper 72%**, stoneedge (est. 113% damage) 22%, earthquake (est. 38% damage) 3%
- Foul Play's win estimate: 39%

```text
Pelipper [qwen] switched in: HP 88% psn
Froslass [Foul Play] used Spikes on Pelipper [qwen]
  Spikes set on qwen's side
  Sandstorm continues
  Froslass [Foul Play] HP 63% -> 57% (-6) (Sandstorm)
  Pelipper [qwen] HP 88% -> 82% (-6) (Sandstorm)
  Froslass [Foul Play] HP 57% -> 63% (+6) (item: Leftovers)
  Froslass [Foul Play] HP 63% -> 39% (-24) (psn)
  Pelipper [qwen] HP 82% -> 88% (+6) (item: Leftovers)
  Pelipper [qwen] HP 88% -> 76% (-12) (psn)
```

### Turn 14

- qwen's options: **surf (est. 54% damage) 59%**, airslash (est. 43% damage) 19%, roost 16%
- Foul Play's win estimate: 50%

```text
Froslass [Foul Play] used Spikes on Pelipper [qwen]
  Spikes set on qwen's side
Pelipper [qwen] used Surf on Froslass [Foul Play]
  Froslass [Foul Play] HP 39% -> 0% (-39)
  Froslass [Foul Play] fainted
  Sandstorm continues
  Pelipper [qwen] HP 76% -> 70% (-6) (Sandstorm)
  Pelipper [qwen] HP 70% -> 76% (+6) (item: Leftovers)
  Pelipper [qwen] HP 76% -> 64% (-12) (psn)
Nidoqueen [Foul Play] switched in: HP 100%
```

### Turn 15

- qwen's options: **roost 62%**, surf (est. 76% damage) 37%
- Foul Play's win estimate: 52%

```text
Nidoqueen [Foul Play] used Sludge Bomb on Pelipper [qwen]
  Pelipper [qwen] HP 64% -> 28% (-36)
Pelipper [qwen] used Roost
  Pelipper [qwen] HP 28% -> 78% (+50)
  Pelipper [qwen]: singleturn move: Roost
  Sandstorm continues
  Pelipper [qwen] HP 78% -> 72% (-6) (Sandstorm)
  Pelipper [qwen] HP 72% -> 78% (+6) (item: Leftovers)
  Pelipper [qwen] HP 78% -> 66% (-12) (psn)
```

### Turn 16

- qwen's options: **roost 59%**, surf (est. 76% damage) 40%
- Foul Play's win estimate: 53%

```text
Nidoqueen [Foul Play] used Sludge Bomb on Pelipper [qwen]
  Pelipper [qwen] HP 66% -> 33% (-33)
Pelipper [qwen] used Roost
  Pelipper [qwen] HP 33% -> 83% (+50)
  Pelipper [qwen]: singleturn move: Roost
  Sandstorm continues
  Pelipper [qwen] HP 83% -> 77% (-6) (Sandstorm)
  Pelipper [qwen] HP 77% -> 83% (+6) (item: Leftovers)
  Pelipper [qwen] HP 83% -> 71% (-12) (psn)
```

### Turn 17

- qwen's options: **roost 51%**, surf (est. 76% damage) 48%
- Foul Play's win estimate: 52%

```text
Nidoqueen [Foul Play] used Sludge Bomb on Pelipper [qwen]
  Pelipper [qwen] HP 71% -> 35% (-36)
Pelipper [qwen] used Roost
  Pelipper [qwen] HP 35% -> 85% (+50)
  Pelipper [qwen]: singleturn move: Roost
  Sandstorm continues
  Pelipper [qwen] HP 85% -> 79% (-6) (Sandstorm)
  Pelipper [qwen] HP 79% -> 85% (+6) (item: Leftovers)
  Pelipper [qwen] HP 85% -> 73% (-12) (psn)
```

### Turn 18

- qwen's options: **surf (est. 76% damage) 51%**, roost 48%
- qwen's options (choosing a replacement): **switch to Shaymin 90%**, switch to Hippowdon 8%, switch to Cacturne 2%
- Foul Play's win estimate: 51%

```text
Nidoqueen [Foul Play] used Sludge Bomb on Pelipper [qwen]
  Pelipper [qwen] HP 73% -> 4% (-69), critical hit
Pelipper [qwen] used Surf on Nidoqueen [Foul Play]
  Nidoqueen [Foul Play] HP 100% -> 21% (-79), super effective
  Sandstorm continues
  Pelipper [qwen] HP 4% -> 0% (-4) (Sandstorm)
  Pelipper [qwen] fainted
  Nidoqueen [Foul Play] HP 21% -> 28% (+7) (item: Black Sludge)
Shaymin [qwen] switched in: HP 100%
  Shaymin [qwen] HP 100% -> 84% (-16) (Spikes)
```

### Turn 19

- qwen's options: **seedflare (est. 41% damage) 93%**, leechseed 5%
- Foul Play's win estimate: 44%

```text
Shaymin [qwen] used Seed Flare on Nidoqueen [Foul Play]
  Nidoqueen [Foul Play] HP 28% -> 0% (-28)
  Nidoqueen [Foul Play] fainted
  Sandstorm continues
  Shaymin [qwen] HP 84% -> 78% (-6) (Sandstorm)
  Shaymin [qwen] HP 78% -> 84% (+6) (item: Leftovers)
Primeape [Foul Play] switched in: HP 100%
```

### Turn 20

- qwen's options: **seedflare (est. 56% damage) 55%**, switch to Regirock 22%, switch to Hippowdon 11%
- Foul Play's win estimate: 59%

```text
Primeape [Foul Play] used Bulk Up
  Primeape [Foul Play] Attack +1
  Primeape [Foul Play] Defense +1
Shaymin [qwen] used Seed Flare on Primeape [Foul Play]
  Primeape [Foul Play] HP 100% -> 49% (-51)
  Sandstorm continues
  Primeape [Foul Play] HP 49% -> 43% (-6) (Sandstorm)
  Shaymin [qwen] HP 84% -> 78% (-6) (Sandstorm)
  Shaymin [qwen] HP 78% -> 84% (+6) (item: Leftovers)
```

### Turn 21

- qwen's options: **switch to Regirock 50%**, airslash (est. 47% damage) 22%, seedflare (est. 56% damage) 21%
- qwen's options (choosing a replacement): **switch to Hippowdon 65%**, switch to Cacturne 30%, switch to Shaymin 5%
- Foul Play's win estimate: 58%

```text
Regirock [qwen] switched in: HP 21%
  Regirock [qwen] HP 21% -> 5% (-16) (Spikes)
Primeape [Foul Play] used Close Combat on Regirock [qwen]
  Regirock [qwen] HP 5% -> 0% (-5), super effective
  Primeape [Foul Play] Defense -1
  Primeape [Foul Play] Sp. Def -1
  Regirock [qwen] fainted
  Primeape [Foul Play] HP 43% -> 33% (-10) (item: Life Orb)
  Sandstorm continues
  Primeape [Foul Play] HP 33% -> 27% (-6) (Sandstorm)
Hippowdon [qwen] switched in: HP 100%
  Hippowdon [qwen] HP 100% -> 84% (-16) (Spikes)
```

### Turn 22

- qwen's options: **earthquake (est. 59% damage) 72%**, slackoff 17%, stoneedge (est. 20% damage) 4%
- qwen's options (choosing a replacement): **switch to Cacturne 85%**, switch to Shaymin 15%
- Foul Play's win estimate: 28%

```text
Primeape [Foul Play] used Close Combat on Hippowdon [qwen]
  Hippowdon [qwen] HP 84% -> 0% (-84), critical hit
  Primeape [Foul Play] Defense -1
  Primeape [Foul Play] Sp. Def -1
  Hippowdon [qwen] fainted
  Primeape [Foul Play] HP 27% -> 17% (-10) (item: Life Orb)
  Sandstorm continues
  Primeape [Foul Play] HP 17% -> 11% (-6) (Sandstorm)
Cacturne [qwen] switched in: HP 100%
  Cacturne [qwen] HP 100% -> 84% (-16) (Spikes)
```

### Turn 23

- qwen's options: **suckerpunch (est. 60% damage) 73%**, swordsdance 15%, seedbomb (est. 120% damage) 8%
- Foul Play's win estimate: 43%

```text
Cacturne [qwen] used Sucker Punch on Primeape [Foul Play]
  Primeape [Foul Play] HP 11% -> 0% (-11), not very effective
  Primeape [Foul Play] fainted
  Cacturne [qwen] HP 84% -> 74% (-10) (item: Life Orb)
  Sandstorm continues
Miltank [Foul Play] switched in: HP 100%
```

### Turn 24

- qwen's options: **superpower (est. 93% damage) 69%**, swordsdance 29%, switch to Shaymin 1%
- Foul Play's win estimate: 23%

```text
Miltank [Foul Play] used Body Slam on Cacturne [qwen]
  Cacturne [qwen] HP 74% -> 41% (-33)
Cacturne [qwen] used Superpower on Miltank [Foul Play]
  Miltank [Foul Play] HP 100% -> 7% (-93), super effective
  Cacturne [qwen] Attack -1
  Cacturne [qwen] Defense -1
  Cacturne [qwen] HP 41% -> 31% (-10) (item: Life Orb)
  Sandstorm continues
  Miltank [Foul Play] HP 7% -> 1% (-6) (Sandstorm)
  Miltank [Foul Play] HP 1% -> 7% (+6) (item: Leftovers)
```

### Turn 25

- qwen's options: **superpower (est. 62% damage) 84%**, seedbomb (est. 32% damage) 7%, swordsdance 6%
- Foul Play's win estimate: 7%

```text
Miltank [Foul Play] used Body Slam on Cacturne [qwen]
  Cacturne [qwen] HP 31% -> 0% (-31)
  Cacturne [qwen] fainted
  Sandstorm continues
  Miltank [Foul Play] HP 7% -> 1% (-6) (Sandstorm)
  Miltank [Foul Play] HP 1% -> 7% (+6) (item: Leftovers)
Shaymin [qwen] switched in: HP 84%
  Shaymin [qwen] HP 84% -> 67% (-17) (Spikes)
```

### Turn 26

- qwen's options: **seedflare (est. 48% damage) 48%**, leechseed 48%, substitute 3%
- Foul Play's win estimate: 6%

```text
Miltank [Foul Play] used Milk Drink
  Miltank [Foul Play] HP 7% -> 57% (+50)
Shaymin [qwen] used Seed Flare on Miltank [Foul Play]
  Miltank [Foul Play] HP 57% -> 6% (-51)
  Miltank [Foul Play] Sp. Def -2
  Sandstorm continues
  Miltank [Foul Play] HP 6% -> 0% (-6) (Sandstorm)
  Shaymin [qwen] HP 67% -> 61% (-6) (Sandstorm)
  Miltank [Foul Play] fainted
qwen wins
```
