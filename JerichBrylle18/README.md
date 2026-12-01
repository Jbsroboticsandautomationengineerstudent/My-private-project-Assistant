# JerichBrylle 18 (JB-18.04)

A human-like, personality-driven UCI chess engine written in plain Python.
No neural network and no other engine inside: every move comes from a mathematical portrait of its
creator, Brylle (born July 18, 2003), a Filipino robotics student in Thailand.

It plays like a person, not like a machine:

- **His own openings** - knows all 3,865 named opening lines, but walks them in his own taste
  (sharp gambits on Fischer days, quiet systems on Carlsen days, rare sidelines on Sindarov days)
  and often leaves theory on purpose.
- **Calculates like a player** - checks captures, checks and threats ahead until the position is
  quiet (principal-variation search with null move and late-move reductions), during his own
  human thinking time; real endgame technique (pawn races, mating a bare king, drawn endings).
- **Personality world model** - eight terms (control, value arbitrage, psychological pressure, flow,
  system gaps, faith under pressure, first-mover initiative, quiet "dark-humble" moves) re-rank the
  sound candidates.
- **The Jerich Gambit** - his signature system for both colours: a quiet Italian that suddenly
  offers the b-pawn or the centre as White, the Smith-Morra pawn against the Sicilian, the
  Two Knights knight leap and the queenside (Benko) pawn as Black. 143 prepared positions, each
  checked for soundness; he plays it on most days, not every game.
- **A human brain** - feelings (confidence, frustration that his faith lets go of, fear, excitement),
  one plan held over several moves, a read of his opponent's style and clock, tunnel-vision slips,
  fatigue in long games, an ego that plays for the win, and a different master's inspiration each
  game (Morphy, Tal, Alekhine, Kasparov, Fischer, Carlsen, Caruana) measured from 21,556 of their games.
- **Signature traps** - rarely leaves a piece hanging on purpose, only when he has calculated it is poisoned.
- **Human rhythm** - moods change from game to game, focus drifts, he sometimes overlooks things,
  and he thinks longer in hard positions and plays fast in obvious ones.
- **Master knowledge** - a master opening book from 21,573 games of Carlsen, Caruana, Kasparov, Fischer,
  Alekhine, Tal and Morphy (how deep he knows it follows his tier), and a *master instinct* learned
  from 186,050 of their moves, opening to endgame: it predicts the master's exact move 23% of the time
  in the middlegame and 28% in the endgame (random: 3-5%) and leans his choice among playable moves.
- **Learns** - remembers every game: opening results, and moves that went wrong in an exact position.
- **Explains every move** - `info string JB18 Nf3 | knows it: ... | psych +0.82 ...`

## Strength (measured against Stockfish 16 with its UCI_Elo limit)

| Tier | Time control | Strength on Stockfish's UCI_Elo scale |
|---|---|---|
| Master (default) | blitz 3+0 | ≈ 2395 (95 % CI 2280-2510) |
| Master (default) | bullet 1+0 | ≈ 2220 (95 % CI 2085-2355) |

Tiers Novice, Class E, D, C, B, A and Expert are calibrated so his average error per move matches
real rated players in that band (see SPEC D-43). Not a Chess.com or FIDE rating. Details:
[VERIFICATION.md](VERIFICATION.md).

## The fast core

His calculation (the look-ahead) also exists as a small C++ program in `core/` (prebuilt for
Windows and Linux; build notes in [core/BUILD.md](core/BUILD.md)). It gives the same answers as the
Python version - same evaluation, same rules - about 80× faster. His personality, openings, the
Jerich Gambit, moods and timing stay in Python. If the core is missing he simply calculates in Python.

## Install

1. Install Python 3.9 or newer.
2. `pip install python-chess numpy`
3. Download this repository (green **Code → Download ZIP**, or a file from Releases) and unzip it.

## Use it in a chess GUI (En Croissant, Cute Chess, Arena, BanksiaGUI, ...)

**Easiest (Windows):** download `JerichBrylle18-Engine.zip` from the Releases page, unzip, and add
`JB18.exe` as a UCI engine. Python is bundled - nothing to install.

From source:

- **Windows:** command = `JB18.exe` (needs Python 3 with `chess` and `numpy`; it installs them on first run)
- **macOS / Linux:** command = `python3 jerichbrylle18.py`
- Working directory = the unzipped folder

Always play with a time control (for example 5 min + 3 s). With an infinite time control the
engine waits for `stop`, like any UCI engine on `go infinite`.

## UCI options

| Option | Default | What it does |
|---|---|---|
| `Strength_Preset` | Master | Novice / Class_E / Class_D / Class_C / Class_B / Class_A / Expert / Master / Custom |
| `Target_ELO` | 1987 | raw strength dial 400-2800, used only when Strength_Preset = Custom |
| `Personality_Mode` | DarkHumble_Observer | also Thrift_Arbitrage, Skate_Flow, Faith_Resilient, GM_Hybrid |
| `Fischer_Blend` / `Carlsen_Blend` / `Sindarov_Blend` | 33 / 34 / 33 | style mix |
| `Session_Mood_Drift` | 100 | how much his mood changes between games |
| `Opening_Knowledge` | true | use the opening list |
| `Jerich_Gambit` | true | play his signature opening system |
| `Human_Brain` | true | feelings, plans, opponent reading, inspiration |
| `Master_Instinct` | true | the masters' move taste, learned from 186,050 master moves |
| `Human_Calculation` | true | off = pure one-move "zero-tree" engine (~730) |
| `Learning` | true | write `jb18_memory.json` after each game |
| `Human_Blink_Enabled` | true | occasional human oversights |
| `Human_Clock_Enabled` | true | human-like thinking time |
| `ONNX_Model_Path` | empty | optional Lc0/Maia network (only checked on a synthetic model) |
| `Seed` | 0 | 0 = random each run |

## Keep him studying

```
python audit_and_evolve.py --study 0
```

Plays sparring games and keeps only weight changes that pass fresh-game and style checks
(Ctrl+C to stop). Saved to `jb18_weights.json`; delete that file to return to the shipped weights.

## Tests

```
python test_jb18.py
```

13 acceptance tests (protocol, budget, bounds, personality traits, determinism, clock safety,
calculation, openings, learning). All pass.

## Files

| File | Purpose |
|---|---|
| `jerichbrylle18.py` | the UCI engine |
| `jb18_calc.py` | human calculation layer |
| `jb18_book.py`, `jb18_openings.json` | opening knowledge and game memory |
| `audit_and_evolve.py` | audit scorecard, calibration, self-improvement |
| `SPEC.md` | full mathematical specification and deviation log |
| `VERIFICATION.md` | test output, measured strength, known limitations |

## Credits

- Opening names and lines: [lichess-org/chess-openings](https://github.com/lichess-org/chess-openings) (CC0).
- Piece-square values: the public PeSTO tables by Ronald Friederich (Chess Programming Wiki).
- Move generation and rules: [python-chess](https://github.com/niklasf/python-chess).

## License

GPL-3.0, the same license as Stockfish. See [LICENSE](LICENSE).
