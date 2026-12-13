# JerichBrylle 18 (JB-18.04) — Formal Specification

A zero-tree, two-stage gated, personality-driven UCI chess engine. It identifies itself as
`JerichBrylle 18 (JB-18.04)` and is meant for local play, analysis, engine matches and
bot-designated accounts. It never touches a browser or game client.

Files: `jerichbrylle18.py` (engine), `audit_and_evolve.py` (audit + calibration + NES),
`test_jb18.py` (acceptance tests), `jb18_calibration.json` (measured constants, optional
override), `jb18_weights.json` (written by accepted self-improvement steps).

**Mode honesty.** Without a model (or without `onnxruntime`) the engine runs the pure-Python
fallback gate, which is far weaker than network mode. Measured: 1.5/46 against Stockfish 16 at
`UCI_Elo 1320`, i.e. about 730 on Stockfish's Elo scale (95 % CI 470–990; see VERIFICATION.md). The engine announces this through `info string`.

---

## 1. Real-time data flow

```
 FEN state + move history (UCI "position ... moves ...")
        |
        v
 +---------------------------------------------------------------+
 | STAGE 1  gate  (ONNX Lc0-contract net, 1 batch: root+children) |
 |          or fallback: SEE swap-list (x-rays, fidelity phi),    |
 |          PST, K_field king safety, loose-piece scan            |
 |   tolerance window delta_eff(ELO, focus, clock, faith)         |
 |   mate-in-one filter  ->  human blink (perception error)       |
 |   ->  M_safe  (top-K, best always kept)                        |
 +---------------------------------------------------------------+
        |                         null move + 5 plausible replies
        v                         (pioneer urgency, once per root)
 +---------------------------------------------------------------+
 | multi-graph extraction per S' : G_att, G_def, G_mob,           |
 |   Phi_pawn, K_field     + opponent top-5 replies (C_psych)     |
 +---------------------------------------------------------------+
        |
        v
 +---------------------------------------------------------------+
 | 8-term world model  V_ctrl A_thrift C_psych F_skate G_hack     |
 |   R_faith I_pioneer P_conform  (each tanh-bounded)             |
 |   x session-drifted GM simplex (Fischer/Carlsen/Sindarov)      |
 |   + E_mopup         ->  J_final = b v~ + (1-b) J_JB18 + E_mop   |
 +---------------------------------------------------------------+
        |
        v
 Boltzmann policy pi (tau(ELO, H_board))  <-  OU focus eta_t
        |
        v
 cognitive clock T_total + reaction latency tau_motor
        |
        v
 UCI "bestmove" + "info string JB18 ..." rationale line
        |
        v
 offline: audit_and_evolve.py -> scorecard, gap report, one NES step -> jb18_weights.json
```

Evaluated-position budget per move: `1 + |M(S)| + 5K + 6` (root, every child, 5 replies per
candidate, null position + 5 replies). Counted and asserted on every move. The cost is linear in
the number of legal moves, not constant. Rules-only checks (mate-in-one, legality, `gives_check`)
are not counted as evaluated positions.

---

## 2. Conventions (section 4.0 of the brief)

| Item | Definition |
|---|---|
| Perspective | All scores from "self" (side JB-18 plays). Network/fallback values are side-to-move; child values are negated. Tested (acceptance test 4). |
| `v_psi` | Gate value in centipawns. Network Q -> cp by `cp = 90 tan(1.5637541897 Q)` (Lc0's map), Q clipped to ±0.995; WDL -> Q = W − L. Checkmate ±30000, draws 0 by rules. |
| `v~` | `tanh(v / 400)` ∈ [−1, 1] for blending. |
| Bounding | `x̂ = tanh(x / (2 s_x))`, zero stays zero. `s_x` measured over 6,000 corpus positions (17,513 (S, m) rows). Sparse terms (>50 % zeros) use the std of active rows (D-09). |
| `M_static` | P 1, N 3, B 3, R 5, Q 9, K 0. SEE values (cp): 100/320/330/500/900/20000. |

### Measured normalisation constants (`SCALE`, shipped in code and `jb18_calibration.json`)

| Term | s_x | Term | s_x |
|---|---|---|---|
| V_ctrl | 1.7349 | G_hack | 2.8804 |
| A_thrift | 2.0972 | R_faith | 0.2674 (active rows) |
| C_psych | 0.2103 | I_pioneer | 0.1934 (active rows) |
| F_skate | 0.4348 | P_conform | 0.3220 |

Latent-value scale (an average corpus piece of each type scores its static value):
P 0.7635, N 0.5527, B 0.4375, R 0.8504, Q 0.6045 (MEASURED).

---

## 3. Symbol table

| Symbol | Definition (as implemented) | Domain |
|---|---|---|
| `q_human(m|S)` | Human-prior net softmax → main-net policy softmax → heuristic prior (recapture +2.0, check +0.8, SEE≥0 capture +1.2+0.25·SEE/100 (≤+2), pawn grab +0.3, SEE<0 capture −0.8, quiet move into SEE<0 −1.5, rescuing a hanging piece +1.0, castling +1.5 (≤ move 20), development +0.9 (≤ move 15), early centre pawn +0.6, early queen −0.4, king walk with queens on −0.7, queen promotion +3, under-promotion −2), softmax at T=1. | simplex |
| `H_board(S)` | `−Σ q log2 q / log2 |M(S)|`; 0 with one legal move. | [0,1] |
| `H(π)` | Same for JB-18's final policy over `M_safe`. | [0,1] |
| `η_t` | OU focus, exact discretisation, Δ=1 move, θ=0.05, μ=0.10, σ=0.15, clipped; partial reset `η ← μ + 0.5(η−μ)` at `ucinewgame`. | [−1,1] |
| `ΔE` | Root value for self, pawns. | ℝ |
| `U(T_rem)` | `clip(1 − T_rem/T_comfort, 0, 1)`, `T_comfort = 0.2 · max own clock seen`. | [0,1] |
| `F_forcing(S)` | 1 if one legal move or an SEE≥0 recapture of the last capture exists; 0.85 in check with ≤2 evasions; else `0.6(1 − H_board)`. | [0,1] |
| `D_novel(S)` | `0.35·(1 − pawn mirror share) + 0.35·min(1, (|ΔN|+|ΔB|+1.5|ΔR|+2|ΔQ|)/4) + 0.30·min Jaccard distance of pawn masks to 8 mainline skeletons` (start, 1.e4 e5, QGD, Najdorf, French advance, KID, Slav, London). 0 at the start. | [0,1] |
| `BookDepth(S)` | `exp(−ply/16)(1 − D_novel)`. | [0,1] |
| `φ(ELO)` | Probability that this move's fallback SEE includes x-rays (one draw per move, D-21). | (0,1] |
| `k` | Full-move number. | ℕ |
| `K` | Candidates kept: 8 (≤1200), 6 (1987), 5 (≥2400), interpolated. | [5,8] |
| `δ_base, β, δ_blink, σ_mood, τ, b0` | Calibration table, §5. | — |
| `δ_eff` | `δ_base(1 + 0.6 max(0,−η) + 0.8 U + 0.5 I[ΔE<−0.5](1−e^{−0.5|ΔE|}))`. | cp |
| `p_blink` | `σ(b0 + 1.5 H_board + 1.2 max(0,−η) + 1.5 U)`; `b0 = logit(p_table) − (1.5·0.8 + 1.2·0.5)`. | (0,1) |
| `G_att` | Attacker bitboards of both colours on all 64 squares (x-ray aware SEE uses arbitrary occupancy). | — |
| `G_def` | Undirected support graph over a side's non-king pieces (edge if one attacks the other's square). | — |
| `G_mob` | Per-piece attack sets minus own-occupied and enemy-pawn-attacked squares (SEE-safe mobility proxy). | — |
| `Φ_pawn` | Passed / isolated / backward / doubled pawns, chain bases, levers, never-coverable squares. | — |
| `K_field ∈ ℝ^64` | `Σ W_att(enemy attackers) − 0.5 Σ W_att(own non-king defenders)`, `W_att` = P1 N2 B2 R3 Q5 K1. | ℝ^64 |

---

## 4. Terms (section 4.4), all bounded by `tanh(x/2s_x)`

**(A) V_ctrl** = `1.0(λ2s − λ2o) + 0.25(Ω_opp − Ω_self) + 0.12(K_attack − K_vuln) + 0.6 ΔM_eff`.
λ2: Fiedler value of the normalised Laplacian `I − D^{-1/2} W D^{-1/2}` of the largest component
of `G_def` (king excluded, D-03) × component share of non-king material; single node → 0.
Ω: per defender, `max(0, n−1) · mean M_static` of attacked units it alone guards.
K_attack/K_vuln: Σ over the 9-square ring of `max(0, K_field)` + `0.5(1−eg)(3 − shield pawns)`.
ΔM_eff: `SEE(m)/100 − 0.5 Σ M_static(own loose pieces in S')`.

**(B) A_thrift** = `Σ ln((V_lat+0.5)/(M+0.5)) I[V_lat > M] + 0.6 Σ OutpostPower/(1+DefCost) − 0.08 Σ max(0, M − V_lat)` (log form D-05).
V_lat raw = safe mobility + enemy-half squares + 0.5·line length (diagonal squares; open/half-open file + file squares) + 1.5·king-ring squares + lever squares supported; pawns `0.5 + 0.25 rr + 0.5 rr·passed + 0.5·pawn-protected`; × latent scale.
Outpost: enemy-half square, relative rank 5–7, never attackable by an enemy pawn, not on a pawn, occupied or reachable by own N/B. Power = `0.4(rr−3)/3 + 0.3 centr/6 + 0.3(1 − dist(K_opp)/7)`, halved if only reachable. DefCost = own non-pawn defenders (D-06).

**(C) C_psych** = `H_opp · Q_hard · (1 + 0.8 D_novel)`, `Q_hard = Σ q̄ tanh(4 Δ_r)`,
`Δ_r = u(S'⊕r) − min u`, `u = tanh(v/400)` from self's view (network or fallback value, D-02).
`H_opp = 0` with a single reply. The σ trap is avoided (tanh starts at 0).

**(D) F_skate** = `0.5 A_vec + 0.8 M_kin + 0.08 E_jog(k) ΔSpace`.
A_vec: mean cosine between each N/B/R/Q influence vector (square → centroid of attacked squares)
and the direction to the opponent's weakest sector (holes + unsupported pawns + 2·king presence),
target point on relative rank 6. M_kin = `0.15 clip(Δrank,−2,3) + 0.25·purposes − 0.5·unforced retreat`
(purposes: new attack on a piece, on the king ring, centralisation, defends an attacked unit; castling +2).
`E_jog = 1 + 0.5(1 − e^{−k/40})`. ΔSpace = change of (safe enemy-half squares self − opp) vs S.

**(E) G_hack** = `0.15 Holes_opp + 0.3 PawnBase_opp + 0.5 (XRay_self − XRay_opp) + 1.0 (EscDef_opp − EscDef_self)`.
Holes: opponent's 3rd/4th ranks + king zone, never pawn-coverable; ×2 within distance 2 of
their king, ×1.5 if the bishop of that colour is gone, ×1.5 if we attack it (D-22).
PawnBase: chain bases, backward, isolated pawns, each `1 + max(0, attackers − defenders)`.
XRay: slider ray through one enemy blocker onto a more valuable or undefended enemy unit (pins,
skewers, x-rays), weight `M_static/3` (king 4/3) (D-25). EscDef = `1 − safe flight squares / adjacent squares`.

**(F) R_faith** = `I[ΔE < −0.5](1 − e^{−0.5|ΔE|})(1.0 Ĉ_psych + 0.25 Counterplay + 0.5 Retention)`.
Counterplay: Σ(passer rr/7)² + attacked king-ring squares/9 + 0.5 per heavy piece on a file without own pawns.
Retention: `−captured non-pawn/9 + 0.15·[both queens on] − 0.5·[queen move offers a trade]`.
Not called a Lyapunov term: no non-increasing function along play is exhibited.

**(G) I_pioneer** = `Σ Urgency(f) I[m claims f]` over transient features of S: open/half-open
files no rook holds (claimed by R/Q arriving), uncovered outposts (N/B arriving), unguarded lever
squares (the pawn push), tempo developments ≤ move 15 (minor from back rank hitting a piece, SEE≥0).
Urgency = renormalised q_human mass of the opponent's top-5 null-move replies that occupy or
cover f, floor 0.10 (D-07); 0.5 in check.

**(H) P_conform** = `0.6 SymmetryCliché + 1.0 MechanicalRepetition − 0.8 I[quiet] tanh(Ĉ_psych + Ĝ_hack)`.
SymmetryCliché = 0.7 pawn mirror share + 0.3 minor mirror share. MechanicalRepetition = 1 if the
move undoes our move 2 or 4 plies back, or repeats a position, with no SEE reason (not an SEE≥0
capture and the piece was not en prise). Quiet = not capture, check or promotion.

**(J) E_mopup** = `0.20 CMD(K_opp)/6 + 0.15 (14 − MD)/14 + 0.15 max passer rr/7` (≤ 0.5), only when
opponent non-pawn material ≤ 5 and ΔE > +2.

**Master functional**
`J_JB18 = (Σ w_i x̂_i − λ P̂_conform) / (Σ|w_i| + λ) ∈ [−1, 1]`,
`J_final = β v~(S') + (1−β) J_JB18 + E_mopup`.
The focus noise is **not** added to J (it would cancel in the softmax); it acts through δ_eff,
p_blink and the clock.

**GM simplex (I).** `α_g ~ Dirichlet(30 α_GM)` at every `ucinewgame`, mixed with α_GM by
`Session_Mood_Drift`; `w_g = (Σ α B) ⊙ (1 + ε)`, `ε ~ N(0, σ_mood²)` clipped ±0.20;
`λ_g = (0.20 + 0.15 α_C)(1 + ε_λ)`; NES gains multiply w (D-16). Personality boosts (×, then
renormalised to the same Σw): DarkHumble ψ×1.6 and λ×1.5; Thrift ×1.6; Skate ×1.6; Faith ×1.8.
Bases (ctrl, thrift, psych, skate, hack, faith, pioneer):
Fischer (0.26, 0.10, 0.10, 0.08, 0.22, 0.06, 0.18), Carlsen (0.16, 0.10, 0.28, 0.18, 0.10, 0.12, 0.06),
Sindarov (0.10, 0.26, 0.10, 0.22, 0.10, 0.06, 0.16).
**These are style caricatures set by design, not fitted to those players' games.**

---

## 5. Calibration table (Target_ELO dial; interpolated piecewise-linearly)

| Target_ELO | δ_base cp | β | p_blink (H=.8, tired) | b0 | τ (H=0 … 1) | φ | δ_blink cp | σ_mood | K | calc depth | p_calc |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 400 | 400 | 0.15 | 10 % | −4.00 | 0.350 … 0.525 | 0.55 | 700 | 0.12 | 8 | 1 | 0.00 |
| 1200 | 250 | 0.30 | 5 % | −4.74 | 0.107 … 0.161 | 0.80 | 450 | 0.11 | 8 | 2 | 0.85 |
| 1987 | 45 | 0.55 | 2 % | −5.69 | 0.043 … 0.065 | 0.93 | 220 | 0.10 | 6 | 4 | 1 |
| 2400 | 20 | 0.75 | 0.4 % | −7.32 | 0.032 … 0.048 | 0.98 | 150 | 0.08 | 5 | 5 | 1 |
| 2700+ | 15 | 0.85 | 0.2 % | −8.01 | 0.027 … 0.041 | 1.00 | 120 | 0.06 | 5 | 6 | 1 |

**Tier classes (D-43) replace the numeric presets as the main dial; numeric presets still accepted.**
**Strength presets (D-36), SF16 UCI_Elo scale:** 400 → dial 1000, 600 → 1100, 800 → 1200 (ESTIMATED, JB ladder);
1000 → 1385 (ESTIMATED, ~960–1080); 1300 → 1650 (interpolated); 1500 → 1830 (MEASURED 5/10 vs SF 1500);
Max → 2800 (D-37: MEASURED ≈ 1985 at 3+0, CI 1820–2150; ≈ 1780 at 1+0, CI 1560–2000). Custom = raw Target_ELO (1987 ≈ 1673, CI 1567–1778).

`τ = 0.02 + 0.33 exp(−(ELO−400)/600)(1 + 0.5 H_board)`. These anchors are design values
(ESTIMATED). `b0` is solved so `p_blink` hits the table value at H_board = 0.8 and fatigue 0.5; fitting
it to human error rates needs a human PGN plus a reference engine (`audit_and_evolve.py --human-pgn`).
**Strength at each dial setting is not the label**: the fallback gate's measured ceiling is far below
1987 (VERIFICATION.md). Ceilings: fallback at the Max dial ≈ 2035 (MEASURED, 95 % CI 1820–2250, SF16 UCI_Elo scale; dial 1987 ≈ 1673; pure zero-tree 730); network
UNMEASURED until the user runs the gauntlet with a model. In pure zero-tree mode the dial was not even
monotone (JB@1987 ≈ JB@2400). With Human Calculation, depth rises with the dial; monotonicity not yet re-measured.

**Cognitive clock.** `T_total = T_base exp(0.9 H(π) + 0.6 D_novel − 1.6 F_forcing − 1.5 BookDepth) Ψ ξ + τ_motor`,
`T_base = max_clock/40 + 0.8 inc`, `Ψ = (T_rem/moves_left + 0.8 inc)/T_base`,
`moves_left = movestogo or max(25, 60 − k/2)`, `ξ ~ LogNormal(−σ²/2, σ=0.35)` (mean 1),
`τ_motor ~ U[0.15, 0.45] s`; near-instant (`τ_motor + 0.1 T`) when F_forcing ≥ 0.95 or BookDepth ≥ 0.85.
Hard cap `min(0.2 T_rem, T_rem − max(0.1 s, 0.05 T_rem))`, plus `T_rem/25` in sudden death (no increment); time scramble below max(1 s, 2 % of the largest clock) with < 0.5 s increment: instant gate move, Stage 2 skipped; compute time counts; only the UCI layer
sleeps, interruptibly. No delay for `go infinite/depth/nodes` or with Human_Clock off; `movetime` ≤ 0.95·movetime.

---

## 6. Network contract (Lc0 / Maia via ONNX)

* Input: one tensor `[N,112,8,8]` (or `[N,112,64]`), names/shapes read from the model; otherwise
  declined with an `info string`, fallback used.
* Planes: 8 history positions × (6 ours P N B R Q K, 6 theirs, repetition), oriented to the side to move
  (vertical mirror when Black moves); aux 104–107 castling (we O-O-O, we O-O, they O-O-O, they O-O),
  108 black-to-move, 109 rule-50 count (raw), 110 zero, 111 ones. Missing history = zero planes.
* Policy: 1858 entries = 1792 queen/knight moves (from-square major, destination sorted) + 66
  q/r/b promotions; knight promotion uses the plain move; castling encoded king → rook square.
* Outputs: policy `[N,1858]` + WDL `[N,3]` or Q `[N,1]`. Maia nets are Lc0 weight files: convert with
  Lc0's `leela2onnx` first.
* Verified here only on a synthetic random-weight model (shapes, mapping bijectivity on 200
  positions, legal play, budget). **Not verified against a real Lc0/Maia network** — do that first.

---

## 7. Deviation log

| ID | Brief said | Implemented | Why |
|---|---|---|---|
| D-01 | Child value negated | `v(m) = −v_stm(S')` everywhere | Perspective; tested both colours. |
| D-02 | Fallback `u = V_ctrl` in C_psych | `u = tanh(v_fallback/400)` | V_ctrl is structural and blind to the material a reply drops; the fallback value is the gate's own scale. |
| D-03 | λ2 of largest component × material share | King node excluded from G_def | King-hub stars (K + 3 pawns) have normalised λ2 = 1 and made tiny armies look "cohesive". |
| D-04 | "Loose" undefined | Attacked and undefended, or attacked by a strictly cheaper unit (M_static) | N vs B counted as equal. |
| D-05 | `ln(1 + V/(M+δ)) I[V>M]` | `ln((V+δ)/(M+δ)) I[V>M]` | Original jumps from 0 to ≥ ln 2 at V = M (discontinuous); new form is 0 at the threshold and still the log of the value multiple. |
| D-06 | DefenseCost = units tied | Own non-pawn defenders | Pawn support is what makes an outpost; it costs nothing. |
| D-07 | Urgency = null-reply mass | Floor 0.10 | Top-5 replies cover only part of the opponent's options. |
| D-08 | Blink scored at perceived value | Also: C_psych reply utilities floored at the perceived value | Otherwise the refutation inflated C_psych and pulled the engine toward its own blunder. |
| D-09 | s_x = std over corpus | Sparse terms use std over active rows | Faith and pioneer are zero in most rows; whole-corpus std made them saturate at ±1. |
| D-10 | R_faith uses C_psych | Uses Ĉ_psych (bounded) | Same units as the other inputs. |
| D-11 | Clamp Target_ELO to ceiling | Parameters follow the requested dial; the clamp is announced | Clamping parameters makes a weak gate weaker (wider window, hotter policy). |
| D-12 | "1 − H scaled down" | 0.6(1 − H) | — |
| D-13 | Admit 1–2 blinks into M_safe | Keep \|M_safe\| ≤ K by dropping the weakest non-best | Keeps the 5K reply budget exact. |
| D-14 | Mate-in-one check on top K | Also screens blink pool and refills the window | Never self-destructs absurdly; rules-only, not counted. |
| D-15 | Lc0 encoding | Raw rule-50, zero missing history | Lc0 classical encoder behaviour; not checked against a real net here. |
| D-16 | θ = (w1..w7, λ, α_GM) | w as multiplicative gains on blended weights | Keeps GM bases interpretable and mood drift meaningful. |
| D-17 | E_mopup scaling | Components /6, /14, /7; μ = (0.20, 0.15, 0.15) | Guarantees ≤ 0.5. |
| D-18 | ε_session ~ N(0, σ²) | σ = σ_mood(ELO) × drift | Drift 0 reproduces α_GM exactly. |
| D-19 | T_base, Ψ unspecified | See §5 | — |
| D-20 | Answer within movetime | ≤ 0.95 movetime | Pipe latency margin. |
| D-21 | SEE fidelity per exchange | One Bernoulli per move | Siblings in one move are judged consistently. |
| D-22 | Holes "in opponent's camp" | 3rd/4th ranks + king zone | 1st/2nd rank squares are always uncoverable: constant noise. |
| D-23 | K ∈ [5, 8] | 8 / 6 / 5 by ELO | Wider net at low ratings. |
| D-24 | Corpus of ≥ 5,000 positions | 6,000 positions from JB vs JB/random/greedy games | No human corpus supplied. |
| D-25 | Pins, skewers, x-rays | One ray walk covers all three | Avoids double counting absolute pins. |
| D-26 | PieceRetention | −captured/9 + 0.15 queens on − 0.5 queen-trade offer | — |
| D-27 | — | FEN-only positions have no history | Repetition terms see only the moves the GUI sent. |
| D-29 | Cap min(0.2 T, T − margin) | Extra T/25 cap in sudden death + time-scramble fast path | With 0 increment the brief's cap alone flagged at move 62 of a 1+0 game (measured). |
| D-31 | Zero-tree: no search tree | **Human Calculation layer** (`jb18_calc.py`, UCI `Human_Calculation`, default on): in fallback mode the Stage-1 values come from a selective calculation - iterative deepening to `calc_depth(ELO)` plies, check extension, capture-only quiescence (SEE-losing captures skipped), PeSTO tapered eval, scored to (best − δ_blink − 30 cp) so the tolerance window and blink stay honest. Time-bounded (T/35 + 0.6·inc, ≤ 0.1 T; 0.75·movetime) and stopped by `stop`. Stage 2, blink, Boltzmann, clock and rationale are unchanged; the 1+|M|+5K+6 budget still applies to them. Off = the original zero-tree engine. | A one-ply engine cannot see two-move tactics; measured 730 (SF scale). Real players calculate forcing lines; with this layer: 1630 (MEASURED, +900). |
| D-32 | Zero-tree; no opening book named | **Opening knowledge** (`jb18_book.py`, `jb18_openings.json`, UCI `Opening_Knowledge`): all 3,865 named lines of lichess-org/chess-openings (CC0), 5,580 positions. In theory he follows a known move with probability `max(0.15, 0.9 − 0.035·ply)·(1 − 0.35 α_S)`, only if his calculation keeps it within `max(60, 1.5 δ_base)` cp of his best; which known move is his taste: `0.9·pop + 0.6 α_F·sharp + 0.4 α_C·solid + 0.45 α_S·rare + 0.8·learned + N(0, 0.15)`. Otherwise he leaves theory on purpose with his own move ("knows X, leaves theory"). He also notes when the opponent leaves theory. Calculation depth is capped at 3 plies while in theory. | The user asked him to know every opening but play his own way. |
| D-33 | Self-improvement after games (weights only) | **Game memory** (`jb18_memory.json`, UCI `Learning`): per position, how each of his early moves scored (result from mate/draw or his last eval, since UCI reports no result), and *lessons*: a move after which his own eval fell ≥ 150 cp within his next two moves gets a penalty of 0.5·drop (≤ 600 cp) whenever he meets that exact position again. Merged on save, own colour only. | "Every loss makes him stronger": concrete, bounded and exact-position only. |
| D-34 | Dark-Humble bonus | **Signature bait**: a non-capturing candidate that NEWLY leaves ≥ 250 cp en prise (≥ 100 cp before ply 24) beyond what was already hanging, while his calculation keeps it inside δ_eff, gets `+w_bait·(1 + 0.6α_S + 0.4α_F)·tanh(offer/300)` (×1.5 in DarkHumble_Observer, `w_bait` 0.12). Measured rate: 5 of 345 self-play moves. | "He hangs pieces, but on purpose": only when the hang is calculated to be poisoned. |
| D-35 | One NES step | `audit_and_evolve.py --study N` (0 = until Ctrl+C): repeated constrained NES steps against greedy / reference / JB sparring; accepted steps saved with history. | Lets him keep studying while the PC is on. |
| D-36 | Target_ELO is the dial | `Strength_Preset` (400/600/800/1000/1300/1500/Max) maps to a dial chosen from measurements (1500 → 1830, Max → 2800 MEASURED vs SF16; lower ones from a JB ladder, ESTIMATED). Below 1300 he calculates only on a share `p_calc` of moves (0 at dial 400, 0.85 at 1200), like a beginner who often does not check. | Without this the dial flattened near 1000 below dial 1300 (measured 5/12 for dial 850 vs 1210). |
| D-37 | Calculation as in D-31 | **Stronger calculation for bullet/blitz**: principal-variation search, null move, late-move reductions, futility pruning, aspiration windows, incremental PeSTO evaluation, an evaluation cache and a transposition table kept for the whole game; endgame knowledge (rule of the square, mating a bare king incl. KBNK, draw scaling for minor-piece-up-no-pawns and opposite bishops). Root scores are exact only within `2·δ_base + 10` cp of the best (blink edge only where δ_base > 100). Time: he calculates during his own human thinking time - `max(T/35 + 0.6·inc, planned human time)`, instant on obvious recaptures; in a time scramble he still takes a 0.08 s look. Default `Strength_Preset` is **Max**; `Target_ELO` applies only with `Custom`. | Untuned extra terms (mobility, king attack, pawn structure) were MEASURED worse on an 80-position Stockfish-judged set (ACPL 63 vs 45) and dropped. New vs previous Max: 8/14 at 1+0. |
| D-38 | — (user request) | **The Jerich Gambit** (`jb18_book.SIGNATURE_LINES`, UCI `Jerich_Gambit`, default on): his signature system for both colours, 28 prepared lines / 143 positions. White: 1.e4 e5 2.Nf3 Nc6 3.Bc4 and the b-pawn offer 4.b4 after 3...Bc5 (Evans idea), the centre offer 4.d4 after 3...Nf6 (Italian/Max Lange idea), and 2.d4 cxd4 3.c3 against the Sicilian (Smith-Morra idea). Black: 1...e5 and 3...Nf6 4.Ng5 d5 5.exd5 Na5 (Polerio idea) against 1.e4; 1...Nf6 2.c4 c5 3.d5 b5 (Benko idea) against 1.d4. A favourite, not a habit: each game he decides whether it is a "Jerich day" (75 %; measured 30/40), and on those days plays the prepared move with probability 0.95 when his calculation keeps the move within max(180, 2·δ_base) cp of his best; notes when the opponent sidesteps it. Every prepared move was checked for soundness (Stockfish depth 17 used only as a blunder detector): 4 of 144 lost ≥ 90 cp and were replaced; all 143 now lose < 10 cp. | The user asked for a surprising, sharp, deep signature opening named "Jerich Gambit". |
| D-39 | Fix king-safety weakness | A king-danger term (attackers on the king zone, missing shelter) was implemented and MEASURED worse twice on 80 Stockfish-judged positions (ACPL 66 and 65 vs 47 and 55 without). Shipped **off** (`KING_SAFETY = False`). | Honest result: the losses ended in mate because won games end in mate, not because of one king-safety blind spot the term could fix. |
| D-40 | Python | PyPy was tested: search ~1.6× faster (77-84k vs 49-53k positions/s), personality pipeline slower (47 vs 14 ms/move, numpy under PyPy). In games vs SF 2000 at 3+0 PyPy scored 3/10 vs 5.5/10 for CPython - not significant either way, so the launcher stays on CPython; PyPy is optional (`pypy3 jerichbrylle18.py`). | Measured, not assumed. |
| D-41 | Python engine | **Fast calculation core** (`core/jb18core.cpp`, C++17, prebuilt for Windows and Linux; UCI `Fast_Core`, default on): the same calculation as `jb18_calc.py` - identical evaluation (verified equal on 2,927 random positions), identical move rules (perft equal on standard test positions and 350 random ones), same search ideas - running as a helper process that answers "score every root move to (best − window)". ~4-9 million positions/s vs ~50 thousand: depth 8-10 instead of 4-5 in 1 s. His personality layer, openings, Jerich Gambit, moods, blinks, traps and clock are unchanged Python. If the helper is missing or fails, that move is finished by the Python calculation and the session continues in Python. | Speed was his main limit; this is the route to more strength without changing who he is. |
| D-34b | Trap bonus | Traps are now offered only when his calculation reached ≥ 6 plies, the trap move scores within min(δ_eff, 10) cp of his best, and he is not losing (best > −150 cp). | Two trap moves were measured as real blunders (−460, −3000 cp) when the shallower check misjudged them. |
| D-42 | Simple PeSTO judgment | **Tuned deeper judgment** in the fast core: doubled/isolated/protected pawns, passed pawns by rank, bishop pair, rooks on open/half-open files, mobility (N, B, R, Q), king-zone pressure per piece and a nonlinear attack term, king shelter holes and open king file, outposts, pieces attacked by pawns, hanging pieces - 26 terms × (middlegame, endgame). Weights fitted (logistic fit to game results) on 240k quiet positions from his own play-outs of 16,000 positions taken from 20,058 real rated Lichess games (human game results alone were too noisy: base eval MSE 0.2187 vs 0.2188 for a constant). Round 1 vs plain judgment +52 (184/320), round 2 vs round 1 +44 (135/240), round 3 no gain (118.5/240) → round 2 shipped (`core/weights.h`). The Python fallback keeps plain PeSTO. | The untuned versions (D-37, D-39) measured worse; tuned they measure +95. |
| D-43 | Strength presets | **Tier classes** `Strength_Preset` = Novice, Class_E, Class_D, Class_C, Class_B, Class_A, Expert, Master (default), Custom. Calibrated against real players: average loss per move of each tier (judged by his own core) vs 20,058 rated human games by rating band - Novice 131 / 154, E 87 / 100, D 84 / 84, C 65 / 57, B 43 / 43, A 38 / 44, Expert 25 / 30. Re-checked with the brain on (D-46): Novice moved to dial 700 (145 / 154), Class D to 1150; C 58 / 57, B 43 / 43, A 37 / 44. Error *shape* made human (mostly good moves, occasional real blunders): δ_base anchors 400/110/25/18/15/15, blink probability 0.10/0.12/0.05/0.01/0.002/0.0015. | Tiers named the way players speak; strengths measured, not assumed. |
| D-44 | Motor time U[0.15, 0.45] s | Scaled by the clock: × max(0.35, min(1, base/180 s)) - a bullet hand is faster. | Bullet: less clock spent on obvious moves. |
| D-45 | — | **Core reliability**: `std::cin.tie(nullptr)` (the input thread was flushing output the main thread was writing - a real data race that crashed the core under load); the engine restarts a stopped core up to 3 times before falling back to Python. | Found during the study run (two crashes, then 0 in 480k+ commands after the fix). |
| D-46 | Personality layer only | **Human brain** (`jb18_brain.py`, UCI `Human_Brain`, default on). Limbic state (confidence, frustration/tilt, fear, excitement) from his own evaluation history, per colour; faith makes frustration fade (×0.55 per move). Working memory: one plan held for up to 14 plies (attack on a wing, push the passed pawn, trade into a won ending, centralise the king, improve the worst piece, hold and counter-punch). Theory of mind: opponent aggression, greed and speed from his moves and clock, kept across a match. Focus/tunnel vision: oversights favour moves inside his current focus. Fatigue after ply 80. Ego: repetition avoided when he is fine (≥ −40 cp), welcomed when clearly worse (≤ −150 cp). Inspiration: each game (80 %) one of 7 masters colours his personality weights by ±25 % from their measured fingerprints. It only leans his choice among the moves his calculation already allows (lean ≤ ~0.1 of J; draw feeling 0.25), scales blink ×0.7–2.5 and temperature; amplitude 1 − 0.75·(dial−400)/2400 (Master 0.25, Class E 0.88). | The user's "human mind" request, kept to explicit, testable mechanisms. |
| D-47 | — | **Master study**: 21,556 games (Alekhine 1,659, Carlsen 7,813, Caruana 6,495, Fischer 825, Kasparov 2,124, Morphy 211, Tal 2,429) parsed; 274,678 positions with master results (signal: MSE 0.1468 vs 0.1663 constant) and 257,413 from his own play-outs of 16,000 master positions. Two refits tested against the shipped judgment: 73/140 and 69.5/140 - no significant gain, so the D-42 judgment stays. The masters' measured fingerprints (`core/master_fingerprints.json`: checks, sacrifices, opposite castling, early queen trades, endgames reached and won, 1.e4 share) drive the D-46 inspiration moods. | Measured, not assumed: the study confirmed his judgment rather than improving it. |
| D-30 | α_GM in θ | Evolved α_GM is a tilt multiplied onto the user's Fischer/Carlsen/Sindarov_Blend options | Otherwise jb18_weights.json silently overrode the UCI options. |
| D-28 | Strength ceiling stored | Fallback ceiling 730 (SF16 scale), announced via info string | 1.5/46 vs SF16@1320. |

### D-48 Master opening book for every tier, and the best-move search fix
- jb18_masterbook.json: 21,573 games (Carlsen, Caruana, Kasparov, Fischer, Alekhine, Tal, Morphy), first 30 plies,
  19,320 positions. A move qualifies if played >= 3 times and >= 5% as often as the top move, scoring >= 40%;
  weight n*(0.5+score)^2; it must also sit inside the tier's tolerance window. Depth follows the tier
  (master_plies: Novice 4, Class E 8, D 9, C 12, B 13, A 15, Expert 17, Master 30). Error rates are unchanged.
- Fast core: a negative window in `score` selects best-move mode. When the clock cuts an iteration, only moves
  re-checked at the new depth may rank first (unverified moves are capped just below the new best), so a
  shallow score can no longer outrank a deeper one. Human calculation now always uses this mode.
  Windows build shipped as core/jb18core-v2.exe (preferred when present).

### D-49 Master instinct (every move of every master game)
- jb18_instinct.py / jb18_instinct.json: conditional-logit model over 22 explainable move features
  (capture, gain, check, castle, development, centre, king-zone pressure, hanging, passed pawn, king activity,
  trades...), separate middlegame / endgame weights, fitted on 186,050 master moves from move 9 to the end.
  Held-out top-1 prediction of the master's move: 23.3% middlegame, 28.1% endgame (random 2.7% / 4.9%).
- Use: among the moves already inside his tolerance window, J += clip(0.05 * (logit - mean), +-0.15).
  Option Master_Instinct (default true), every tier. Quick A/B 30s+0.3s: ON 5.5/8 vs OFF (small sample).
- jb18_masterbook.json now covers whole games (positions seen >= 3 times): 20,442 positions; beyond the
  opening only ~1,100 positions repeat, so whole-game knowledge comes from the instinct, not from copying.
