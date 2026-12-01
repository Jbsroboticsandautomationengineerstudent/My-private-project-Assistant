#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
JerichBrylle 18 (codename JB-18.04)
===================================
A zero-tree, two-stage gated, personality-driven, human-like UCI chess engine.

Pipeline per move:
  FEN state -> Stage 1 gate (ONNX net, or pure-Python SEE gate refined by the Human Calculation
  layer jb18_calc.py, D-31) + human blink -> top-K
  -> multi-graph feature extraction -> 8-term personality world model + GM simplex + mop-up
  -> Boltzmann policy + OU focus -> cognitive clock -> UCI bestmove + rationale log.

Personality pipeline budget per move: 1 + |M(S)| + 5K + 6 evaluated positions, asserted on every move.
Human Calculation (on by default, UCI option Human_Calculation) adds a time-bounded, ELO-depth-limited
forcing-line calculation in plain Python; switch it off for the pure zero-tree engine (~730 SF scale).
Dependencies: python-chess, numpy. onnxruntime is optional.
The engine always identifies itself as an engine: "JerichBrylle 18 (JB-18.04)".
"""
from __future__ import annotations

import json
import math
import os
import queue
import random
import sys
import threading
import time

import numpy as np
import chess

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jb18_calc import make_calc, core_newgame, core_path  # noqa: E402  (calculation, D-31/D-41)
from jb18_book import Book, Memory, style_scores, build_signature, key_of  # noqa: E402  (D-32/D-33/D-38)
from jb18_brain import Brain  # noqa: E402  (human brain, D-46)
from jb18_instinct import Instinct  # noqa: E402  (master instinct, D-49)

try:  # optional, guarded
    import onnxruntime as _ort  # type: ignore
except Exception:  # pragma: no cover
    _ort = None

ENGINE_NAME = "JerichBrylle 18 (JB-18.04)"
ENGINE_AUTHOR = "Brylle (design) / JB-18 implementation"
HERE = os.path.dirname(os.path.abspath(__file__))

P, N, B, R, Q, K = chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING
WHITE, BLACK = chess.WHITE, chess.BLACK
VAL = [0, 100, 320, 330, 500, 900, 20000]          # centipawns, gate and SEE
M_STATIC = [0, 1, 3, 3, 5, 9, 0]                    # pawns, section 4.0
W_ATT = [0, 1, 2, 2, 3, 5, 1]                       # attack weights for the king field
MATE = 30000
TERMS = ("ctrl", "thrift", "psych", "skate", "hack", "faith", "pioneer")
ALL_TERMS = TERMS + ("conform",)
BB = chess.BB_SQUARES
popcount = chess.popcount
scan = chess.scan_forward

# ---------------------------------------------------------------------------
# Calibration table (section 4.5) - anchors interpolated piecewise-linearly in ELO.
# ---------------------------------------------------------------------------
ELO_ANCHORS = [400, 1200, 1987, 2400, 2700, 2800]
ELO_TABLE = {
    "delta_base": [400, 110, 25, 18, 15, 15],        # cp tolerance window (D-43: fitted to human error shape)
    "beta": [0.15, 0.30, 0.55, 0.75, 0.85, 0.87],    # weight of network value in J_final
    "p_blink_ct": [0.10, 0.12, 0.05, 0.01, 0.002, 0.0015],  # blink prob. in complex/tired spots (D-43)
    "delta_blink": [700, 450, 220, 150, 120, 110],   # cp upper edge of an admissible oversight
    "phi": [0.55, 0.80, 0.93, 0.98, 1.0, 1.0],       # SEE fidelity (fallback)
    "sigma_mood": [0.12, 0.11, 0.10, 0.08, 0.06, 0.05],
    "K": [8, 8, 6, 5, 5, 5],
    "calc_depth": [1, 2, 4, 6, 10, 14],               # max calculation depth in plies; time decides (D-31/D-37)
    "p_calc": [0.0, 0.85, 1.0, 1.0, 1.0, 1.0],        # share of moves he calculates at all (D-31)
}

C = {  # all remaining constants; overridable from jb18_calibration.json -> "constants"
    "tau_min": 0.02, "tau_max": 0.35, "gamma_tau": 600.0, "nu": 0.5,
    "gamma_fat": 0.6, "gamma_time": 0.8, "gamma_faith": 0.5, "rho": 0.5, "eps": 0.5,
    "b1": 1.5, "b2": 1.2, "b3": 1.5, "blink_ref_H": 0.8, "blink_ref_fat": 0.5,
    "blink_q_floor": 0.05,
    "c1": 1.0, "c2": 0.25, "c3": 0.12, "c4": 0.6,
    "thrift_delta": 0.5, "gamma_sq": 0.6, "gamma_bloat": 0.08,
    "beta_q": 4.0, "kappa_novel": 0.8,
    "d1": 0.5, "d2": 0.8, "d3": 0.08, "eps_jog": 0.5,
    "e1": 0.15, "e2": 0.3, "e3": 0.5, "e4": 1.0,
    "r1": 1.0, "r2": 0.25, "r3": 0.5,
    "pioneer_floor": 0.10, "pioneer_check": 0.5,
    "l1": 0.6, "l2": 1.0, "l3": 0.8, "lambda": 0.20, "lambda_carlsen": 0.15,
    "mu1": 0.20, "mu2": 0.15, "mu3": 0.15,
    "kappa_mood": 30.0, "w_bait": 0.12,
    "theta_ou": 0.05, "mu_focus": 0.10, "sigma_ou": 0.15, "ou_reset": 0.5,
    "k1": 0.9, "k2": 0.6, "k3": 1.6, "k4": 1.5, "ln_sigma": 0.35,
}

# Normalisation scales s_x (std of raw term over the calibration corpus, section 4.0).
# MEASURED by `python audit_and_evolve.py --calibrate --positions 6000 --seed 7` (17,513 candidate rows).
SCALE = {"ctrl": 1.7349, "thrift": 2.0972, "psych": 0.2103, "skate": 0.4348,
         "hack": 2.8804, "faith": 0.2674, "pioneer": 0.1934, "conform": 0.322}
# V_latent scale per piece type so the corpus-average piece scores its static value. MEASURED.
LATENT_SCALE = {P: 0.7635, N: 0.5527, B: 0.4375, R: 0.8504, Q: 0.6045}
# Strength ceilings (Stockfish-16 UCI_Elo scale). Fallback MEASURED (see VERIFICATION.md);
# network ceiling is unmeasured until the user runs the gauntlet with a model.
CEILING = {"fallback": 2395, "network": 2800}
CEILING_STATUS = {"fallback": "MEASURED at Master (fast core, tuned judgment, human brain), 3+0: 9.5/20 vs Stockfish 16 "
                              "UCI_Elo 2400, 5/20 vs 2600, CI 2280-2510; 1+0: ~2220 (CI 2085-2355)",
                  "network": "UNMEASURED - run audit_and_evolve.py with your model"}

# Strength_Preset -> internal Target_ELO dial, so the preset is close to the real strength (D-36).
# 1500 and Max MEASURED vs Stockfish 16 (UCI_Elo scale); 1000 from a JB-vs-JB ladder anchored there;
# 400-800 ESTIMATED from the same ladder (self-play ladders exaggerate gaps; not checked vs humans).
PRESET_DIAL = {"400": 1000, "600": 1100, "800": 1200, "1000": 1385, "1300": 1650, "1500": 1830, "max": 2800}
# Tier classes (D-43): the name a player would recognise -> his internal dial (calibrated in VERIFICATION.md).
TIERS = [  # (UCI value, internal dial, rating band on the Chess.com-style scale, what the tier means)
    ("Novice", 700, "below 1000", "learning how the pieces move; one-move blunders are common"),
    ("Class_E", 1050, "1000-1199", "basic tactical awareness and simple endgames"),
    ("Class_D", 1150, "1200-1399", "fewer big blunders, still misses two-move tactics"),
    ("Class_C", 1380, "1400-1599", "solid fundamentals and basic positional understanding"),
    ("Class_B", 1500, "1600-1799", "clear opening and middlegame plans"),
    ("Class_A", 1650, "1800-1999", "sharper calculation and endgame skill"),
    ("Expert", 1800, "2000-2199", "deep tactical and strategic knowledge"),
    ("Master", 2800, "2200+", "his full strength, the Grandmaster of his own world"),
]
for _name, _dial, _band, _meaning in TIERS:
    PRESET_DIAL[_name.lower()] = _dial

BASES = {  # order: ctrl, thrift, psych, skate, hack, faith, pioneer (section 4.4 I)
    "Fischer": [0.26, 0.10, 0.10, 0.08, 0.22, 0.06, 0.18],
    "Carlsen": [0.16, 0.10, 0.28, 0.18, 0.10, 0.12, 0.06],
    "Sindarov": [0.10, 0.26, 0.10, 0.22, 0.10, 0.06, 0.16],
}
MODES = ["DarkHumble_Observer", "Thrift_Arbitrage", "Skate_Flow", "Faith_Resilient", "GM_Hybrid"]
MODE_BOOST = {"DarkHumble_Observer": ({"psych": 1.6}, 1.5), "Thrift_Arbitrage": ({"thrift": 1.6}, 1.0),
              "Skate_Flow": ({"skate": 1.6}, 1.0), "Faith_Resilient": ({"faith": 1.8}, 1.0),
              "GM_Hybrid": ({}, 1.0)}


def _load_json(name):
    path = os.path.join(HERE, name)
    if os.path.isfile(path):
        try:
            with open(path, "r", encoding="utf-8") as fh:
                return json.load(fh)
        except Exception:
            return None
    return None


def apply_calibration(cal):
    """Override shipped constants from jb18_calibration.json (section 4.0)."""
    if not cal:
        return
    for k, v in cal.get("scale", {}).items():
        if k in SCALE and v > 0:
            SCALE[k] = float(v)
    for k, v in cal.get("latent_scale", {}).items():
        if int(k) in LATENT_SCALE and v > 0:
            LATENT_SCALE[int(k)] = float(v)
    for k, v in cal.get("constants", {}).items():
        if k in C:
            C[k] = float(v)
    for k, v in cal.get("ceiling", {}).items():
        CEILING[k] = int(v)
        CEILING_STATUS[k] = cal.get("ceiling_status", {}).get(k, "from calibration file")
    for k, v in cal.get("elo_table", {}).items():
        if k in ELO_TABLE and len(v) == len(ELO_ANCHORS):
            ELO_TABLE[k] = list(v)


apply_calibration(_load_json("jb18_calibration.json"))


def elo_param(key, elo):
    """Monotone piecewise-linear interpolation of the calibration table."""
    xs, ys = ELO_ANCHORS, ELO_TABLE[key]
    if elo <= xs[0]:
        return ys[0]
    for i in range(1, len(xs)):
        if elo <= xs[i]:
            t = (elo - xs[i - 1]) / (xs[i] - xs[i - 1])
            return ys[i - 1] + t * (ys[i] - ys[i - 1])
    return ys[-1]


def logit(p):
    p = min(max(p, 1e-9), 1 - 1e-9)
    return math.log(p / (1 - p))


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, x))))


def bound(x, key):
    """x_hat = tanh(x / (2 s_x)); zero stays zero (section 4.0)."""
    if x != x:  # NaN guard
        return 0.0
    return math.tanh(x / (2.0 * SCALE[key]))


def tau_of(elo, h_board):
    """tau = tau_min + (tau_max - tau_min) exp(-(ELO-400)/gamma_tau) (1 + nu H_board)."""
    return (C["tau_min"] + (C["tau_max"] - C["tau_min"]) * math.exp(-(elo - 400) / C["gamma_tau"])) \
        * (1 + C["nu"] * h_board)


def b0_of(elo):
    """Blink intercept chosen so p_blink hits the table value at H=0.8, fatigue=0.5, no time pressure."""
    return logit(elo_param("p_blink_ct", elo)) - (C["b1"] * C["blink_ref_H"] + C["b2"] * C["blink_ref_fat"])


# ---------------------------------------------------------------------------
# Bitboard helpers and static exchange evaluation (swap list with x-rays)
# ---------------------------------------------------------------------------
def relrank(sq, color):
    r = sq >> 3
    return r if color == WHITE else 7 - r


def centr(sq):
    """6 minus Manhattan distance to the 4 central squares (0..6)."""
    f, r = sq & 7, sq >> 3
    return 6 - (max(3 - f, f - 4) + max(3 - r, r - 4))


def center_manhattan(sq):
    f, r = sq & 7, sq >> 3
    return max(3 - f, f - 4) + max(3 - r, r - 4)


def attackers_occ(b, color, sq, occ):
    """Attackers of `color` on `sq` given an arbitrary occupancy (needed for x-rays)."""
    rp = chess.BB_RANK_MASKS[sq] & occ
    fp = chess.BB_FILE_MASKS[sq] & occ
    dp = chess.BB_DIAG_MASKS[sq] & occ
    qr = b.queens | b.rooks
    qb = b.queens | b.bishops
    a = ((chess.BB_KING_ATTACKS[sq] & b.kings) | (chess.BB_KNIGHT_ATTACKS[sq] & b.knights)
         | (chess.BB_RANK_ATTACKS[sq][rp] & qr) | (chess.BB_FILE_ATTACKS[sq][fp] & qr)
         | (chess.BB_DIAG_ATTACKS[sq][dp] & qb) | (chess.BB_PAWN_ATTACKS[not color][sq] & b.pawns))
    return a & b.occupied_co[color] & occ


def _see_core(b, frm, to, first_type, gain0, occ, no_xray=False):
    """Swap-list SEE. Returns material balance (cp) for the side making the first capture."""
    gain = [0] * 40
    gain[0] = gain0
    a_type = first_type
    side = not b.color_at(frm)
    from_bb = BB[frm]
    static_att = None
    if no_xray:  # reduced fidelity: only the attackers visible before the exchange starts
        static_att = (attackers_occ(b, WHITE, to, occ), attackers_occ(b, BLACK, to, occ))
    d = 0
    while True:
        d += 1
        gain[d] = VAL[a_type] - gain[d - 1]
        if max(-gain[d - 1], gain[d]) < 0 or d >= 38:
            break
        occ ^= from_bb
        att = (static_att[1 if side == WHITE else 0] & occ) if no_xray else attackers_occ(b, side, to, occ)
        if not att:
            break
        pt = 1
        m = 0
        for pt in (P, N, B, R, Q, K):
            m = att & b.pieces_mask(pt, side)
            if m:
                break
        if pt == K and attackers_occ(b, not side, to, occ ^ (m & -m)):
            break  # king cannot step into a defended square
        from_bb = m & -m
        a_type = Q if (pt == P and (to >> 3) in (0, 7)) else pt
        side = not side
    d -= 1
    while d:
        gain[d - 1] = -max(-gain[d - 1], gain[d])
        d -= 1
    return gain[0]


def see_move(b, move, no_xray=False):
    """SEE of a (legal) move: material won on the destination after best recaptures, in cp.
    Quiet moves return 0 or the negative value of the piece if it can be won."""
    frm, to = move.from_square, move.to_square
    pt = b.piece_type_at(frm)
    occ = b.occupied
    if b.is_castling(move):
        return 0
    if b.is_en_passant(move):
        gain0 = VAL[P]
        occ ^= BB[to - 8 if b.turn == WHITE else to + 8]
    else:
        cap = b.piece_type_at(to)
        gain0 = VAL[cap] if cap else 0
    first = pt
    if move.promotion:
        gain0 += VAL[move.promotion] - VAL[P]
        first = move.promotion
    return _see_core(b, frm, to, first, gain0, occ, no_xray)


def see_target(b, sq, by):
    """SEE for side `by` capturing whatever stands on `sq` with its least valuable attacker."""
    att = attackers_occ(b, by, sq, b.occupied)
    if not att:
        return 0
    for pt in (P, N, B, R, Q, K):
        m = att & b.pieces_mask(pt, by)
        if m:
            frm = (m & -m).bit_length() - 1
            tgt = b.piece_type_at(sq)
            if pt == K and attackers_occ(b, not by, sq, b.occupied ^ BB[frm]):
                return 0
            return _see_core(b, frm, sq, pt, VAL[tgt] if tgt else 0, b.occupied)
    return 0


# ---------------------------------------------------------------------------
# Fallback evaluator (pure Python). Far weaker than network mode.
# ---------------------------------------------------------------------------
def _pst_val(pt, sq, color, eg):
    f = sq & 7
    rr = relrank(sq, color)
    c = centr(sq)
    if pt == P:
        return 6 * rr + (10 if f in (3, 4) and 2 <= rr <= 4 else 0) + (8 * rr if eg else 0)
    if pt == N:
        return 5 * c - 15 - (10 if rr == 0 else 0)
    if pt == B:
        return 3 * c - 4 - (8 if rr == 0 else 0)
    if pt == R:
        return 12 if rr == 6 else 0
    if pt == Q:
        return 2 * c
    if eg:
        return 6 * c
    return (12 if rr == 0 and f in (0, 1, 2, 6, 7) else 0) - 8 * rr


PST_MG = {c: {pt: [_pst_val(pt, s, c, False) for s in range(64)] for pt in range(1, 7)} for c in (WHITE, BLACK)}
PST_EG = {c: {pt: [_pst_val(pt, s, c, True) for s in range(64)] for pt in range(1, 7)} for c in (WHITE, BLACK)}


def nonpawn_material(b, color):
    return sum(M_STATIC[pt] * popcount(b.pieces_mask(pt, color)) for pt in (N, B, R, Q))


def game_phase_eg(b):
    """0 = opening/middlegame, 1 = bare endgame (by non-pawn material)."""
    npm = nonpawn_material(b, WHITE) + nonpawn_material(b, BLACK)
    return min(1.0, max(0.0, 1.0 - npm / 62.0))


def is_passed(b, sq, color):
    f, r = sq & 7, sq >> 3
    enemy = b.pieces_mask(P, not color)
    for ff in (f - 1, f, f + 1):
        if 0 <= ff < 8:
            for s in scan(enemy & chess.BB_FILES[ff]):
                if (color == WHITE and (s >> 3) > r) or (color == BLACK and (s >> 3) < r):
                    return False
    return True


def king_ring(b, color):
    k = b.king(color)
    if k is None:
        return 0
    return chess.BB_KING_ATTACKS[k] | BB[k]


def ring_pressure_fast(b, color):
    """Enemy attackers into `color`'s king ring minus half the defenders (counts only)."""
    ring = king_ring(b, color)
    occ = b.occupied
    s = 0.0
    for sq in scan(ring):
        s += popcount(attackers_occ(b, not color, sq, occ)) - 0.5 * popcount(
            attackers_occ(b, color, sq, occ) & ~b.kings)
    return max(0.0, s)


def static_eval_white(b):
    """Material + light PST + pawn structure + shield, from White's view, in cp."""
    eg = game_phase_eg(b)
    s = 0.0
    for color, sign in ((WHITE, 1), (BLACK, -1)):
        mg_t, eg_t = PST_MG[color], PST_EG[color]
        for pt in range(1, 7):
            mask = b.pieces_mask(pt, color)
            if not mask:
                continue
            tm, te = mg_t[pt], eg_t[pt]
            for sq in scan(mask):
                s += sign * (VAL[pt] if pt != K else 0)
                s += sign * (tm[sq] + eg * (te[sq] - tm[sq]))
        if popcount(b.pieces_mask(B, color)) >= 2:
            s += sign * 30
        pawns = b.pieces_mask(P, color)
        files = [popcount(pawns & chess.BB_FILES[f]) for f in range(8)]
        for f in range(8):
            if files[f] > 1:
                s -= sign * 12 * (files[f] - 1)
            if files[f] and (f == 0 or not files[f - 1]) and (f == 7 or not files[f + 1]):
                s -= sign * 10 * files[f]
        for sq in scan(pawns):
            if is_passed(b, sq, color):
                rr = relrank(sq, color)
                s += sign * (rr * rr * 3) * (0.5 + eg)
        k = b.king(color)
        if k is not None and eg < 0.7:
            kf = k & 7
            shield = 0
            for ff in (kf - 1, kf, kf + 1):
                if 0 <= ff < 8:
                    for ps in scan(pawns & chess.BB_FILES[ff]):
                        if 1 <= relrank(ps, color) - relrank(k, color) <= 2:
                            shield += 1
                            break
            s -= sign * (1 - eg) * 12 * (3 - shield) * (1 if relrank(k, color) <= 1 else 0.5)
    return s


def fallback_value(b, no_xray=False):
    """Gate value v(S) for the side to move, in cp: material after one-ply exchange resolution,
    PST, king safety from the king field, SEE on capture squares and a loose-piece scan."""
    if next(iter(b.generate_legal_moves()), None) is None:
        return -MATE if b.is_check() else 0
    if b.is_insufficient_material() or b.halfmove_clock >= 100:
        return 0
    stm = b.turn
    s = static_eval_white(b) * (1 if stm == WHITE else -1)
    best = 0
    for mv in b.generate_legal_captures():
        g = see_move(b, mv, no_xray)
        if g > best:
            best = g
    hang = []
    occ = b.occupied
    for sq in scan(b.occupied_co[stm] & ~b.kings):
        if attackers_occ(b, not stm, sq, occ):
            g = see_target(b, sq, not stm)
            if g > 0:
                hang.append(g)
    hang.sort(reverse=True)
    h0 = hang[0] if hang else 0
    h1 = hang[1] if len(hang) > 1 else 0
    s += 0.9 * max(0.0, best - 0.5 * h0) - 0.5 * h1
    eg = game_phase_eg(b)
    s -= 6.0 * (1 - eg) * (ring_pressure_fast(b, stm) - ring_pressure_fast(b, not stm))
    if b.is_check():
        s -= 20
    return s


# ---------------------------------------------------------------------------
# Human prior q_human (heuristic tier)
# ---------------------------------------------------------------------------
def heuristic_prior(b, moves=None):
    """q_human(m|S) heuristic: recaptures, checks, captures by SEE sign, development, castling.
    Trait: models what a club player's eye is drawn to first."""
    if moves is None:
        moves = list(b.legal_moves)
    if not moves:
        return {}
    stm = b.turn
    k = b.fullmove_number
    last = b.move_stack[-1] if b.move_stack else None
    last_cap_sq = last.to_square if (last is not None and _was_capture(b)) else None
    occ = b.occupied
    queens_on = bool(b.queens)
    scores = []
    for mv in moves:
        frm, to = mv.from_square, mv.to_square
        pt = b.piece_type_at(frm)
        s = 0.0
        cap = b.is_capture(mv)
        if cap:
            g = see_move(b, mv)
            if g >= 0:
                s += 1.2 + min(2.0, 0.25 * g / 100.0)
                if b.piece_type_at(to) == P:
                    s += 0.3  # tempting pawn grab
            else:
                s -= 0.8
            if last_cap_sq is not None and to == last_cap_sq:
                s += 2.0  # reflexive recapture
        else:
            if attackers_occ(b, not stm, to, occ ^ BB[frm]):
                if see_move(b, mv) < 0:
                    s -= 1.5
        if attackers_occ(b, not stm, frm, occ) and pt != K and see_target(b, frm, not stm) > 0:
            s += 1.0  # rescuing a hanging piece
        if b.gives_check(mv):
            s += 0.8
        if b.is_castling(mv):
            s += 1.5 if k <= 20 else 0.6
        elif pt == K and queens_on:
            s -= 0.7
        if pt in (N, B) and relrank(frm, stm) == 0 and k <= 15:
            s += 0.9
        if pt == P and k <= 6 and (frm & 7) in (3, 4) and relrank(frm, stm) == 1:
            s += 0.6
        if pt == Q and k <= 8:
            s -= 0.4
        if mv.promotion:
            s += 3.0 if mv.promotion == Q else -2.0
        scores.append(s)
    mx = max(scores)
    ex = [math.exp(x - mx) for x in scores]
    z = sum(ex)
    return {m: e / z for m, e in zip(moves, ex)}


def _was_capture(b):
    """True if the last move in the stack was a capture (python-chess keeps no flag)."""
    try:
        mv = b.pop()
    except IndexError:
        return False
    cap = b.is_capture(mv)
    b.push(mv)
    return cap


def norm_entropy(probs):
    """Normalised Shannon entropy in [0, 1] (0 with a single option)."""
    ps = [p for p in probs if p > 0]
    n = len(probs)
    if n <= 1:
        return 0.0
    h = -sum(p * math.log2(p) for p in ps)
    return max(0.0, min(1.0, h / math.log2(n)))


# ---------------------------------------------------------------------------
# Lc0 network contract: 112 input planes, 1858 policy indices (section 4.2)
# ---------------------------------------------------------------------------
def _build_lc0_policy():
    moves = []
    for frm in range(64):
        f0, r0 = frm & 7, frm >> 3
        dests = set()
        for df, dr in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            for d in range(1, 8):
                f, r = f0 + df * d, r0 + dr * d
                if 0 <= f < 8 and 0 <= r < 8:
                    dests.add(r * 8 + f)
                else:
                    break
        for df, dr in ((1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1), (-1, -2), (-2, -1)):
            f, r = f0 + df, r0 + dr
            if 0 <= f < 8 and 0 <= r < 8:
                dests.add(r * 8 + f)
        for to in sorted(dests):
            moves.append((frm, to, None))
    for frm in range(48, 56):
        f0 = frm & 7
        for df in (-1, 0, 1):
            f = f0 + df
            if 0 <= f < 8:
                for pr in ("q", "r", "b"):
                    moves.append((frm, 56 + f, pr))
    assert len(moves) == 1858
    return moves, {m: i for i, m in enumerate(moves)}


LC0_MOVES, LC0_INDEX = _build_lc0_policy()
_PROMO_CH = {Q: "q", R: "r", B: "b"}


def lc0_index(b, move):
    """Map a python-chess move to the Lc0 1858 policy index (side-to-move orientation;
    castling as king-takes-rook; knight promotion uses the plain move; q/r/b promotions explicit)."""
    frm, to = move.from_square, move.to_square
    if b.is_castling(move):
        to = (frm & 56) | (7 if to > frm else 0)
    pr = _PROMO_CH.get(move.promotion) if move.promotion else None
    if b.turn == BLACK:
        frm ^= 56
        to ^= 56
    return LC0_INDEX.get((frm, to, pr))


def snap(b, rep):
    """Absolute piece masks of a position for history planes (P N B R Q K per colour) + repetition flag."""
    return (tuple(b.pieces_mask(pt, WHITE) for pt in range(1, 7)),
            tuple(b.pieces_mask(pt, BLACK) for pt in range(1, 7)), bool(rep))


_BYTE_BITS = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1, bitorder="little")


def _plane(mask):
    by = np.frombuffer(mask.to_bytes(8, "little"), dtype=np.uint8)
    return _BYTE_BITS[by].astype(np.float32)  # row = rank, col = file


def encode112(snaps, stm, castle, rule50):
    """Lc0 classical 112-plane encoding: 8 x (6 ours + 6 theirs + repetition) + 8 aux planes,
    oriented to the current side to move (vertical mirror when Black is to move).
    castle = (we_000, we_00, they_000, they_00)."""
    x = np.zeros((112, 8, 8), dtype=np.float32)
    flip = stm == BLACK
    for i, s in enumerate(snaps[:8]):
        ours, theirs = (s[0], s[1]) if stm == WHITE else (s[1], s[0])
        base = 13 * i
        for j in range(6):
            mo, mt = ours[j], theirs[j]
            if flip:
                mo, mt = chess.flip_vertical(mo), chess.flip_vertical(mt)
            if mo:
                x[base + j] = _plane(mo)
            if mt:
                x[base + 6 + j] = _plane(mt)
        if s[2]:
            x[base + 12] = 1.0
    for j in range(4):
        if castle[j]:
            x[104 + j] = 1.0
    if stm == BLACK:
        x[108] = 1.0
    x[109] = float(rule50)
    x[111] = 1.0
    return x


def castle_flags(b):
    us, them = b.turn, not b.turn
    return (b.has_queenside_castling_rights(us), b.has_kingside_castling_rights(us),
            b.has_queenside_castling_rights(them), b.has_kingside_castling_rights(them))


def q_to_cp(q):
    """Documented monotone map from Lc0 Q in [-1, 1] to centipawns: 90 tan(1.5637541897 q)."""
    q = max(-0.995, min(0.995, float(q)))
    return 90.0 * math.tan(1.5637541897 * q)


class OnnxNet:
    """ONNX policy/value network with the Lc0 contract, shapes read from the model."""

    def __init__(self, path):
        self.ok = False
        self.reason = ""
        self.sess = None
        if not path:
            self.reason = "no model path"
            return
        if _ort is None:
            self.reason = "onnxruntime not installed"
            return
        if not os.path.isfile(path):
            self.reason = "model file not found: %s" % path
            return
        try:
            so = _ort.SessionOptions()
            so.log_severity_level = 3
            self.sess = _ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        except Exception as e:  # pragma: no cover
            self.reason = "onnxruntime failed to load model: %s" % e
            return
        ins = self.sess.get_inputs()
        if len(ins) != 1:
            self.reason = "expected 1 input, model has %d" % len(ins)
            return
        shp = [d if isinstance(d, int) else -1 for d in ins[0].shape]
        if shp[1:] == [112, 8, 8]:
            self.in_layout = "planes"
        elif shp[1:] == [112, 64]:
            self.in_layout = "flat"
        else:
            self.reason = "input shape %s is not [N,112,8,8] or [N,112,64]" % (ins[0].shape,)
            return
        self.in_name = ins[0].name
        self.pol_name = self.val_name = None
        self.val_kind = None
        for o in self.sess.get_outputs():
            last = o.shape[-1] if o.shape and isinstance(o.shape[-1], int) else None
            nm = o.name.lower()
            if last == 1858 and self.pol_name is None:
                self.pol_name = o.name
            elif last == 3 and ("wdl" in nm or self.val_kind is None):
                self.val_name, self.val_kind = o.name, "wdl"
            elif last == 1 and "value" in nm and self.val_kind is None:
                self.val_name, self.val_kind = o.name, "q"
        if self.pol_name is None or self.val_name is None:
            self.reason = "outputs do not contain a 1858 policy and a WDL/Q value head"
            return
        self.ok = True
        self.reason = "loaded %s (%s value head)" % (os.path.basename(path), self.val_kind)

    def run(self, planes):
        x = np.stack(planes).astype(np.float32)
        if self.in_layout == "flat":
            x = x.reshape(x.shape[0], 112, 64)
        pol, val = self.sess.run([self.pol_name, self.val_name], {self.in_name: x})
        pol = np.asarray(pol, dtype=np.float64).reshape(len(planes), -1)
        val = np.asarray(val, dtype=np.float64).reshape(len(planes), -1)
        if self.val_kind == "wdl":
            if (val < 0).any() or (np.abs(val.sum(axis=1) - 1) > 1e-3).any():
                e = np.exp(val - val.max(axis=1, keepdims=True))
                val = e / e.sum(axis=1, keepdims=True)
            q = val[:, 0] - val[:, 2]
        else:
            q = np.clip(val[:, 0], -1, 1)
        return pol, q


def policy_softmax(b, logits, moves):
    """Softmax of network policy logits restricted to legal moves."""
    xs = []
    for m in moves:
        i = lc0_index(b, m)
        xs.append(logits[i] if i is not None else -30.0)
    mx = max(xs)
    ex = [math.exp(v - mx) for v in xs]
    z = sum(ex)
    return {m: e / z for m, e in zip(moves, ex)}


# ---------------------------------------------------------------------------
# Multi-graph state S = (G_att, G_def, G_mob, Phi_pawn, K_field)   (section 4.1)
# ---------------------------------------------------------------------------
NOVEL_TEMPLATES = [  # mainline pawn skeletons (white pawns, black pawns)
    ("a2 b2 c2 d2 e2 f2 g2 h2", "a7 b7 c7 d7 e7 f7 g7 h7"),
    ("a2 b2 c2 d2 e4 f2 g2 h2", "a7 b7 c7 d7 e5 f7 g7 h7"),
    ("a2 b2 c2 d4 e3 f2 g2 h2", "a7 b7 c7 d5 e6 f7 g7 h7"),
    ("a2 b2 c2 e4 f2 g2 h2", "a6 b7 d6 e7 f7 g7 h7"),
    ("a2 b2 c3 d4 e5 f2 g2 h2", "a7 b7 c5 d5 e6 f7 g7 h7"),
    ("a2 b2 c4 d4 e4 f2 g2 h2", "a7 b7 c7 d6 e5 f7 g6 h7"),
    ("a2 b2 c4 d4 e3 f2 g2 h2", "a7 b7 c6 d5 e6 f7 g7 h7"),
    ("a2 b2 c3 d4 e3 f2 g2 h2", "a7 b7 c5 d5 e6 f7 g7 h7"),
]


def _mask_of(s):
    m = 0
    for name in s.split():
        m |= BB[chess.parse_square(name)]
    return m


NOVEL_MASKS = [(_mask_of(w), _mask_of(bk)) for w, bk in NOVEL_TEMPLATES]
HALF = {WHITE: chess.BB_RANK_5 | chess.BB_RANK_6 | chess.BB_RANK_7 | chess.BB_RANK_8,   # enemy half for White
        BLACK: chess.BB_RANK_1 | chess.BB_RANK_2 | chess.BB_RANK_3 | chess.BB_RANK_4}
SECTORS = [("queenside", chess.BB_FILE_A | chess.BB_FILE_B | chess.BB_FILE_C, 1),
           ("center", chess.BB_FILE_D | chess.BB_FILE_E, 3.5),
           ("kingside", chess.BB_FILE_F | chess.BB_FILE_G | chess.BB_FILE_H, 6)]


def pawn_mirror_frac(b):
    """Share of pawns whose mirror square (same file, reflected rank) holds an enemy pawn."""
    wp, bp = b.pieces_mask(P, WHITE), b.pieces_mask(P, BLACK)
    tot = popcount(wp) + popcount(bp)
    if tot == 0:
        return 1.0
    mir = popcount(wp & chess.flip_vertical(bp))
    return 2.0 * mir / tot


def d_novel(b):
    """D_novel(S): pawn-structure asymmetry, unusual material imbalance, distance from mainline
    skeletons, in [0, 1]. Trait: cross-cultural comfort outside standard local patterns."""
    asym = 1.0 - pawn_mirror_frac(b)
    cnt = lambda pt, c: popcount(b.pieces_mask(pt, c))
    imb = (abs(cnt(N, WHITE) - cnt(N, BLACK)) + abs(cnt(B, WHITE) - cnt(B, BLACK))
           + 1.5 * abs(cnt(R, WHITE) - cnt(R, BLACK)) + 2.0 * abs(cnt(Q, WHITE) - cnt(Q, BLACK))) / 4.0
    wp, bp = b.pieces_mask(P, WHITE), b.pieces_mask(P, BLACK)
    best = 1.0
    for tw, tb in NOVEL_MASKS:
        inter = popcount(wp & tw) + popcount(bp & tb)
        uni = popcount(wp | tw) + popcount(bp | tb)
        best = min(best, 1.0 - inter / uni if uni else 0.0)
    return max(0.0, min(1.0, 0.35 * asym + 0.35 * min(1.0, imb) + 0.30 * best))


def book_depth(b, dn):
    """BookDepth(S): 1 at move one, decaying with ply and with novelty."""
    return math.exp(-b.ply() / 16.0) * (1.0 - dn)


def pawn_can_ever_cover(b, sq, color):
    """True if some pawn of `color` could, by advancing, ever defend/attack `sq`."""
    f, r = sq & 7, sq >> 3
    pawns = b.pieces_mask(P, color)
    for ff in (f - 1, f + 1):
        if 0 <= ff < 8:
            for s in scan(pawns & chess.BB_FILES[ff]):
                if (color == WHITE and (s >> 3) < r) or (color == BLACK and (s >> 3) > r):
                    return True
    return False


class Feat:
    """Multi-graph state built once per evaluated Stage-2 position and shared by all terms.
    G_att: attacker masks on all 64 squares; G_def: piece-support graph; G_mob: SEE-safe mobility;
    Phi_pawn: pawn-structure vector; K_field: king-safety potential over 64 squares."""

    def __init__(self, b, me):
        self.b = b
        self.me, self.op = me, not me
        occ = b.occupied
        self.A = {WHITE: [attackers_occ(b, WHITE, s, occ) for s in range(64)],
                  BLACK: [attackers_occ(b, BLACK, s, occ) for s in range(64)]}
        self.pt = {s: b.piece_type_at(s) for s in scan(occ)}
        self.col = {s: b.color_at(s) for s in self.pt}
        self.patt = {s: b.attacks_mask(s) for s in self.pt}
        self.pawn_att = {}
        for c in (WHITE, BLACK):
            m = 0
            for s in scan(b.pieces_mask(P, c)):
                m |= chess.BB_PAWN_ATTACKS[c][s]
            self.pawn_att[c] = m
        self.eg = game_phase_eg(b)
        self.ksq = {WHITE: b.king(WHITE), BLACK: b.king(BLACK)}
        self.kring = {c: king_ring(b, c) for c in (WHITE, BLACK)}
        self._kfield = {}
        self._cache = {}

    # --- G_att weighted -------------------------------------------------
    def watt(self, color, sq, nonking=False):
        s = 0
        for a in scan(self.A[color][sq]):
            t = self.pt[a]
            if nonking and t == K:
                continue
            s += W_ATT[t]
        return s

    def kfield(self, color):
        """K_field in R^64 for the king of `color`: enemy weighted attack minus half own defence."""
        if color not in self._kfield:
            arr = np.zeros(64)
            for sq in range(64):
                arr[sq] = self.watt(not color, sq) - 0.5 * self.watt(color, sq, nonking=True)
            self._kfield[color] = arr
        return self._kfield[color]

    def ring_pressure(self, color):
        """Net weighted pressure into `color`'s 9-square king ring plus missing shield pawns."""
        k = self.ksq[color]
        if k is None:
            return 0.0
        kf = self.kfield(color)
        s = sum(max(0.0, kf[sq]) for sq in scan(self.kring[color]))
        pawns = self.b.pieces_mask(P, color)
        shield = 0
        for ff in ((k & 7) - 1, k & 7, (k & 7) + 1):
            if 0 <= ff < 8:
                for ps in scan(pawns & chess.BB_FILES[ff]):
                    if 1 <= relrank(ps, color) - relrank(k, color) <= 2:
                        shield += 1
                        break
        return s + (1 - self.eg) * 0.5 * (3 - shield)

    # --- loose pieces -----------------------------------------------------
    def loose(self, color):
        """Pieces of `color` attacked and either undefended or attacked by a cheaper unit."""
        out = []
        for s, t in self.pt.items():
            if self.col[s] != color or t == K:
                continue
            att = self.A[not color][s]
            if not att:
                continue
            defended = self.A[color][s]
            cheapest = min(M_STATIC[self.pt[a]] or 99 for a in scan(att))
            if not defended or cheapest < M_STATIC[t]:
                out.append((s, t))
        return out

    # --- G_def: support graph and Fiedler value ---------------------------
    def fiedler(self, color):
        """lambda_2 of the normalised Laplacian of the largest support component, times that
        component's share of non-king material. Repairs the trap that the raw lambda_2 of the
        whole graph is 0 whenever any piece is unsupported."""
        sqs = [s for s in self.pt if self.col[s] == color and self.pt[s] != K]  # king hub excluded (D-03)
        n = len(sqs)
        if n < 2:
            return 0.0
        idx = {s: i for i, s in enumerate(sqs)}
        W = np.zeros((n, n))
        for s in sqs:
            for d in scan(self.patt[s] & self.b.occupied_co[color] & ~self.b.kings):
                i, j = idx[s], idx[d]
                W[i, j] = W[j, i] = 1.0
        seen = [False] * n
        best_comp, best_key = None, (-1, -1)
        for i in range(n):
            if seen[i]:
                continue
            comp, stack = [], [i]
            seen[i] = True
            while stack:
                u = stack.pop()
                comp.append(u)
                for v in np.nonzero(W[u])[0]:
                    if not seen[v]:
                        seen[v] = True
                        stack.append(v)
            mat = sum(M_STATIC[self.pt[sqs[u]]] for u in comp)
            key = (len(comp), mat)
            if key > best_key:
                best_key, best_comp = key, comp
        total = sum(M_STATIC[self.pt[s]] for s in sqs)
        if best_comp is None or len(best_comp) < 2 or total == 0:
            return 0.0
        sub = W[np.ix_(best_comp, best_comp)]
        deg = sub.sum(axis=1)
        dinv = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
        L = np.eye(len(best_comp)) - dinv[:, None] * sub * dinv[None, :]
        ev = np.linalg.eigvalsh(L)
        lam2 = float(ev[1]) if len(ev) > 1 else 0.0
        share = best_key[1] / total
        return max(0.0, lam2) * share

    def overload(self, color):
        """Omega_ov: for each piece, attacked units it alone defends, minus one, floored at zero,
        weighted by the mean value of what it guards."""
        guards = {}
        for s, t in self.pt.items():
            if self.col[s] != color or t == K or not self.A[not color][s]:
                continue
            d = self.A[color][s]
            if popcount(d) == 1:
                g = d.bit_length() - 1
                guards.setdefault(g, []).append(M_STATIC[t] or 1)
        tot = 0.0
        for g, vals in guards.items():
            if len(vals) > 1:
                tot += (len(vals) - 1) * (sum(vals) / len(vals))
        return tot

    # --- G_mob / latent value --------------------------------------------
    def latent(self, s):
        """V_latent(p): safe mobility, enemy-half control, uncontested line length, king-ring
        pressure and support of own pawn breaks, scaled per piece type (pawns)."""
        t, c = self.pt[s], self.col[s]
        b = self.b
        if t == K:
            return 0.0
        if t == P:
            rr = relrank(s, c)
            raw = 0.5 + 0.25 * rr + (0.5 * rr if is_passed(b, s, c) else 0.0) \
                + (0.5 if self.A[c][s] & b.pieces_mask(P, c) else 0.0)
            return raw * LATENT_SCALE[P]
        att = self.patt[s]
        own = b.occupied_co[c]
        enemy_pawn_att = self.pawn_att[not c]
        safe = popcount(att & ~own & ~enemy_pawn_att)
        half = popcount(att & HALF[c])
        line = 0
        if t in (B, Q):
            line += popcount(att & chess.BB_DIAG_MASKS[s])
        if t in (R, Q):
            f = s & 7
            fp = b.pawns & chess.BB_FILES[f]
            line += 2 if not fp else (1 if not (fp & own) else 0)
            line += 0.5 * popcount(att & chess.BB_FILE_MASKS[s])
        ring = popcount(att & self.kring[not c])
        breaks = popcount(att & self.lever_squares(c))
        raw = safe + half + 0.5 * line + 1.5 * ring + breaks
        return raw * LATENT_SCALE[t]

    def lever_squares(self, c):
        key = ("lever", c)
        if key not in self._cache:
            m = 0
            for s in scan(self.b.pieces_mask(P, c)):
                tgt = s + 8 if c == WHITE else s - 8
                if 0 <= tgt < 64 and not (self.b.occupied & BB[tgt]):
                    if chess.BB_PAWN_ATTACKS[c][tgt] & self.b.pieces_mask(P, not c):
                        m |= BB[tgt]
            self._cache[key] = m
        return self._cache[key]

    def outposts(self, c):
        """Outpost squares for `c`: enemy half, never attackable by an enemy pawn, occupied by or
        one move away from a knight/bishop of `c`. Returns list of (sq, power, defence_cost)."""
        key = ("out", c)
        if key in self._cache:
            return self._cache[key]
        b = self.b
        minors = b.pieces_mask(N, c) | b.pieces_mask(B, c)
        reach = 0
        for s in scan(minors):
            reach |= self.patt[s]
        reach |= minors
        cand = ((reach & ~b.occupied_co[c]) | minors) & HALF[c] & ~b.pawns
        ek = self.ksq[not c]
        out = []
        for sq in scan(cand):
            rr = relrank(sq, c)
            if rr < 4 or rr > 6:
                continue
            if pawn_can_ever_cover(b, sq, not c):
                continue
            power = 0.4 * (rr - 3) / 3.0 + 0.3 * centr(sq) / 6.0
            if ek is not None:
                power += 0.3 * (1 - chess.square_distance(sq, ek) / 7.0)
            occupied = bool(minors & BB[sq])
            if not occupied:
                power *= 0.5
            cost = popcount(self.A[c][sq] & ~b.pieces_mask(P, c))
            out.append((sq, power, cost))
        self._cache[key] = out
        return out

    def space(self, c):
        """Squares in the enemy half attacked by `c` and not attacked by enemy pawns."""
        m = 0
        for s, t in self.pt.items():
            if self.col[s] == c:
                m |= self.patt[s]
        return popcount(m & HALF[c] & ~self.pawn_att[not c])

    # --- system gaps (G_hack sub-features) --------------------------------
    def holes(self, c_owner):
        """Colour-complex holes in `c_owner`'s camp: their 3rd/4th ranks plus king zone squares that
        no pawn of theirs can ever cover. Weighted up near their king and if the bishop of that
        square colour is missing; returns (score, dark_count, light_count)."""
        b = self.b
        k = self.ksq[c_owner]
        bishops = b.pieces_mask(B, c_owner)
        has_dark = bool(bishops & chess.BB_DARK_SQUARES)
        has_light = bool(bishops & chess.BB_LIGHT_SQUARES)
        zone = 0
        for sq in range(64):
            rr = relrank(sq, c_owner)
            if rr in (2, 3):
                zone |= BB[sq]
        if k is not None:
            zone |= chess.BB_KING_ATTACKS[k]
        zone &= ~b.pieces_mask(P, c_owner)
        score, dark, light = 0.0, 0, 0
        for sq in scan(zone):
            if pawn_can_ever_cover(b, sq, c_owner):
                continue
            if relrank(sq, c_owner) < 1:
                continue
            w = 1.0
            if k is not None and chess.square_distance(sq, k) <= 2:
                w *= 2.0
            is_dark = bool(BB[sq] & chess.BB_DARK_SQUARES)
            if (is_dark and not has_dark) or (not is_dark and not has_light):
                w *= 1.5
            if self.A[not c_owner][sq]:
                w *= 1.5
            score += w
            if is_dark:
                dark += 1
            else:
                light += 1
        return score, dark, light

    def pawn_bases(self, c_owner):
        """PawnBaseExposure: chain bases, backward and isolated pawns of `c_owner`, each weighted
        by 1 + max(0, attackers - defenders). Returns (score, worst_square)."""
        b = self.b
        pawns = b.pieces_mask(P, c_owner)
        score, worst, worst_w = 0.0, None, 0.0
        for s in scan(pawns):
            f = s & 7
            defended_by_pawn = bool(chess.BB_PAWN_ATTACKS[not c_owner][s] & pawns)
            supports = bool(chess.BB_PAWN_ATTACKS[c_owner][s] & pawns)
            adj = 0
            for ff in (f - 1, f + 1):
                if 0 <= ff < 8:
                    adj |= pawns & chess.BB_FILES[ff]
            isolated = adj == 0
            backward = False
            if not isolated and not defended_by_pawn:
                behind_ok = any(relrank(a, c_owner) <= relrank(s, c_owner) for a in scan(adj))
                stop = s + 8 if c_owner == WHITE else s - 8
                if not behind_ok and 0 <= stop < 64 and (self.pawn_att[not c_owner] & BB[stop]):
                    backward = True
            base = supports and not defended_by_pawn
            if base or backward or isolated:
                w = 1.0 + max(0, popcount(self.A[not c_owner][s]) - popcount(self.A[c_owner][s]))
                score += w
                if w > worst_w:
                    worst_w, worst = w, s
        return score, worst

    def xray_tension(self, c):
        """Pins, skewers and x-rays by `c`'s sliders through one enemy blocker onto a more valuable
        or undefended enemy unit. Returns (score, target_square)."""
        score, tgt = 0.0, None
        for s, t in self.pt.items():
            if self.col[s] != c or t not in (B, R, Q):
                continue
            dirs = []
            if t in (R, Q):
                dirs += [(1, 0), (-1, 0), (0, 1), (0, -1)]
            if t in (B, Q):
                dirs += [(1, 1), (1, -1), (-1, 1), (-1, -1)]
            f0, r0 = s & 7, s >> 3
            for df, dr in dirs:
                f, r = f0 + df, r0 + dr
                first = None
                while 0 <= f < 8 and 0 <= r < 8:
                    sq = r * 8 + f
                    if sq in self.pt:
                        if first is None:
                            if self.col[sq] == c:
                                break
                            first = sq
                        else:
                            if self.col[sq] != c:
                                u, v = self.pt[sq], self.pt[first]
                                if VAL[u] > VAL[v] or not self.A[not c][sq]:
                                    w = (4.0 if u == K else M_STATIC[u]) / 3.0
                                    score += w
                                    tgt = sq
                            break
                    f += df
                    r += dr
        return score, tgt

    def escape_deficit(self, c):
        """1 - share of safe flight squares of `c`'s king."""
        k = self.ksq[c]
        if k is None:
            return 0.0
        adj = chess.BB_KING_ATTACKS[k]
        tot = popcount(adj)
        safe = 0
        for sq in scan(adj & ~self.b.occupied_co[c]):
            if not self.A[not c][sq]:
                safe += 1
        return 1.0 - safe / tot

    def counterplay(self, c):
        """CounterplayVectors: passed pawns (by advancement), king-ring attacks, heavy pieces on open lines."""
        b = self.b
        s = 0.0
        for p in scan(b.pieces_mask(P, c)):
            if is_passed(b, p, c):
                s += (relrank(p, c) / 7.0) ** 2
        ring = self.kring[not c]
        att = 0
        for sq in scan(ring):
            if self.A[c][sq]:
                att += 1
        s += att / 9.0
        for h in scan(b.pieces_mask(R, c) | b.pieces_mask(Q, c)):
            if not (b.pieces_mask(P, c) & chess.BB_FILES[h & 7]):
                s += 0.5
        return s


# ---------------------------------------------------------------------------
# Term functions (section 4.4). Each returns the RAW term and a dict of reasons.
# ---------------------------------------------------------------------------
def term_ctrl(F, see_cp):
    """(A) V_ctrl = c1(l2_self - l2_opp) + c2(Om_opp - Om_self) + c3(K_attack - K_vuln) + c4 dM_eff.
    Trait: robotics/automation - the board as a coupled control network."""
    me, op = F.me, F.op
    l2s, l2o = F.fiedler(me), F.fiedler(op)
    om_s, om_o = F.overload(me), F.overload(op)
    katt, kvul = F.ring_pressure(op), F.ring_pressure(me)
    dm = see_cp / 100.0 - 0.5 * sum(M_STATIC[t] for _, t in F.loose(me))
    v = C["c1"] * (l2s - l2o) + C["c2"] * (om_o - om_s) + C["c3"] * (katt - kvul) + C["c4"] * dm
    parts = {"cohesion": C["c1"] * (l2s - l2o), "overload": C["c2"] * (om_o - om_s),
             "king": C["c3"] * (katt - kvul), "exchange": C["c4"] * dm}
    return v, {"parts": parts, "l2": l2s}


def term_thrift(F):
    """(B) A_thrift = sum ln((V_lat+d)/(M+d)) I[V_lat>M] + g_sq sum OutpostPower/(1+DefCost)
    - g_bloat sum max(0, M - V_lat). Trait: thrift arbitrage - undervalued assets."""
    me = F.me
    d = C["thrift_delta"]
    gain, bloat, best = 0.0, 0.0, (0.0, None, 0.0)
    for s, t in F.pt.items():
        if F.col[s] != me or t == K:
            continue
        v = F.latent(s)
        m = M_STATIC[t]
        if v > m:
            g = math.log((v + d) / (m + d))
            gain += g
            if g > best[0]:
                best = (g, s, v)
        else:
            bloat += m - v
    outp = 0.0
    best_out = None
    for sq, power, cost in F.outposts(me):
        val = power / (1.0 + cost)
        outp += val
        if best_out is None or val > best_out[1]:
            best_out = (sq, val)
    v = gain + C["gamma_sq"] * outp - C["gamma_bloat"] * bloat
    return v, {"best": best, "outpost": best_out}


def term_psych(h_opp, q_hard, dn):
    """(C) C_psych = H_opp * Q_hard * (1 + kappa_novel D_novel).
    Trait: quiet observer - maximise the opponent's cognitive load."""
    return h_opp * q_hard * (1.0 + C["kappa_novel"] * dn)


def weakest_sector(F, owner):
    """Sector (wing/centre) of `owner`'s camp with the highest gap density."""
    best, best_w = SECTORS[1], -1.0
    k = F.ksq[owner]
    for sec in SECTORS:
        name, mask, fc = sec
        w = 0.0
        b = F.b
        for sq in scan(mask & ~b.pieces_mask(P, owner)):
            if relrank(sq, owner) in (2, 3) and not pawn_can_ever_cover(b, sq, owner):
                w += 1.0
        for p in scan(b.pieces_mask(P, owner) & mask):
            if not (chess.BB_PAWN_ATTACKS[not owner][p] & b.pieces_mask(P, owner)):
                w += 0.5
        if k is not None and BB[k] & mask:
            w += 2.0
        if w > best_w:
            best, best_w = sec, w
    return best


def term_skate(F, root_space, move, castle, k, mover_type, from_attacked_bad):
    """(D) F_skate = d1 A_vec + d2 M_kin + d3 E_jog(k) dSpace.
    Trait: skateboarding/jogging - kinetic flow, harmony, endurance pressure."""
    me, op = F.me, F.op
    name, _, fc = weakest_sector(F, op)
    tf, tr = fc, (5 if me == WHITE else 2)
    cosines = []
    for s, t in F.pt.items():
        if F.col[s] != me or t in (P, K):
            continue
        att = F.patt[s]
        if not att:
            continue
        xs = [a & 7 for a in scan(att)]
        ys = [a >> 3 for a in scan(att)]
        vx, vy = sum(xs) / len(xs) - (s & 7), sum(ys) / len(ys) - (s >> 3)
        dx, dy = tf - (s & 7), tr - (s >> 3)
        nv, nd = math.hypot(vx, vy), math.hypot(dx, dy)
        if nv > 1e-9 and nd > 1e-9:
            cosines.append((vx * dx + vy * dy) / (nv * nd))
    a_vec = sum(cosines) / len(cosines) if cosines else 0.0
    # momentum continuity
    frm, to = move.from_square, move.to_square
    fwd = relrank(to, me) - relrank(frm, me)
    purposes = 0
    b = F.b
    if to in F.patt:
        newatt = F.patt[to]
        ops = b.occupied_co[op] & ~b.pawns
        if newatt & ops:
            purposes += 1
        if newatt & F.kring[op]:
            purposes += 1
        if centr(to) > centr(frm):
            purposes += 1
        own_attacked = [s for s in scan(b.occupied_co[me]) if F.A[op][s] and s != to]
        if any(newatt & BB[s] for s in own_attacked):
            purposes += 1
    if castle:
        purposes += 2
    retreat_pen = 1.0 if (fwd < 0 and not from_attacked_bad and mover_type != K) else 0.0
    m_kin = 0.15 * max(-2, min(3, fwd)) + 0.25 * purposes - 0.5 * retreat_pen
    e_jog = 1.0 + C["eps_jog"] * (1.0 - math.exp(-k / 40.0))
    dspace = (F.space(me) - F.space(op)) - root_space
    v = C["d1"] * a_vec + C["d2"] * m_kin + C["d3"] * e_jog * dspace
    return v, {"sector": name, "a_vec": a_vec, "purposes": purposes, "dspace": dspace}


def term_hack(F):
    """(E) G_hack = e1 ColorComplexHoles_opp + e2 PawnBaseExposure_opp + e3 PinXRayTension
    + e4 KingEscapeDeficit. Trait: hacker/modder - undocumented structural seams."""
    me, op = F.me, F.op
    hs, dark, light = F.holes(op)
    pb, pb_sq = F.pawn_bases(op)
    xr_s, xr_t = F.xray_tension(me)
    xr_o, _ = F.xray_tension(op)
    ked = F.escape_deficit(op) - F.escape_deficit(me)
    parts = {"holes": C["e1"] * hs, "bases": C["e2"] * pb, "xray": C["e3"] * (xr_s - xr_o),
             "escape": C["e4"] * ked}
    v = sum(parts.values())
    return v, {"parts": parts, "dark": dark, "light": light, "base_sq": pb_sq, "xray_sq": xr_t}


def term_faith(F, dE, c_psych_hat, retention):
    """(F) R_faith = I[dE<-eps](1 - e^{-rho|dE|})(r1 C_psych + r2 Counterplay + r3 PieceRetention).
    Trait: faith - no tilt when behind; calm maximum-counterplay complications."""
    if dE >= -C["eps"]:
        return 0.0, {"active": False}
    g = 1.0 - math.exp(-C["rho"] * abs(dE))
    cp = F.counterplay(F.me)
    v = g * (C["r1"] * c_psych_hat + C["r2"] * cp + C["r3"] * retention)
    return v, {"active": True, "counterplay": cp}


def piece_retention(cap, mover, move, child):
    """PieceRetention: positive when the move keeps pieces (queens above all), negative when it simplifies."""
    pr = 0.0
    if cap and cap != P:
        pr -= M_STATIC[cap] / 9.0
    if child.queens and popcount(child.queens) >= 2:
        pr += 0.15
    if mover == Q:
        qsq = move.to_square
        if attackers_occ(child, child.turn, qsq, child.occupied) & child.pieces_mask(Q, child.turn):
            pr -= 0.5  # offers a queen trade
    return pr


def symmetry_cliche(b):
    """SymmetryCliche: mirror symmetry of pawns (0.7) and minor pieces (0.3)."""
    pm = pawn_mirror_frac(b) if b.pawns else 0.0
    wm = b.pieces_mask(N, WHITE) | b.pieces_mask(B, WHITE)
    bm = b.pieces_mask(N, BLACK) | b.pieces_mask(B, BLACK)
    tot = popcount(wm) + popcount(bm)
    mm = 2.0 * popcount(wm & chess.flip_vertical(bm)) / tot if tot else 0.0
    return 0.7 * pm + 0.3 * mm


def mechanical_repetition(root, move, see_cp, from_attacked_bad):
    """1 if the move undoes one of our last two moves (within 4 plies) or repeats a position,
    with no tactical reason by SEE."""
    if (root.is_capture(move) and see_cp >= 0) or from_attacked_bad:
        return 0.0
    st = root.move_stack
    for back in (2, 4):
        if len(st) >= back:
            pm = st[-back]
            if pm.to_square == move.from_square and pm.from_square == move.to_square:
                return 1.0
    root.push(move)
    rep = root.is_repetition(2)
    root.pop()
    return 1.0 if rep else 0.0


def is_quiet(b, move):
    return not (b.is_capture(move) or move.promotion or b.gives_check(move))


def term_mopup(child, me, dE):
    """(J) E_mopup = mu1 CMD(K_opp) + mu2 (14 - MD(K_self,K_opp)) + mu3 PassedPawnAdvancement,
    components in [0,1], sum of mu = 0.5. Active when opp non-pawn material <= 5 and dE > +2."""
    op = not me
    if nonpawn_material(child, op) > 5 or dE <= 2.0:
        return 0.0
    ko, ks = child.king(op), child.king(me)
    if ko is None or ks is None:
        return 0.0
    cmd = center_manhattan(ko) / 6.0
    md = chess.square_manhattan_distance(ks, ko)
    close = (14 - md) / 14.0
    adv = 0.0
    for p in scan(child.pieces_mask(P, me)):
        if is_passed(child, p, me):
            adv = max(adv, relrank(p, me) / 7.0)
    return C["mu1"] * cmd + C["mu2"] * close + C["mu3"] * adv


# ---------------------------------------------------------------------------
# Pioneer: transient features at the root (section 4.4 G)
# ---------------------------------------------------------------------------
def transient_features(root, me):
    """F_transient(S): open/half-open files no rook holds, uncovered outposts, unguarded pawn-break
    squares and tempo-gaining developments. Each: (kind, key, claim(move)->bool)."""
    feats = []
    b = root
    rooks_any = b.rooks
    own_p = b.pieces_mask(P, me)
    heavy = b.pieces_mask(R, me) | b.pieces_mask(Q, me)
    for f in range(8):
        fm = chess.BB_FILES[f]
        if own_p & fm or rooks_any & fm:
            continue
        if heavy:
            feats.append(("file", f))
    F0 = Feat(b, me)
    for sq, power, cost in F0.outposts(me):
        if not (b.occupied & BB[sq]):
            feats.append(("outpost", sq))
    for s in scan(own_p):
        tgt = s + 8 if me == WHITE else s - 8
        if 0 <= tgt < 64 and not (b.occupied & BB[tgt]):
            if chess.BB_PAWN_ATTACKS[me][tgt] & b.pieces_mask(P, not me) and not F0.A[not me][tgt]:
                feats.append(("break", tgt))
    if b.fullmove_number <= 15:
        for mv in b.legal_moves:
            pt = b.piece_type_at(mv.from_square)
            if pt in (N, B) and relrank(mv.from_square, me) == 0 and not b.is_capture(mv):
                att = chess.BB_KNIGHT_ATTACKS[mv.to_square] if pt == N else \
                    chess.BB_DIAG_ATTACKS[mv.to_square][chess.BB_DIAG_MASKS[mv.to_square] & b.occupied]
                tg = att & b.occupied_co[not me] & ~b.pawns & ~b.kings
                if tg and see_move(b, mv) >= 0:
                    feats.append(("tempo", (mv.from_square, mv.to_square)))
    return feats


def claims(root, move, feat):
    kind, key = feat
    pt = root.piece_type_at(move.from_square)
    if kind == "file":
        return pt in (R, Q) and (move.to_square & 7) == key and (move.from_square & 7) != key
    if kind == "outpost":
        return pt in (N, B) and move.to_square == key
    if kind == "break":
        return pt == P and move.to_square == key
    if kind == "tempo":
        return (move.from_square, move.to_square) == key
    return False


def neutralizes(nb, reply, feat, me):
    """Does opponent reply `reply` (from the null-move position nb) occupy/neutralise feature?"""
    kind, key = feat
    op = not me
    pt = nb.piece_type_at(reply.from_square)
    nb.push(reply)
    try:
        if kind == "file":
            return pt in (R, Q) and (reply.to_square & 7) == key or \
                (pt == P and (reply.to_square & 7) == key)
        if kind == "outpost":
            return reply.to_square == key or bool(attackers_occ(nb, op, key, nb.occupied) & (nb.knights | nb.bishops))
        if kind == "break":
            return reply.to_square == key or bool(attackers_occ(nb, op, key, nb.occupied))
        if kind == "tempo":
            return bool(attackers_occ(nb, op, key[1], nb.occupied)) or reply.to_square == key[1]
    finally:
        nb.pop()
    return False


# ---------------------------------------------------------------------------
# The engine core
# ---------------------------------------------------------------------------
class Decision:
    __slots__ = ("move", "think", "info", "rationale", "compute", "score_cp", "evals", "calc_nodes", "calc_depth")

    def __init__(self):
        self.calc_nodes = 0
        self.calc_depth = 0


class JB18Core:
    """Two-stage zero-tree decision core. Stateless per position except session state
    (focus process, mood, rng, clock memory)."""

    def __init__(self, seed=0):
        self.opts = {"Target_ELO": 1987, "ONNX_Model_Path": "", "Human_Prior_Model_Path": "",
                     "Personality_Mode": "DarkHumble_Observer", "Session_Mood_Drift": 100,
                     "Human_Blink_Enabled": True, "Human_Clock_Enabled": True, "Human_Calculation": True,
                     "Opening_Knowledge": True, "Learning": True, "Jerich_Gambit": True, "Fast_Core": True, "Human_Brain": True, "Master_Instinct": True, "Strength_Preset": "Master",
                     "Fischer_Blend": 33, "Carlsen_Blend": 34, "Sindarov_Blend": 33, "Seed": seed}
        self.stop_ev = None
        self.calc_tt, self.calc_hist = {}, {}
        self.book = Book()
        self.instinct = Instinct()
        self.master_book = {}
        try:
            with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "jb18_masterbook.json"),
                      encoding="utf-8") as fh:
                self.master_book = json.load(fh).get("book", {})
        except Exception:
            self.master_book = {}
        self.memory = Memory()
        self.signature, _ = build_signature()
        self.net = None
        self.hnet = None
        self.net_status = "fallback (no model)"
        self._loaded_paths = (None, None)
        self.theta = {"gain": [1.0] * 7, "lambda": 1.0, "alpha_gm": None, "version": 0}
        wj = _load_json("jb18_weights.json")
        if wj and "theta" in wj:
            t = wj["theta"]
            self.theta["gain"] = [float(x) for x in t.get("gain", self.theta["gain"])][:7]
            self.theta["lambda"] = float(t.get("lambda", 1.0))
            self.theta["alpha_gm"] = t.get("alpha_gm")
            self.theta["version"] = int(wj.get("version", 0))
        self.game_index = 0
        self.eta = C["mu_focus"]
        self.brain = Brain(random.Random(seed * 7919 + 17))
        self.reseed()
        self.new_game()

    # --- session state ---------------------------------------------------
    def reseed(self):
        s = int(self.opts["Seed"])
        if s == 0:
            s = int.from_bytes(os.urandom(6), "little")
        self.base_seed = s
        self.rng = random.Random(s)
        self.eta = C["mu_focus"]
        self.game_index = 0

    def set_option(self, name, value):
        if name not in self.opts:
            return
        cur = self.opts[name]
        if isinstance(cur, bool):
            self.opts[name] = str(value).strip().lower() in ("true", "1", "on", "yes")
        elif isinstance(cur, int):
            try:
                self.opts[name] = int(float(value))
            except ValueError:
                return
        else:
            self.opts[name] = str(value).strip()
        if name == "Strength_Preset":
            pv = self.opts[name].strip().lower()
            if pv in PRESET_DIAL:
                self.opts["Target_ELO"] = PRESET_DIAL[pv]
            self.draw_mood(redraw=False)
        if name == "Seed":
            self.reseed()
            self.new_game()
        if name in ("Personality_Mode", "Session_Mood_Drift", "Fischer_Blend", "Carlsen_Blend",
                    "Sindarov_Blend", "Target_ELO"):
            self.draw_mood(redraw=False)

    def ensure_models(self):
        paths = (self.opts["ONNX_Model_Path"], self.opts["Human_Prior_Model_Path"])
        if paths == self._loaded_paths:
            return
        self._loaded_paths = paths
        self.net = self.hnet = None
        msgs = []
        if paths[0]:
            n = OnnxNet(paths[0])
            if n.ok:
                self.net = n
                msgs.append("network gate: " + n.reason)
            else:
                msgs.append("network declined (%s); using fallback gate" % n.reason)
        if paths[1]:
            h = OnnxNet(paths[1])
            if h.ok:
                self.hnet = h
                msgs.append("human prior: " + h.reason)
            else:
                msgs.append("human prior declined (%s)" % h.reason)
        self.net_status = "; ".join(msgs) if msgs else "fallback (no model)"

    def mode(self):
        return "network" if self.net is not None else "fallback"

    def dial(self):
        """Strength dial in use: the preset's calibrated dial, or Target_ELO when the preset is Custom."""
        return PRESET_DIAL.get(str(self.opts["Strength_Preset"]).strip().lower(), int(self.opts["Target_ELO"]))

    def effective_elo(self):
        req = int(self.dial())
        ceil = CEILING[self.mode()]
        return min(req, ceil), req > ceil, ceil

    def alpha_gm(self):
        a = np.array([self.opts["Fischer_Blend"], self.opts["Carlsen_Blend"], self.opts["Sindarov_Blend"]],
                     dtype=float)
        a = np.maximum(a, 1e-3)
        if self.theta.get("alpha_gm"):  # evolved tilt applied on top of the user's blend options
            a = a * np.maximum(np.array(self.theta["alpha_gm"], dtype=float), 1e-3) * 3.0
        return a / a.sum()

    def draw_mood(self, redraw=True):
        """alpha_g ~ Dirichlet(kappa_mood alpha_GM); w_g = (sum alpha basis) * (1 + eps_session)."""
        drift = max(0, min(100, int(self.opts["Session_Mood_Drift"]))) / 100.0
        a_gm = self.alpha_gm()
        if redraw or not hasattr(self, "_mood_draw"):
            g = [self.rng.gammavariate(max(1e-3, C["kappa_mood"] * x), 1.0) for x in a_gm]
            ad = np.array(g) / sum(g)
            eps = [self.rng.gauss(0, 1) for _ in range(8)]
            self._mood_draw = (ad, eps)
        ad, eps = self._mood_draw
        alpha = (1 - drift) * a_gm + drift * ad
        sig = elo_param("sigma_mood", self.dial()) * drift
        e = np.clip(np.array(eps[:7]) * sig, -0.2, 0.2)
        basis = alpha[0] * np.array(BASES["Fischer"]) + alpha[1] * np.array(BASES["Carlsen"]) \
            + alpha[2] * np.array(BASES["Sindarov"])
        w = basis * (1 + e) * np.array(self.theta["gain"])
        boost, lam_boost = MODE_BOOST.get(self.opts["Personality_Mode"], ({}, 1.0))
        tot = w.sum()
        for k_, f in boost.items():
            w[TERMS.index(k_)] *= f
        w = w * tot / w.sum()
        lam = (C["lambda"] + C["lambda_carlsen"] * alpha[1]) * lam_boost * self.theta["lambda"]
        lam *= 1 + max(-0.2, min(0.2, eps[7] * sig))
        self.alpha = alpha
        if hasattr(self, "brain") and self.opts.get("Human_Brain", True):
            w = np.array(self.brain.inspire_weights(list(w), TERMS[:7]))  # today's master inspiration (D-46)
        self.w = w
        self.lam = float(lam)

    def new_game(self):
        """ucinewgame: partial focus reset, fresh mood, clock memory cleared."""
        if self.opts["Seed"]:
            self.rng = random.Random(self.base_seed * 1000003 + self.game_index)
        self.game_index += 1
        self.eta = C["mu_focus"] + C["ou_reset"] * (self.eta - C["mu_focus"])
        self.max_clock = 0.0
        self.calc_tt, self.calc_hist = {}, {}  # his memory of this game's calculations
        if self.opts.get("Fast_Core", True):
            core_newgame()
        self.brain.rng = random.Random(self.rng.random())
        self.brain.new_game()
        self.draw_mood(redraw=True)
        # a favourite, not a habit: most games he brings the Jerich Gambit, some days he does not (D-38)
        self.jerich_today = self.rng.random() < 0.75

    def advance_focus(self):
        """Exact OU discretisation, Delta = 1 move."""
        th, mu, sg = C["theta_ou"], C["mu_focus"], C["sigma_ou"]
        e = math.exp(-th)
        sd = sg * math.sqrt((1 - math.exp(-2 * th)) / (2 * th))
        self.eta = mu + (self.eta - mu) * e + sd * self.rng.gauss(0, 1)
        self.eta = max(-1.0, min(1.0, self.eta))

    # --- Stage 1 helpers --------------------------------------------------
    def _calc_time(self, clock):
        """Seconds the calculation may use for this move (the human clock may then add more)."""
        mode = clock.get("mode", "none")
        if mode == "movetime":
            return 0.75 * clock["movetime"]
        if mode == "clock":
            T = clock["my_time"]
            inc = clock.get("my_inc", 0.0)
            mtg = clock.get("movestogo")
            per = T / max(2, mtg) if mtg else T / 35.0
            return max(0.02, min(per + 0.6 * inc, 0.1 * T))
        if mode == "infinite":
            return 120.0
        return 5.0

    def _values_fallback(self, work, moves, no_xray):
        vals = []
        for m in moves:
            work.push(m)
            vals.append(-fallback_value(work, no_xray))
            work.pop()
        return vals

    def _hist_snaps(self, work, depth=7):
        """Snapshots of the current position and up to `depth` predecessors, newest first."""
        out = []
        popped = []
        for i in range(depth + 1):
            out.append(snap(work, work.is_repetition(2)))
            if not work.move_stack:
                break
            popped.append(work.pop())
        for m in reversed(popped):
            work.push(m)
        return out

    def _encode(self, work, hist_tail):
        s = snap(work, work.is_repetition(2))
        return encode112([s] + hist_tail, work.turn, castle_flags(work), work.halfmove_clock)

    @staticmethod
    def _terminal_cp(b):
        if b.is_checkmate():
            return -MATE
        if b.is_stalemate() or b.is_insufficient_material() or b.halfmove_clock >= 100 or b.is_repetition(3):
            return 0
        return None

    # --- main decision -------------------------------------------------------
    def think(self, board, clock=None, want_rationale=True, forced_elo=None):
        """Choose a move for board.turn. clock = dict(mode, my_time, my_inc, movestogo, movetime) in s."""
        t0 = time.perf_counter()
        self.ensure_models()
        elo = int(forced_elo or self.dial())  # parameters follow the dial (deviation D-11)
        work = board.copy()
        me = work.turn
        moves = list(work.legal_moves)
        n = len(moves)
        evals = 0
        self.advance_focus()
        eta = self.eta
        dec = Decision()
        dec.info = {"blink": False, "forced": False, "elo": elo}
        clock = clock or {}
        if clock.get("my_time"):
            self.max_clock = max(self.max_clock, clock["my_time"])
        U = 0.0
        if clock.get("my_time") and self.max_clock > 0:
            U = max(0.0, min(1.0, 1 - clock["my_time"] / (0.2 * self.max_clock)))
        K_ = int(round(elo_param("K", elo)))
        budget = 1 + n + 5 * K_ + 6
        no_xray = self.rng.random() > elo_param("phi", elo)
        net = self.net
        # ---- Stage 1: root + every child in one batch -------------------------
        child_pol = {}
        if net is not None:
            tail = self._hist_snaps(work, 6)
            planes = [encode112(tail, work.turn, castle_flags(work), work.halfmove_clock)]
            for m in moves:
                work.push(m)
                planes.append(self._encode(work, tail[:7]))
                work.pop()
            pol, q = net.run(planes)
            v_root = q_to_cp(q[0])
            vals = []
            for i, m in enumerate(moves):
                work.push(m)
                tc = self._terminal_cp(work)
                vals.append(-(tc if tc is not None else q_to_cp(q[i + 1])))
                child_pol[m] = pol[i + 1]
                work.pop()
            root_policy = pol[0]
        else:
            v_root = fallback_value(work, no_xray)
            vals = self._values_fallback(work, moves, no_xray)
            root_policy = None
        evals += 1 + n
        value = dict(zip(moves, vals))
        theory = self.book.moves(work) if (self.opts["Opening_Knowledge"] and work.ply() < 40) else {}
        # ---- Human Calculation (D-31): forcing lines, like a player blunder-checking ----
        calc_nodes, calc_depth = 0, 0
        planned_used = False
        scramble = clock.get("mode") == "clock" and clock["my_time"] < max(1.0, 0.02 * self.max_clock) \
            and clock.get("my_inc", 0.0) < 0.5
        calc_now = self.rng.random() < elo_param("p_calc", elo)
        if net is None and self.opts["Human_Calculation"] and n > 1 and calc_now:
            # exact scores are needed only near the top: his tolerance window (+ blink edge when he blinks often)
            window = 2.0 * elo_param("delta_base", elo) + 10
            if elo_param("delta_base", elo) > 100:
                window = max(window, elo_param("delta_blink", elo) + 30)
            order = sorted(moves, key=lambda m: -value[m])
            budget_t = self._calc_time(clock)
            if scramble:
                budget_t = min(0.08, 0.03 * clock["my_time"])
            elif clock.get("mode") == "clock" and self.opts["Human_Clock_Enabled"]:
                # he calculates during his own human thinking time instead of waiting it out (D-37)
                q_pre = self._q_human(work, moves, root_policy, None)
                h_pre = norm_entropy(list(q_pre.values()))
                dn_pre = d_novel(work)
                f_pre = self._forcing(work, moves, n, h_pre)
                planned = self._clock(work, h_pre, dn_pre, f_pre, book_depth(work, dn_pre), clock, 0.0)
                if f_pre >= 0.95:  # obvious recapture / only move: snap it back like a human
                    budget_t = max(min(0.05, 0.02 * clock["my_time"]), planned - 0.03)
                else:  # never less than his steady pace; hard positions get his longer human pauses
                    budget_t = max(budget_t, planned - 0.03)
                planned_used = True
            if len(self.calc_tt) > 400000:
                self.calc_tt.clear()
            hc = make_calc(t0 + budget_t, self.stop_ev, see_move, tt=self.calc_tt, history=self.calc_hist,
                           use_core=self.opts["Fast_Core"])
            max_d = int(round(elo_param("calc_depth", elo)))
            if theory:
                max_d = min(max_d, 3)  # known ground: a quick sanity check is enough
            sc, calc_depth = hc.run(work, moves, order, max_d, window)
            calc_nodes = hc.nodes
            if calc_depth and len(sc) == n:
                value = sc
                vals = [value[m] for m in moves]
                v_root = max(vals)
            else:
                calc_depth = 0
        dec.calc_nodes, dec.calc_depth = calc_nodes, calc_depth
        dec.info["calc_depth"] = calc_depth
        # ---- lessons from earlier games (D-33): moves that went wrong here before ----
        if self.opts["Learning"]:
            pen = {m: self.memory.lesson_penalty(work, m.uci()) for m in moves}
            if any(pen.values()):
                for m in moves:
                    value[m] -= pen[m]
                vals = [value[m] for m in moves]
                v_root = max(vals)
                dec.info["lessons"] = {work.san(m): round(p_) for m, p_ in pen.items() if p_}
        # ---- does he sense the opponent just left theory? ----
        if self.opts["Opening_Knowledge"] and work.move_stack and work.ply() <= 41:
            prev = work.copy()
            last = prev.pop()
            if self.book.in_theory(prev) and last.uci() not in self.book.moves(prev):
                dec.info["opp_left_theory"] = True
        dE = v_root / 100.0
        if clock.get("mode") == "clock" and n > 1 and clock["my_time"] < max(1.0, 0.02 * self.max_clock) \
                and clock.get("my_inc", 0.0) < 0.5:
            # time scramble: play the best gate move at once, like a flagging human (D-29)
            mv = max(moves, key=lambda m: value[m])
            dec.move, dec.evals, dec.score_cp = mv, evals, int(max(-MATE, min(MATE, value[mv])))
            dec.compute = time.perf_counter() - t0
            dec.think = dec.compute
            dec.rationale = "JB18 %s | time scramble, quick look | focus %+.1f | blink no" % (work.san(mv), eta)
            dec.info.update({"forced": True, "scramble": True, "H_board": 0.0, "F_forcing": 1.0, "contrib": {},
                             "terms": {}, "raw": {}, "quiet": is_quiet(work, mv), "drop": 0.0, "budget": budget,
                             "true_value": value[mv], "top_term": None, "all_hat": [], "pi": [1.0], "H_pi": 0.0,
                             "book": 0.0, "D_novel": 0.0, "dE": dE, "eta": eta})
            return dec
        q_root = self._q_human(work, moves, root_policy, None)
        H_board = norm_entropy(list(q_root.values()))
        F_forcing = self._forcing(work, moves, n, H_board)
        v_best = max(vals)
        best_move = max(moves, key=lambda m: value[m])
        if n == 1:
            dec.move = moves[0]
            dec.info["forced"] = True
            dec.evals = evals
            dec.score_cp = int(max(-MATE, min(MATE, v_best)))
            dec.compute = time.perf_counter() - t0
            dec.think = self._clock(work, 0.0, d_novel(work), 1.0, 0.0, clock, dec.compute)
            dec.rationale = "JB18 %s | only move | focus %+.1f | blink no" % (work.san(moves[0]), eta)
            dec.info.update({"H_board": H_board, "F_forcing": 1.0, "contrib": {}, "terms": {}, "raw": {},
                             "quiet": is_quiet(work, moves[0]), "drop": 0.0, "budget": budget,
                             "true_value": v_best, "top_term": None, "all_hat": [], "pi": [1.0],
                             "H_pi": 0.0, "book": 0.0, "D_novel": d_novel(work), "dE": dE, "eta": eta})
            return dec
        # ---- the Jerich Gambit (D-38): his own prepared system, both colours ----
        if self.opts["Jerich_Gambit"] and getattr(self, "jerich_today", True) and work.ply() < 50:
            sig = self.signature.get(key_of(work))
            if sig is None and len(work.move_stack) >= 2:
                prev2 = work.copy()
                prev2.pop()
                prev2.pop()
                ps2 = self.signature.get(key_of(prev2))
                if ps2 is not None and work.move_stack[-2].uci() == ps2[0]:
                    dec.info["sidestep"] = ps2[1]  # he played his line, the opponent stepped off it
            if sig is not None:
                mv = chess.Move.from_uci(sig[0])
                sig_tol = max(180.0, 2.0 * elo_param("delta_base", elo))
                if mv in value and value[mv] >= v_best - sig_tol and self.rng.random() < 0.95:
                    dec.move, dec.evals = mv, evals
                    dec.score_cp = int(max(-MATE, min(MATE, value[mv])))
                    dec.compute = time.perf_counter() - t0
                    dec.think = self._clock(work, 0.0, 0.0, 0.0, 1.0, clock, dec.compute)
                    gives = value[mv] < v_best - 40
                    dec.rationale = ("JB18 %s | %s | prepared at home%s | mood F.%02d C.%02d S.%02d | focus %+.1f"
                                     " | calc %d ply | blink no"
                                     % (work.san(mv), sig[1],
                                        ", the pawn is an invitation into his world" if gives
                                        else ", quiet on the surface", round(self.alpha[0] * 100),
                                        round(self.alpha[1] * 100), round(self.alpha[2] * 100), eta,
                                        calc_depth)) if want_rationale else ""
                    dec.info.update({"book_move": True, "signature": sig[1], "H_board": H_board,
                                     "F_forcing": F_forcing, "contrib": {}, "terms": {}, "raw": {},
                                     "quiet": is_quiet(work, mv), "drop": v_best - value[mv], "budget": budget,
                                     "true_value": value[mv], "top_term": None, "all_hat": [], "pi": [1.0],
                                     "H_pi": 0.0, "book": 1.0, "D_novel": 0.0, "dE": dE, "eta": eta})
                    return dec
        # ---- master opening book (D-48): 21,573 games of Carlsen, Caruana, Kasparov, Fischer, Alekhine,
        #      Tal, Morphy. Every tier uses it; how deep he knows it follows his level, like real players ----
        if self.opts["Opening_Knowledge"] and self.master_book and work.ply() < master_plies(elo):
            entry = self.master_book.get(work.epd())
            if entry:
                tol_m = max(60.0, 1.5 * elo_param("delta_base", elo))
                nmax = max(v[0] for v in entry.values())
                cand = {}
                for m in moves:
                    e_ = entry.get(m.uci())
                    if e_ and e_[0] >= max(3, 0.05 * nmax) and e_[1] / (2.0 * e_[0]) >= 0.40 \
                            and value[m] >= v_best - tol_m:
                        cand[m] = e_[0] * (0.5 + e_[1] / (2.0 * e_[0])) ** 2
                if cand:
                    ms_ = list(cand)
                    mv = self.rng.choices(ms_, weights=[cand[m] for m in ms_])[0]
                    n_, pts_ = entry[mv.uci()]
                    dec.move, dec.evals = mv, evals
                    dec.score_cp = int(max(-MATE, min(MATE, value[mv])))
                    dec.compute = time.perf_counter() - t0
                    dec.think = self._clock(work, 0.0, 0.0, 0.0, 1.0, clock, dec.compute)
                    nm = self.book.name_of(work)
                    dec.rationale = ("JB18 %s | master line: %d master games, scored %d%% | %s | focus %+.1f | blink no"
                                     % (work.san(mv), n_, round(50.0 * pts_ / n_), nm or "known ground", eta)
                                     ) if want_rationale else ""
                    dec.info.update({"book_move": True, "master_book": True, "opening": nm, "H_board": H_board,
                                     "F_forcing": F_forcing, "contrib": {}, "terms": {}, "raw": {},
                                     "quiet": is_quiet(work, mv), "drop": v_best - value[mv], "budget": budget,
                                     "true_value": value[mv], "top_term": None, "all_hat": [], "pi": [1.0],
                                     "H_pi": 0.0, "book": 1.0, "D_novel": 0.0, "dE": dE, "eta": eta})
                    return dec
        # ---- opening knowledge (D-32): walk a known line in his own taste, or leave it ----
        if theory:
            tol = max(60.0, 1.5 * elo_param("delta_base", elo))
            ok = {m: theory[m.uci()] for m in moves if m.uci() in theory and value[m] >= v_best - tol}
            p_follow = max(0.15, 0.9 - 0.035 * work.ply()) * (1.0 - 0.35 * self.alpha[2])
            dec.info["p_follow"] = p_follow
            if ok and self.rng.random() < p_follow:
                stats = self.memory.opening_stats(work) if self.opts["Learning"] else {}
                taste = style_scores({m.uci(): e_ for m, e_ in ok.items()}, self.alpha, self.rng, stats)
                mv = max(ok, key=lambda m: taste[m.uci()])
                ent = ok[mv]
                dec.move, dec.evals = mv, evals
                dec.score_cp = int(max(-MATE, min(MATE, value[mv])))
                dec.compute = time.perf_counter() - t0
                dec.think = self._clock(work, 0.0, 0.0, 0.0, 1.0, clock, dec.compute)
                mood = ("sharp", "solid", "offbeat")[int(np.argmax(self.alpha))]
                nm = self.book.name_of(work)
                dec.rationale = ("JB18 %s | knows it: %s (%s) | %s taste, %d known replies | mood F.%02d C.%02d S.%02d"
                                 " | focus %+.1f | calc %d ply | blink no"
                                 % (work.san(mv), ent.get("name", "?"), ent.get("eco", "?"), mood, len(theory),
                                    round(self.alpha[0] * 100), round(self.alpha[1] * 100),
                                    round(self.alpha[2] * 100), eta, calc_depth)) if want_rationale else ""
                dec.info.update({"book_move": True, "opening": nm, "H_board": H_board, "F_forcing": F_forcing,
                                 "contrib": {}, "terms": {}, "raw": {}, "quiet": is_quiet(work, mv),
                                 "drop": v_best - value[mv], "budget": budget, "true_value": value[mv],
                                 "top_term": None, "all_hat": [], "pi": [1.0], "H_pi": 0.0, "book": 1.0,
                                 "D_novel": 0.0, "dE": dE, "eta": eta})
                return dec
        # ---- his brain: read the opponent, feel the position, hold a plan (D-46) ----
        brain_on = self.opts["Human_Brain"]
        if brain_on:
            self.brain.observe(work, me, clock)
            self.brain.feel(work, me, v_best)
        # ---- tolerance window ---------------------------------------------------
        faith = (1 - math.exp(-C["rho"] * abs(dE))) if dE < -C["eps"] else 0.0
        delta_eff = elo_param("delta_base", elo) * (1 + C["gamma_fat"] * max(0.0, -eta)
                                                     + C["gamma_time"] * U + C["gamma_faith"] * faith)
        safe = []
        for m in sorted(moves, key=lambda m: -value[m]):
            if m != best_move and v_best - value[m] > delta_eff:
                break
            if m != best_move and self._allows_mate_in_one(work, m):
                continue
            safe.append(m)
            if len(safe) >= K_:
                break
        if best_move not in safe:
            safe = [best_move] + safe[:K_ - 1]
        # ---- human tactical blink (perception error) ------------------------------
        perceived = {}
        if self.opts["Human_Blink_Enabled"] and F_forcing < 0.9:
            pb = sigmoid(b0_of(elo) + C["b1"] * H_board + C["b2"] * max(0.0, -eta) + C["b3"] * U)
            if brain_on:  # frustration, fear and fatigue make slips likelier
                pb = min(0.5, pb * self.brain.blink_mult(elo, work.ply()))
            dec.info["p_blink"] = pb
            if self.rng.random() < pb:
                d_blink = elo_param("delta_blink", elo)
                pool = [m for m in moves if m not in safe and delta_eff < v_best - value[m] <= d_blink
                        and q_root.get(m, 0) >= C["blink_q_floor"] and value[m] > -MATE / 2]
                pool = [m for m in pool if not self._allows_mate_in_one(work, m)]
                # tunnel vision: the slip happens while his eyes are on his plan / the last moves
                pool.sort(key=lambda m: -q_root[m] * (1.5 if brain_on and self.brain.in_focus(m) else 1.0))
                adm = pool[:1 if self.rng.random() < 0.7 else 2]
                for m in adm:
                    if len(safe) >= K_:
                        rest = [x for x in safe if x != best_move]
                        if not rest:
                            break
                        safe.remove(min(rest, key=lambda x: value[x]))
                    safe.append(m)
                    perceived[m] = v_best - min(v_best - value[m], delta_eff)
                if adm:
                    dec.info["blink"] = True
                    dec.info["blink_moves"] = [work.san(m) for m in adm]
                    dec.info["blink_window"] = (delta_eff, d_blink)
                    dec.info["blink_q"] = [q_root[m] for m in adm]
                    dec.info["blink_drops"] = [v_best - value[m] for m in adm]
        # ---- root context (null move, transient features) ---------------------------
        ctx, used = self._root_context(work, me, no_xray, dE, child_pol, elo)
        evals += used
        # ---- Stage 2 --------------------------------------------------------------------
        cand, reply_batch = [], []
        for m in safe:
            e, used = self._candidate(work, m, ctx, reply_batch, len(cand))
            evals += used
            cand.append(e)
        if net is not None and reply_batch:
            _, q_r = net.run([x[3] for x in reply_batch])
            for j, (ci, ri, tc, _) in enumerate(reply_batch):
                cand[ci]["rv"][ri] = tc if tc is not None else q_to_cp(q_r[j])
        if evals > budget:
            raise AssertionError("zero-tree budget exceeded: %d > %d" % (evals, budget))
        for e in cand:
            self._score(e, ctx, perceived.get(e["m"], value[e["m"]]), e["m"] in perceived)
        # ---- signature bait (D-34): looks like a blunder at a glance, calculation says it is a trap ----

        a_ = self.alpha
        wb = C["w_bait"] * (1.0 + 0.6 * a_[2] + 0.4 * a_[0])
        if self.opts["Personality_Mode"] == "DarkHumble_Observer":
            wb *= 1.5
        hangs = {}
        for e in cand:
            m = e["m"]
            e["bait"], e["glance"] = 0.0, 0
            work.push(m)
            hang = 0
            for c_ in work.generate_legal_captures():
                g_ = see_move(work, c_)
                if g_ > hang:
                    hang = g_
            work.pop()
            hangs[m] = hang
        base_hang = min(hangs.values()) if hangs else 0
        if not work.is_check():  # what was already en prise before his move does not count as an offer
            work.push(chess.Move.null())
            pre = 0
            for c_ in work.generate_legal_captures():
                g_ = see_move(work, c_)
                if g_ > pre:
                    pre = g_
            work.pop()
            base_hang = max(base_hang, pre)
        for e in cand:
            m = e["m"]
            extra = hangs[m] - base_hang  # material this move NEWLY offers, beyond existing tension
            # a trap only when he has seen it deeply and it costs nothing: as good as his best move (D-34b)
            if calc_depth < 6 or work.is_capture(m) or m in perceived or value[m] < v_best - min(delta_eff, 10.0) \
                    or v_best < -150:
                continue
            if extra >= 250 or (extra >= 100 and work.ply() < 24):  # piece offer, or an opening gambit pawn
                e["bait"], e["glance"] = wb * math.tanh(extra / 300.0), extra
                e["J"] += e["bait"]
        if brain_on:  # plan, risk appetite and ego lean his choice among the playable moves
            A = self.brain.amplitude(elo)
            risk = self.brain.risk(elo)
            for e in cand:
                m = e["m"]
                pb_ = self.brain.plan_bonus(work, m, me, value[m], v_best)
                h = e["hat"]
                lean = 0.10 * (0.5 + 0.5 * A) * pb_ + 0.06 * risk * (h["hack"] + h["psych"] + h["pioneer"]) / 3.0
                lean += 0.25 * self.brain.draw_feeling(work, m, v_best)
                e["brain"] = lean
                e["J"] += lean
        if self.opts["Master_Instinct"] and self.instinct.w is not None and len(cand) > 1:
            # the masters' taste from every move of their games (D-49): leans his choice among playable moves
            lg = self.instinct.logits(work, [e["m"] for e in cand])
            mu = sum(lg.values()) / len(lg)
            for e in cand:
                e["instinct"] = max(-0.15, min(0.15, 0.05 * (lg[e["m"]] - mu)))
                e["J"] += e["instinct"]
        scored = cand
        tau = tau_of(elo, H_board)
        if brain_on:
            tau *= self.brain.tau_mult(elo)
        js = [e["J"] for e in scored]
        mx = max(js)
        ex = [math.exp((j - mx) / tau) for j in js]
        z = sum(ex)
        pi = [x / z for x in ex]
        r = self.rng.random()
        acc, pick = 0.0, len(pi) - 1
        for i, p in enumerate(pi):
            acc += p
            if r <= acc:
                pick = i
                break
        ch = scored[pick]
        mv = ch["m"]
        H_pi = norm_entropy(pi)
        dn_root = d_novel(work)
        bd = book_depth(work, dn_root)
        dec.move = mv
        dec.evals = evals
        dec.score_cp = int(max(-MATE, min(MATE, value[mv])))
        dec.compute = time.perf_counter() - t0
        dec.think = dec.compute if planned_used else self._clock(work, H_pi, dn_root, F_forcing, bd, clock,
                                                                 dec.compute)
        dec.info.update({"H_board": H_board, "H_pi": H_pi, "F_forcing": F_forcing, "D_novel": dn_root,
                         "book": bd, "terms": ch["hat"], "raw": ch["raw"], "contrib": ch["contrib"],
                         "quiet": ch["quiet"], "drop": v_best - value[mv], "true_value": value[mv],
                         "blink_chosen": mv in perceived, "K": K_, "Ksafe": len(safe), "budget": budget,
                         "delta_eff": delta_eff, "tau": tau, "pi": pi, "dE": dE, "eta": eta,
                         "all_hat": [(e["m"], e["hat"], e["J"], e["raw"], e["contrib"]) for e in scored]})
        dec.info["top_term"] = self._top_term(ch["contrib"])
        dec.info["bait"] = ch.get("bait", 0.0)
        dec.info["glance"] = ch.get("glance", 0.0)
        if theory and mv.uci() not in theory:
            dec.info["left_theory"] = self.book.name_of(work) or "known ground"
        if brain_on:
            dec.info["brain"] = {"feel": self.brain.describe(), "plan": self.brain.plan[0] if self.brain.plan else None,
                                 "frustration": round(self.brain.frustration, 2), "fear": round(self.brain.fear, 2),
                                 "excitement": round(self.brain.excitement, 2), "confidence": round(self.brain.confidence, 2),
                                 "inspiration": self.brain.inspiration, "lean": round(ch.get("brain", 0.0), 3),
                                 "opponent": {k: round(v, 2) for k, v in self.brain.opp.items() if k != "moves"}}
        dec.rationale = self._rationale(work, ch, eta, dec.info) if want_rationale else ""
        return dec

    def _root_context(self, work, me, no_xray, dE, child_pol, elo):
        """Null-move position + its 5 most plausible replies (pioneer urgency) and root features."""
        used = 0
        feats = transient_features(work, me)
        urgency = {}
        if work.is_check():
            for f in feats:
                urgency[f] = C["pioneer_check"]
        else:
            work.push(chess.Move.null())
            nb_moves = list(work.legal_moves)
            logits = None
            if self.net is not None:
                tail2 = self._hist_snaps(work, 7)
                pol_n, _ = self.net.run([encode112(tail2, work.turn, castle_flags(work), work.halfmove_clock)])
                logits = pol_n[0]
            qn = self._q_human(work, nb_moves, logits, None)
            used += 1
            top = sorted(nb_moves, key=lambda m: -qn[m])[:5]
            used += len(top)
            z = sum(qn[m] for m in top) or 1.0
            for f in feats:
                mass = sum(qn[r] / z for r in top if neutralizes(work, r, f, me))
                urgency[f] = max(C["pioneer_floor"], mass)
            work.pop()
        rootF = Feat(work, me)
        beta = elo_param("beta", elo)
        norm = float(np.sum(np.abs(self.w)) + self.lam)
        return {"me": me, "no_xray": no_xray, "feats": feats, "urgency": urgency, "dE": dE,
                "root_space": rootF.space(me) - rootF.space(not me), "child_pol": child_pol,
                "beta": beta, "norm": norm}, used

    def _candidate(self, work, m, ctx, reply_batch, ci):
        """Build the multi-graph state of S' = T(S, m), the opponent's top-5 replies, and raw sub-terms."""
        me, no_xray = ctx["me"], ctx["no_xray"]
        see_cp = see_move(work, m, no_xray)
        mover = work.piece_type_at(m.from_square)
        from_bad = bool(attackers_occ(work, not me, m.from_square, work.occupied)) and \
            see_target(work, m.from_square, not me) > 0
        quiet = is_quiet(work, m)
        mech = mechanical_repetition(work, m, see_cp, from_bad)
        claim = sum(ctx["urgency"][f] for f in ctx["feats"] if claims(work, m, f))
        castle = work.is_castling(m)
        cap_t = work.piece_type_at(m.to_square) if work.is_capture(m) else None
        if work.is_en_passant(m):
            cap_t = P
        kmove = work.fullmove_number
        work.push(m)
        child = work
        F = Feat(child.copy(stack=False), me)  # own copy: `work` is popped back to S afterwards
        omoves = list(child.legal_moves)
        if omoves:
            qo = self._q_human(child, omoves, ctx["child_pol"].get(m), None)
            top = sorted(omoves, key=lambda r: -qo[r])[:5]
        else:
            qo, top = {}, []
        rv = []
        if self.net is None:
            for r in top:
                child.push(r)
                rv.append(fallback_value(child, no_xray))
                child.pop()
        else:
            tail_c = self._hist_snaps(child, 6)
            for r in top:
                child.push(r)
                tc = self._terminal_cp(child)
                reply_batch.append((ci, len(rv), tc, encode112([snap(child, child.is_repetition(2))] + tail_c[:7],
                                                               child.turn, castle_flags(child), child.halfmove_clock)))
                rv.append(None)
                child.pop()
        e = {"m": m, "F": F, "top": top, "qo": qo, "rv": rv, "see": see_cp, "mover": mover,
             "from_bad": from_bad, "quiet": quiet, "mech": mech, "claim": claim,
             "sym": symmetry_cliche(child), "dn": d_novel(child),
             "ret": piece_retention(cap_t, mover, m, child), "mop": term_mopup(child, me, ctx["dE"]),
             "ctrl": term_ctrl(F, see_cp), "thrift": term_thrift(F), "hack": term_hack(F),
             "skate": term_skate(F, ctx["root_space"], m, castle, kmove, mover, from_bad)}
        work.pop()
        return e, len(top)

    def _score(self, e, ctx, v_m, blinked):
        """J_final = beta v~(S') + (1-beta) J_JB18 + E_mopup with every term bounded to [-1, 1]."""
        w, lam, norm, beta = self.w, self.lam, ctx["norm"], ctx["beta"]
        u_floor = math.tanh(v_m / 400.0) if blinked else -2.0  # the refutation is not perceived
        if e["top"]:
            us = [max(math.tanh(v / 400.0), u_floor) for v in e["rv"]]
            qbar = [e["qo"][r] for r in e["top"]]
            z = sum(qbar) or 1.0
            qbar = [x / z for x in qbar]
            h_opp = norm_entropy(qbar) if len(qbar) > 1 else 0.0
            umin = min(us)
            deltas = [u - umin for u in us]
            q_hard = sum(qb * math.tanh(C["beta_q"] * d) for qb, d in zip(qbar, deltas))
            n_bad = sum(1 for d in deltas if d >= 0.1)
        else:
            h_opp = q_hard = 0.0
            n_bad = 0
        raw = {"ctrl": e["ctrl"][0], "thrift": e["thrift"][0], "psych": term_psych(h_opp, q_hard, e["dn"]),
               "skate": e["skate"][0], "hack": e["hack"][0], "pioneer": e["claim"]}
        hat = {k_: bound(raw[k_], k_) for k_ in raw}
        raw["faith"], finfo = term_faith(e["F"], ctx["dE"], hat["psych"], e["ret"])
        hat["faith"] = bound(raw["faith"], "faith")
        raw["conform"] = C["l1"] * e["sym"] + C["l2"] * e["mech"] - \
            C["l3"] * (1.0 if e["quiet"] else 0.0) * math.tanh(hat["psych"] + hat["hack"])
        hat["conform"] = bound(raw["conform"], "conform")
        jjb = (sum(w[i] * hat[TERMS[i]] for i in range(7)) - lam * hat["conform"]) / norm
        jf = beta * math.tanh(v_m / 400.0) + (1 - beta) * jjb + e["mop"]
        contrib = {TERMS[i]: (1 - beta) * w[i] * hat[TERMS[i]] / norm for i in range(7)}
        contrib["conform"] = -(1 - beta) * lam * hat["conform"] / norm
        e.update({"raw": raw, "hat": hat, "J": jf, "jjb": jjb, "contrib": contrib, "n_bad": n_bad,
                  "nrep": len(e["top"]), "faith_info": finfo, "v": v_m, "h_opp": h_opp, "q_hard": q_hard})
        return e

    def probe(self, board, move, elo=None):
        """Score one (S, m) pair through Stage 2 (fallback mode). Used by trait tests and calibration."""
        elo = int(elo or self.dial())
        work = board.copy()
        me = work.turn
        v_root = fallback_value(work)
        work.push(move)
        v_m = -fallback_value(work)
        work.pop()
        ctx, _ = self._root_context(work, me, False, v_root / 100.0, {}, elo)
        e, _ = self._candidate(work, move, ctx, [], 0)
        return self._score(e, ctx, v_m, False)

    # --- helpers -------------------------------------------------------------
    def _q_human(self, b, moves, main_logits, _unused):
        """q_human by preference: human-prior net, main net policy, heuristic prior."""
        if self.hnet is not None:
            try:
                tail = self._hist_snaps(b, 7)
                pol, _ = self.hnet.run([encode112(tail, b.turn, castle_flags(b), b.halfmove_clock)])
                return policy_softmax(b, pol[0], moves)
            except Exception:
                pass
        if main_logits is not None:
            return policy_softmax(b, main_logits, moves)
        return heuristic_prior(b, moves)

    @staticmethod
    def _forcing(b, moves, n, H):
        """F_forcing: 1 for an only move or obvious SEE>=0 recapture; 0.85 in check with <=2 evasions;
        otherwise 0.6 (1 - H_board)."""
        if n <= 1:
            return 1.0
        if b.move_stack and _was_capture(b):
            sq = b.move_stack[-1].to_square
            for m in moves:
                if m.to_square == sq and b.is_capture(m) and see_move(b, m) >= 0:
                    return 1.0
        if b.is_check() and n <= 2:
            return 0.85
        return 0.6 * (1.0 - H)

    @staticmethod
    def _allows_mate_in_one(b, m):
        """Rules-only: after m, does the opponent have a mate in one?"""
        b.push(m)
        try:
            for r in b.legal_moves:
                if b.gives_check(r):
                    b.push(r)
                    mate = b.is_checkmate()
                    b.pop()
                    if mate:
                        return True
            return False
        finally:
            b.pop()

    def _clock(self, b, H_pi, dn, ff, bd, clock, compute):
        """T_total = T_base exp(k1 H(pi) + k2 D_novel - k3 F_forcing - k4 BookDepth) Psi xi + tau_motor,
        capped at min(0.2 T_rem, T_rem - margin). Returns total seconds (compute included)."""
        mode = clock.get("mode", "none")
        tau_motor = self.rng.uniform(0.15, 0.45)
        if mode == "clock":  # a bullet player's hand is faster: scale the motor time with the clock (D-44)
            tau_motor *= min(1.0, max(0.35, (self.max_clock or clock.get("my_time", 180.0)) / 180.0))
        xi = math.exp(self.rng.gauss(-C["ln_sigma"] ** 2 / 2, C["ln_sigma"]))
        expo = math.exp(C["k1"] * H_pi + C["k2"] * dn - C["k3"] * ff - C["k4"] * bd)
        if not self.opts["Human_Clock_Enabled"] or mode in ("none", "infinite", "depth", "nodes"):
            return compute
        if mode == "movetime":
            mt = clock["movetime"]
            t = 0.6 * mt * expo * xi + tau_motor
            if ff >= 0.95 or bd >= 0.85:
                t = tau_motor
            return max(compute, min(t, 0.95 * mt))
        T_rem = clock["my_time"]
        inc = clock.get("my_inc", 0.0)
        k = b.fullmove_number
        mtg = clock.get("movestogo")
        moves_left = mtg if mtg else max(25.0, 60.0 - 0.5 * k)
        nominal = (self.max_clock or T_rem) / 40.0 + 0.8 * inc
        psi = (T_rem / moves_left + 0.8 * inc) / max(nominal, 1e-6)
        t = nominal * expo * psi * xi + tau_motor
        if ff >= 0.95 or bd >= 0.85:
            t = tau_motor + 0.1 * t
        margin = max(0.1, 0.05 * T_rem)
        cap = min(0.2 * T_rem, T_rem - margin)
        if not mtg and inc < 0.05 * max(T_rem, 1e-6):
            cap = min(cap, T_rem / 25.0)  # sudden-death reserve: the clock decays geometrically (D-29)
        if cap <= 0:
            return 0.0
        return max(0.0, min(t, cap))

    @staticmethod
    def _top_term(contrib):
        return max(contrib, key=lambda k_: abs(contrib[k_]))

    def _rationale(self, b, e, eta, info):
        """One line naming the top contributing terms in plain chess language."""
        san = b.san(e["m"])
        contrib = e["contrib"]
        order = sorted(contrib, key=lambda k_: -abs(contrib[k_]))
        parts = ["JB18 %s" % san]
        for i, t in enumerate(order[:3]):
            val = e["hat"][t]
            label = {"conform": "humble"}.get(t, t)
            if t == "conform":
                val = -val
            phrase = self._phrase(t, e, b) if i < 2 else ""
            parts.append(("%s %+.2f %s" % (label, val, phrase)).rstrip())
        a = self.alpha
        parts.append("mood F.%02d C.%02d S.%02d" % (round(a[0] * 100), round(a[1] * 100), round(a[2] * 100)))
        parts.append("focus %+.1f" % eta)
        if info.get("bait", 0.0) > 0.01:
            parts.insert(1, "trap +%.2f leaves %d cp en prise on purpose, calculation says it is poisoned"
                         % (info["bait"], info["glance"]))
        if info.get("left_theory"):
            parts.insert(1, "knows %s, leaves theory for his own world" % (info["left_theory"][1]
                                                                          if isinstance(info["left_theory"], list)
                                                                          else info["left_theory"]))
        if info.get("opp_left_theory"):
            parts.insert(1, "senses it: opponent left theory")
        if info.get("sidestep"):
            parts.insert(1, "opponent sidesteps the %s" % info["sidestep"].split(":")[0])
        if info.get("lessons"):
            parts.append("lesson recalled")
        if info.get("brain") and info["brain"].get("feel"):
            parts.append(info["brain"]["feel"])
        if info.get("calc_depth"):
            parts.append("calc %d ply" % info["calc_depth"])
        if info.get("blink"):
            parts.append("blink yes%s (%s)" % (" CHOSEN" if info.get("blink_chosen") else "",
                                               ",".join(info.get("blink_moves", []))))
        else:
            parts.append("blink no")
        return " | ".join(parts)

    @staticmethod
    def _phrase(t, e, b):
        words = ["no", "one", "two", "three", "four", "five"]
        me = b.turn
        if t == "psych":
            n_bad, nrep = e["n_bad"], e["nrep"]
            s = "%s of %d natural replies go wrong" % ((["none"] + words[1:])[min(n_bad, 5)], nrep)
            if e["dn"] > 0.5:
                s += ", off-book structure"
            return s
        if t == "hack":
            info = e["hack"][1]
            p = info["parts"]
            k_ = max(p, key=lambda x: p[x])
            ek = b.king(not me)
            if k_ == "holes":
                col = "dark" if info["dark"] >= info["light"] else "light"
                return "%s-square holes near %s" % (col, chess.square_name(ek) if ek is not None else "the king")
            if k_ == "bases" and info["base_sq"] is not None:
                return "pawn-base target on %s" % chess.square_name(info["base_sq"])
            if k_ == "xray" and info["xray_sq"] is not None:
                return "x-ray onto %s" % chess.square_name(info["xray_sq"])
            return "enemy king short of flight squares"
        if t == "ctrl":
            p = e["ctrl"][1]["parts"]
            k_ = max(p, key=lambda x: abs(p[x]))
            return {"cohesion": "pieces stay connected", "overload": "defenders overloaded",
                    "king": "king-ring pressure", "exchange": "exchange balance"}[k_]
        if t == "thrift":
            inf = e["thrift"][1]
            g, s, v = inf["best"]
            if inf["outpost"] and (s is None or inf["outpost"][1] > g):
                return "outpost on %s" % chess.square_name(inf["outpost"][0])
            if s is not None:
                return "%s on %s works like %.1f pawns" % (chess.piece_name(e["F"].pt[s]), chess.square_name(s), v)
            return "no idle assets"
        if t == "skate":
            inf = e["skate"][1]
            return "pieces flow toward the %s" % inf["sector"] if inf["purposes"] < 2 else "multi-purpose move"
        if t == "faith":
            return "calm counterplay while behind"
        if t == "pioneer":
            return "claims a fleeting feature first"
        if t == "conform":
            return "quiet move with hidden depth" if e["hat"]["conform"] < 0 else "symmetry/repetition cliche"
        return ""


# ---------------------------------------------------------------------------
# UCI layer: only this layer sleeps; the sleep is interruptible by stop/quit.
# ---------------------------------------------------------------------------
def master_plies(elo):
    """How deep he knows master theory: Novice ~4 plies, Class C ~12, Expert ~17, Master 30."""
    return int(4 + max(0.0, min(2100.0, float(elo) - 700.0)) * 26.0 / 2100.0)


class UCIEngine:
    def __init__(self):
        # session log: what the GUI said and what he answered (overwritten each start; for troubleshooting)
        self.log = None
        try:
            self.log = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "jb18_session.log"), "w",
                            encoding="utf-8", buffering=1)
            self.log.write("JB18 start, python %s, %s\n" % (sys.version.split()[0], sys.platform))
        except Exception:
            self.log = None
        self.core = JB18Core()
        self.board = chess.Board()
        self.lock = threading.Lock()
        self.stop_ev = threading.Event()
        self.core.stop_ev = self.stop_ev
        self.thread = None
        self.announced = False

    def _log(self, s):
        if self.log is not None:
            try:
                if self.log.tell() < 2_000_000:
                    self.log.write(s + "\n")
            except Exception:
                pass

    def send(self, s):
        with self.lock:
            sys.stdout.write(s + "\n")
            sys.stdout.flush()
            self._log("> " + s)

    def announce(self):
        self.core.ensure_models()
        mode = self.core.mode()
        self.send("info string %s | mode %s | %s" % (ENGINE_NAME, mode, self.core.net_status))
        cp = core_path() if self.core.opts["Fast_Core"] else None
        self.send("info string calculation: %s" % ("fast core (%s)" % os.path.basename(cp) if cp
                                                   else "Python (no fast core found)"))
        eff, clamped, ceil = self.core.effective_elo()
        if clamped:
            self.send("info string strength dial %d exceeds the %s ceiling %d (%s); real strength is capped near %d,"
                      " parameters stay at the requested dial" % (self.core.dial(), mode, ceil,
                                                                  CEILING_STATUS[mode], ceil))

    def uci(self):
        self.send("id name " + ENGINE_NAME)
        self.send("id author " + ENGINE_AUTHOR)
        self.send("option name Target_ELO type spin default 1987 min 400 max 2800")
        self.send("option name ONNX_Model_Path type string default <empty>")
        self.send("option name Human_Prior_Model_Path type string default <empty>")
        self.send("option name Personality_Mode type combo default DarkHumble_Observer " +
                  " ".join("var " + m for m in MODES))
        self.send("option name Session_Mood_Drift type spin default 100 min 0 max 100")
        self.send("option name Human_Blink_Enabled type check default true")
        self.send("option name Human_Clock_Enabled type check default true")
        self.send("option name Human_Calculation type check default true")
        self.send("option name Opening_Knowledge type check default true")
        self.send("option name Learning type check default true")
        self.send("option name Jerich_Gambit type check default true")
        self.send("option name Fast_Core type check default true")
        self.send("option name Human_Brain type check default true")
        self.send("option name Master_Instinct type check default true")
        self.send("option name Strength_Preset type combo default Master " +
                  " ".join("var " + t[0] for t in TIERS) + " var Custom")
        for nm, d in (("Fischer_Blend", 33), ("Carlsen_Blend", 34), ("Sindarov_Blend", 33)):
            self.send("option name %s type spin default %d min 0 max 100" % (nm, d))
        self.send("option name Seed type spin default 0 min 0 max 2147483647")
        self.send("uciok")

    def setoption(self, tokens):
        try:
            ni = tokens.index("name")
        except ValueError:
            return
        if "value" in tokens:
            vi = tokens.index("value")
            name = " ".join(tokens[ni + 1:vi])
            value = " ".join(tokens[vi + 1:])
        else:
            name, value = " ".join(tokens[ni + 1:]), ""
        if value == "<empty>":
            value = ""
        self.core.set_option(name, value)
        if name in ("Target_ELO", "ONNX_Model_Path", "Human_Prior_Model_Path"):
            self.announced = False

    def position(self, tokens):
        b = chess.Board()
        i = 1
        if len(tokens) > 1 and tokens[1] == "fen":
            j = tokens.index("moves") if "moves" in tokens else len(tokens)
            try:
                b = chess.Board(" ".join(tokens[2:j]))
            except ValueError:
                return
            i = j
        elif len(tokens) > 1 and tokens[1] == "startpos":
            i = 2
        if i < len(tokens) and tokens[i] == "moves":
            for u in tokens[i + 1:]:
                try:
                    b.push_uci(u)
                except ValueError:
                    break
        self.board = b

    def go(self, tokens):
        lim = {}
        keys = ("wtime", "btime", "winc", "binc", "movestogo", "movetime", "depth", "nodes", "mate")
        for i, t in enumerate(tokens):
            if t in keys and i + 1 < len(tokens):
                try:
                    lim[t] = int(tokens[i + 1])
                except ValueError:
                    pass
            if t == "infinite":
                lim["infinite"] = True
        me = self.board.turn
        clock = {"mode": "none"}
        if lim.get("infinite"):
            clock["mode"] = "infinite"
        elif "movetime" in lim:
            clock = {"mode": "movetime", "movetime": lim["movetime"] / 1000.0}
        elif ("wtime" if me == WHITE else "btime") in lim:
            clock = {"mode": "clock", "my_time": lim["wtime" if me == WHITE else "btime"] / 1000.0,
                     "my_inc": lim.get("winc" if me == WHITE else "binc", 0) / 1000.0,
                     "movestogo": lim.get("movestogo")}
            ot = lim.get("btime" if me == WHITE else "wtime")
            if ot is not None:  # the opponent's clock: part of reading him (D-46)
                clock["opp_time"] = ot / 1000.0
                clock["opp_inc"] = lim.get("binc" if me == WHITE else "winc", 0) / 1000.0
        elif "depth" in lim or "nodes" in lim or "mate" in lim:
            clock["mode"] = "depth"
        self.stop_ev.clear()
        board = self.board.copy()
        self.thread = threading.Thread(target=self._search, args=(board, clock), daemon=True)
        self.thread.start()

    def _search(self, board, clock):
        t0 = time.perf_counter()
        try:
            if board.is_game_over(claim_draw=False) or not any(board.legal_moves):
                self.send("bestmove 0000")
                return
            dec = self.core.think(board, clock)
            mv = dec.move
            if self.core.opts["Learning"]:
                self.core.memory.record(board, mv, dec.score_cp, dec.info.get("book_move", False))
                self.my_color = board.turn
        except Exception as ex:  # never lose a game to an internal error
            import traceback
            self._log(traceback.format_exc())
            self.send("info string internal error (%s); playing first legal move" % ex)
            mv = next(iter(board.legal_moves))
            dec = None
        if dec is not None:
            ms = int((time.perf_counter() - t0) * 1000)
            self.send("info depth %d nodes %d time %d score cp %d pv %s"
                      % (max(1, dec.calc_depth), dec.evals + dec.calc_nodes, ms, dec.score_cp, mv.uci()))
            if dec.rationale:
                self.send("info string " + dec.rationale)
        if clock.get("mode") == "infinite":
            self.stop_ev.wait()
        elif dec is not None:
            remain = dec.think - (time.perf_counter() - t0)
            if remain > 0:
                self.stop_ev.wait(remain)
        self.send("bestmove " + mv.uci())

    def finish_game(self):
        """Learn from the game just played (D-33)."""
        if self.core.opts["Learning"] and self.core.memory.game:
            try:
                self.core.memory.finish(self.board, getattr(self, "my_color", self.board.turn))
            except Exception:
                self.core.memory.game = []

    def wait_search(self):
        if self.thread is not None and self.thread.is_alive():
            self.stop_ev.set()
            self.thread.join()
        self.thread = None

    def loop(self):
        q = queue.Queue()

        def reader():
            for line in sys.stdin:
                q.put(line)
            q.put(None)

        threading.Thread(target=reader, daemon=True).start()
        while True:
            line = q.get()
            if line is not None:
                self._log("< " + line.rstrip())
            if line is None:
                self.wait_search()
                self.finish_game()
                return
            tokens = line.strip().split()
            if not tokens:
                continue
            cmd = tokens[0]
            if cmd == "uci":
                self.uci()
            elif cmd == "isready":
                if not self.announced and not (self.thread and self.thread.is_alive()):
                    self.announce()
                    self.announced = True
                self.send("readyok")
            elif cmd == "setoption":
                self.wait_search()
                self.setoption(tokens)
            elif cmd == "ucinewgame":
                self.wait_search()
                self.finish_game()
                self.core.new_game()
            elif cmd == "position":
                self.wait_search()
                self.position(tokens)
            elif cmd == "go":
                self.wait_search()
                if not self.announced:
                    self.announce()
                    self.announced = True
                self.go(tokens)
            elif cmd == "stop":
                self.stop_ev.set()
                if self.thread is not None:
                    self.thread.join()
                    self.thread = None
            elif cmd == "quit":
                self.wait_search()
                self.finish_game()
                return
            # unknown input is ignored


def main():
    try:
        UCIEngine().loop()
    except Exception:
        import traceback
        try:
            with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "jb18_error.log"), "a",
                      encoding="utf-8") as fh:
                fh.write(traceback.format_exc() + "\n")
        except Exception:
            pass
        raise


if __name__ == "__main__":
    main()
