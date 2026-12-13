# -*- coding: utf-8 -*-
"""
JB-18 Human Calculation layer (D-31).

How a club player actually thinks: look at the candidate moves, then calculate the
forcing lines - "if I go here, what does he capture / check / threaten, and what then?" -
until the position goes quiet. No neural network, no external engine; plain Python.

  * Evaluation: tuned tapered material + piece-square tables (the public PeSTO values,
    Ronald Friederich, Chess Programming Wiki), updated incrementally move by move, plus
    endgame knowledge where tables are blind: rule of the square, mating a bare king, draw scaling.
    (Untuned extra terms - mobility, king attack, pawn structure - were MEASURED to play worse
    and are not used.)
  * Calculation: iterative deepening with principal-variation search, null move ("even if I pass,
    is he still in trouble?"), late-move reductions, futility pruning, killer/history ordering,
    aspiration windows, check extension, then a capture-only "quiet-down" search that skips
    captures losing material by SEE. The game's calculations are remembered between moves.
  * Threshold multi-line: root moves are scored down to (best - window) so his tolerance window
    and Stage 2 personality choice see honest values for all near-best moves.
  * Time: bounded by a deadline and by the UCI stop flag; the last finished depth is used.
"""
from __future__ import annotations

import time

import chess

P, N, B, R, Q, K = chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING
WHITE, BLACK = chess.WHITE, chess.BLACK
scan = chess.scan_forward
popcount = chess.popcount
MATE = 30000
INF = 10 ** 6

MG_VAL = [0, 82, 337, 365, 477, 1025, 0]
EG_VAL = [0, 94, 281, 297, 512, 936, 0]
PHASE_INC = [0, 0, 1, 1, 2, 4, 0]
SEE_VAL = [0, 100, 320, 330, 500, 900, 20000]

# Tables are written rank 8 first (a8..h8, ..., a1..h1), White's point of view.
_MG = {
    P: [0, 0, 0, 0, 0, 0, 0, 0, 98, 134, 61, 95, 68, 126, 34, -11, -6, 7, 26, 31, 65, 56, 25, -20,
        -14, 13, 6, 21, 23, 12, 17, -23, -27, -2, -5, 12, 17, 6, 10, -25, -26, -4, -4, -10, 3, 3, 33, -12,
        -35, -1, -20, -23, -15, 24, 38, -22, 0, 0, 0, 0, 0, 0, 0, 0],
    N: [-167, -89, -34, -49, 61, -97, -15, -107, -73, -41, 72, 36, 23, 62, 7, -17, -47, 60, 37, 65, 84, 129, 73, 44,
        -9, 17, 19, 53, 37, 69, 18, 22, -13, 4, 16, 13, 28, 19, 21, -8, -23, -9, 12, 10, 19, 17, 25, -16,
        -29, -53, -12, -3, -1, 18, -14, -19, -105, -21, -58, -33, -17, -28, -19, -23],
    B: [-29, 4, -82, -37, -25, -42, 7, -8, -26, 16, -18, -13, 30, 59, 18, -47, -16, 37, 43, 40, 35, 50, 37, -2,
        -4, 5, 19, 50, 37, 37, 7, -2, -6, 13, 13, 26, 34, 12, 10, 4, 0, 15, 15, 15, 14, 27, 18, 10,
        4, 15, 16, 0, 7, 21, 33, 1, -33, -3, -14, -21, -13, -12, -39, -21],
    R: [32, 42, 32, 51, 63, 9, 31, 43, 27, 32, 58, 62, 80, 67, 26, 44, -5, 19, 26, 36, 17, 45, 61, 16,
        -24, -11, 7, 26, 24, 35, -8, -20, -36, -26, -12, -1, 9, -7, 6, -23, -45, -25, -16, -17, 3, 0, -5, -33,
        -44, -16, -20, -9, -1, 11, -6, -71, -19, -13, 1, 17, 16, 7, -37, -26],
    Q: [-28, 0, 29, 12, 59, 44, 43, 45, -24, -39, -5, 1, -16, 57, 28, 54, -13, -17, 7, 8, 29, 56, 47, 57,
        -27, -27, -16, -16, -1, 17, -2, 1, -9, -26, -9, -10, -2, -4, 3, -3, -14, 2, -11, -2, -5, 2, 14, 5,
        -35, -8, 11, 2, 8, 15, -3, 1, -1, -18, -9, 10, -15, -25, -31, -50],
    K: [-65, 23, 16, -15, -56, -34, 2, 13, 29, -1, -20, -7, -8, -4, -38, -29, -9, 24, 2, -16, -20, 6, 22, -22,
        -17, -20, -12, -27, -30, -25, -14, -36, -49, -1, -27, -39, -46, -44, -33, -51, -14, -14, -22, -46, -44, -30, -15, -27,
        1, 7, -8, -64, -43, -16, 9, 8, -15, 36, 12, -54, 8, -28, 24, 14],
}
_EG = {
    P: [0, 0, 0, 0, 0, 0, 0, 0, 178, 173, 158, 134, 147, 132, 165, 187, 94, 100, 85, 67, 56, 53, 82, 84,
        32, 24, 13, 5, -2, 4, 17, 17, 13, 9, -3, -7, -7, -8, 3, -1, 4, 7, -6, 1, 0, -5, -1, -8,
        13, 8, 8, 10, 13, 0, 2, -7, 0, 0, 0, 0, 0, 0, 0, 0],
    N: [-58, -38, -13, -28, -31, -27, -63, -99, -25, -8, -25, -2, -9, -25, -24, -52, -24, -20, 10, 9, -1, -9, -19, -41,
        -17, 3, 22, 22, 22, 11, 8, -18, -18, -6, 16, 25, 16, 17, 4, -18, -23, -3, -1, 15, 10, -3, -20, -22,
        -42, -20, -10, -5, -2, -20, -23, -44, -29, -51, -23, -15, -22, -18, -50, -64],
    B: [-14, -21, -11, -8, -7, -9, -17, -24, -8, -4, 7, -12, -3, -13, -4, -14, 2, -8, 0, -1, -2, 6, 0, 4,
        -3, 9, 12, 9, 14, 10, 3, 2, -6, 3, 13, 19, 7, 10, -3, -9, -12, -3, 8, 10, 13, 3, -7, -15,
        -14, -18, -7, -1, 4, -9, -15, -27, -23, -9, -23, -5, -9, -16, -5, -17],
    R: [13, 10, 18, 15, 12, 12, 8, 5, 11, 13, 13, 11, -3, 3, 8, 3, 7, 7, 7, 5, 4, -3, -5, -3,
        4, 3, 13, 1, 2, 1, -1, 2, 3, 5, 8, 4, -5, -6, -8, -11, -4, 0, -5, -1, -7, -12, -8, -16,
        -6, -6, 0, 2, -9, -9, -11, -3, -9, 2, 3, -1, -5, -13, 4, -20],
    Q: [-9, 22, 22, 27, 27, 19, 10, 20, -17, 20, 32, 41, 58, 25, 30, 0, -20, 6, 9, 49, 47, 35, 19, 9,
        3, 22, 24, 45, 57, 40, 57, 36, -18, 28, 19, 47, 31, 34, 39, 23, -16, -27, 15, 6, 9, 17, 10, 5,
        -22, -23, -30, -16, -16, -23, -36, -32, -33, -28, -22, -43, -5, -32, -20, -41],
    K: [-74, -35, -18, -18, -11, 15, 4, -17, -12, 17, 14, 17, 17, 38, 23, 11, 10, 17, 23, 15, 20, 45, 44, 13,
        -8, 22, 24, 27, 26, 33, 26, 3, -18, -4, 21, 24, 27, 23, 9, -11, -19, -3, 11, 21, 23, 16, 7, -9,
        -27, -11, 4, 13, 14, 4, -5, -17, -53, -34, -21, -11, -28, -14, -24, -43],
}
# Pre-combined tables indexed [color][piece][python-chess square] (a1 = 0).
MG = {c: {pt: [0] * 64 for pt in range(1, 7)} for c in (WHITE, BLACK)}
EG = {c: {pt: [0] * 64 for pt in range(1, 7)} for c in (WHITE, BLACK)}
for _pt in range(1, 7):
    for _sq in range(64):
        MG[WHITE][_pt][_sq] = MG_VAL[_pt] + _MG[_pt][_sq ^ 56]
        EG[WHITE][_pt][_sq] = EG_VAL[_pt] + _EG[_pt][_sq ^ 56]
        MG[BLACK][_pt][_sq] = MG_VAL[_pt] + _MG[_pt][_sq]
        EG[BLACK][_pt][_sq] = EG_VAL[_pt] + _EG[_pt][_sq]

FILES = chess.BB_FILES


# ---------------------------------------------------------------------------
# Precomputed masks for the positional terms
# ---------------------------------------------------------------------------
BB_ALL = chess.BB_ALL
FILE_A, FILE_H = chess.BB_FILE_A, chess.BB_FILE_H
ADJ_FILES = [(FILES[f - 1] if f > 0 else 0) | (FILES[f + 1] if f < 7 else 0) for f in range(8)]
PASSED_MASK = {WHITE: [0] * 64, BLACK: [0] * 64}
for _sq in range(64):
    _f, _r = _sq & 7, _sq >> 3
    span = FILES[_f] | ADJ_FILES[_f]
    ahead_w = 0
    for rr in range(_r + 1, 8):
        ahead_w |= chess.BB_RANKS[rr]
    ahead_b = 0
    for rr in range(0, _r):
        ahead_b |= chess.BB_RANKS[rr]
    PASSED_MASK[WHITE][_sq] = span & ahead_w
    PASSED_MASK[BLACK][_sq] = span & ahead_b
CENTER_DIST = [max(3 - (s & 7), (s & 7) - 4) + max(3 - (s >> 3), (s >> 3) - 4) for s in range(64)]


def _kdist(a, b):
    return max(abs((a & 7) - (b & 7)), abs((a >> 3) - (b >> 3)))


def material_pst(b):
    """Fast part: tapered material + PST, White's view, plus the phase (0..24)."""
    mgw = egw = mgb = egb = 0
    phase = 0
    occw, occb = b.occupied_co[WHITE], b.occupied_co[BLACK]
    MW, EW, MB, EB = MG[WHITE], EG[WHITE], MG[BLACK], EG[BLACK]
    for pt, mask in ((P, b.pawns), (N, b.knights), (B, b.bishops), (R, b.rooks), (Q, b.queens), (K, b.kings)):
        if not mask:
            continue
        tm, te = MW[pt], EW[pt]
        for sq in scan(mask & occw):
            mgw += tm[sq]
            egw += te[sq]
            phase += PHASE_INC[pt]
        tm, te = MB[pt], EB[pt]
        for sq in scan(mask & occb):
            mgb += tm[sq]
            egb += te[sq]
            phase += PHASE_INC[pt]
    return mgw - mgb, egw - egb, min(phase, 24)


def move_delta(b, m):
    """Change of (mg, eg, phase), White's view, caused by move m (board before the move)."""
    if not m:
        return 0, 0, 0
    color = b.turn
    sgn = 1 if color == WHITE else -1
    frm, to = m.from_square, m.to_square
    pt = b.piece_type_at(frm)
    M, E = MG[color], EG[color]
    mgd = egd = phd = 0
    if pt == K and b.is_castling(m):
        rank = frm & 56
        if (to & 7) > (frm & 7) or (b.piece_type_at(to) == R and (to & 7) == 7):
            kto, rfrom, rto = rank + 6, rank + 7, rank + 5
        else:
            kto, rfrom, rto = rank + 2, rank + 0, rank + 3
        mgd = M[K][kto] - M[K][frm] + M[R][rto] - M[R][rfrom]
        egd = E[K][kto] - E[K][frm] + E[R][rto] - E[R][rfrom]
        return sgn * mgd, sgn * egd, 0
    newpt = m.promotion or pt
    mgd = M[newpt][to] - M[pt][frm]
    egd = E[newpt][to] - E[pt][frm]
    if m.promotion:
        phd += PHASE_INC[m.promotion]
    cpt = b.piece_type_at(to)
    capsq = to
    if cpt is None and pt == P and (frm & 7) != (to & 7):
        cpt = P
        capsq = to - 8 if color == WHITE else to + 8
    if cpt:
        oc = not color
        mgd += MG[oc][cpt][capsq]
        egd += EG[oc][cpt][capsq]
        phd -= PHASE_INC[cpt]
    return sgn * mgd, sgn * egd, phd


def taper(st, turn):
    mg, eg, ph = st
    ph = 24 if ph > 24 else (0 if ph < 0 else ph)
    s = (mg * ph + eg * (24 - ph)) // 24
    return (s if turn == WHITE else -s) + 10


def evaluate_fast(b, st=None):
    return taper(st if st is not None else material_pst(b), b.turn)


KING_SAFETY = False  # MEASURED worse (ACPL 65-66 vs 47-55 on 80 judged positions), kept off
KZONE = [chess.BB_KING_ATTACKS[s_] | chess.BB_SQUARES[s_] for s_ in range(64)]
KD_W = [0, 0, 8, 8, 16, 32, 0]


def king_danger(b, color, ph):
    """How much danger `color`'s king is in (cp, >= 0): enemy pieces hitting the squares around
    it, scaled up sharply when several pieces and the queen join, and by missing shelter pawns.
    "He feels the storm coming before it arrives." Middlegame only (tapered by phase)."""
    k = b.king(color)
    if k is None:
        return 0
    enemy = not color
    eocc = b.occupied_co[enemy]
    if not (b.queens & eocc):
        return 0
    zone = KZONE[k]
    weight = cnt = 0
    for pt, mask in ((N, b.knights), (B, b.bishops), (R, b.rooks), (Q, b.queens)):
        bb_ = mask & eocc
        while bb_:
            lsb = bb_ & -bb_
            sq = lsb.bit_length() - 1
            bb_ ^= lsb
            hit = b.attacks_mask(sq) & zone
            if hit:
                cnt += 1
                weight += KD_W[pt] * popcount(hit)
    # shelter: own pawns on the three files in front of the king
    my_p = b.pawns & b.occupied_co[color]
    kf = k & 7
    holes = 0
    for ff in (kf - 1, kf, kf + 1):
        if 0 <= ff < 8 and not (my_p & FILES[ff]):
            holes += 1
    if cnt < 2:
        return (3 * holes * ph) // 24
    danger = weight * (cnt - 1) // 4 + 6 * holes
    return (min(danger, 500) * ph) // 24


def evaluate(b, st=None):
    """Static evaluation in cp, side to move's view: tuned PeSTO material + piece-square tables
    (his trusted sense of the pieces), plus endgame knowledge only where tables are blind:
    the rule of the square in pawn endings, driving a bare king to the edge, and draw scaling."""
    stv = st if st is not None else material_pst(b)
    ph = stv[2]
    base = taper(stv, b.turn)
    if ph > 7:
        if KING_SAFETY and b.queens:
            return base + king_danger(b, not b.turn, ph) - king_danger(b, b.turn, ph)
        return base
    s = base - 10 if b.turn == WHITE else -(base - 10)  # White's view
    occ_w, occ_b = b.occupied_co[WHITE], b.occupied_co[BLACK]
    pawns = {WHITE: b.pawns & occ_w, BLACK: b.pawns & occ_b}
    kings = {WHITE: b.king(WHITE), BLACK: b.king(BLACK)}
    npm = {}
    for color, c_occ in ((WHITE, occ_w), (BLACK, occ_b)):
        npm[color] = (320 * popcount(b.knights & c_occ) + 330 * popcount(b.bishops & c_occ)
                      + 500 * popcount(b.rooks & c_occ) + 900 * popcount(b.queens & c_occ))
    for color in (WHITE, BLACK):
        enemy = not color
        ek = kings[enemy]
        if npm[enemy] or ek is None:
            continue
        sign = 1 if color == WHITE else -1
        best_run = 0
        bb_ = pawns[color]
        while bb_:
            lsb = bb_ & -bb_
            sq = lsb.bit_length() - 1
            bb_ ^= lsb
            if PASSED_MASK[color][sq] & pawns[enemy]:
                continue
            rr = (sq >> 3) if color == WHITE else 7 - (sq >> 3)
            prom = (sq & 7) + (56 if color == WHITE else 0)
            dist = 7 - rr - (1 if rr == 1 else 0)
            tempo = 0 if b.turn == color else 1
            if dist < _kdist(ek, prom) - tempo:  # the enemy king cannot catch it
                best_run = max(best_run, 500 + 20 * rr)
        s += sign * best_run
    strong = WHITE if s > 0 else BLACK
    weak = not strong
    if not pawns[strong] and npm[strong] - npm[weak] < 400:
        s //= 8  # a minor piece up without pawns cannot win
    elif (npm[WHITE] == 330 and npm[BLACK] == 330 and popcount(b.bishops) == 2
          and popcount(b.occupied & ~b.pawns & ~b.kings) == 2):
        if bool(b.bishops & occ_w & chess.BB_LIGHT_SQUARES) != bool(b.bishops & occ_b & chess.BB_LIGHT_SQUARES):
            s //= 2  # opposite-coloured bishops
    if npm[weak] == 0 and not pawns[weak] and npm[strong] >= 500 and kings[weak] is not None:
        bonus = 10 * CENTER_DIST[kings[weak]] + 4 * (7 - _kdist(kings[WHITE], kings[BLACK]))
        s += bonus if strong == WHITE else -bonus
    return (s if b.turn == WHITE else -s) + 10


FULL_EVAL = True
ECACHE = {}  # evaluation memory, shared across moves (cleared when it grows large)


def _see(b, move, see_fn):
    try:
        return see_fn(b, move)
    except Exception:
        return 0


class Timeout(Exception):
    pass


class HumanCalc:
    """Selective, depth-limited calculation. One instance per move; the transposition table,
    killers and history can be shared across moves (the player's memory of the game so far)."""

    def __init__(self, deadline, stop_ev=None, see_fn=None, max_ply=40, tt=None, history=None):
        self.deadline = deadline
        self.stop_ev = stop_ev
        self.see_fn = see_fn
        self.nodes = 0
        self.max_ply = max_ply
        self.tt = tt if tt is not None else {}
        self.killers = [[None, None] for _ in range(128)]
        self.history = history if history is not None else {}
        self.seldepth = 0
        self.armed = False  # the first depth always finishes
        self.ecache = ECACHE

    def _tick(self):
        self.nodes += 1
        if self.armed and (self.nodes & 127) == 0:
            if time.perf_counter() > self.deadline or (self.stop_ev is not None and self.stop_ev.is_set()):
                raise Timeout()

    # --- move ordering ---------------------------------------------------------
    def _order(self, b, moves, tt_move, ply):
        k0, k1 = self.killers[ply] if ply < 128 else (None, None)
        hist = self.history
        turn = b.turn
        scored = []
        for m in moves:
            if m == tt_move:
                s = 10 ** 7
            elif b.is_capture(m):
                victim = b.piece_type_at(m.to_square) or P
                attacker = b.piece_type_at(m.from_square) or P
                s = 10 ** 6 + 10 * SEE_VAL[victim] - SEE_VAL[attacker] // 10
            elif m.promotion:
                s = 9 * 10 ** 5 + m.promotion
            elif m == k0:
                s = 8 * 10 ** 5
            elif m == k1:
                s = 7 * 10 ** 5
            else:
                s = hist.get((turn, m.from_square, m.to_square), 0)
            scored.append((s, m))
        scored.sort(key=lambda x: -x[0])
        return [m for _, m in scored]

    # --- quiescence: calculate captures until the position is quiet ---------------
    def qsearch(self, b, alpha, beta, ply, st):
        self._tick()
        if ply > self.seldepth:
            self.seldepth = ply
        if b.is_check():
            moves = list(b.legal_moves)
            if not moves:
                return -MATE + ply
            if ply >= self.max_ply:
                return evaluate_fast(b, st)
            best = -INF
            for m in self._order(b, moves, None, ply):
                d = move_delta(b, m)
                b.push(m)
                s = -self.qsearch(b, -beta, -alpha, ply + 1, (st[0] + d[0], st[1] + d[1], st[2] + d[2]))
                b.pop()
                if s > best:
                    best = s
                    if s > alpha:
                        alpha = s
                        if s >= beta:
                            break
            return best
        fast = taper(st, b.turn)
        if fast - 300 >= beta or fast + 300 <= alpha or ply >= self.max_ply:
            stand = fast  # lazy: positional terms cannot change the verdict
        else:
            ek = b._transposition_key()
            stand = self.ecache.get(ek)
            if stand is None:
                stand = evaluate(b, st) if FULL_EVAL else fast
                if len(self.ecache) < 300000:
                    self.ecache[ek] = stand
        if stand >= beta:
            return stand
        if stand > alpha:
            alpha = stand
        best = stand
        caps = []
        for m in b.generate_legal_captures():
            victim = b.piece_type_at(m.to_square) or P
            if stand + SEE_VAL[victim] + 200 < alpha and not m.promotion:
                continue
            attacker = b.piece_type_at(m.from_square)
            if SEE_VAL[attacker] > SEE_VAL[victim] and self.see_fn and _see(b, m, self.see_fn) < 0:
                continue
            caps.append((10 * SEE_VAL[victim] - SEE_VAL[attacker] // 10, m))
        seventh = chess.BB_RANK_7 if b.turn == WHITE else chess.BB_RANK_2
        pmask = b.pawns & b.occupied_co[b.turn] & seventh
        if pmask:
            for m in b.generate_legal_moves(from_mask=pmask, to_mask=~b.occupied & BB_ALL):
                if m.promotion == Q:
                    caps.append((8000, m))
        caps.sort(key=lambda x: -x[0])
        for _, m in caps:
            d = move_delta(b, m)
            b.push(m)
            s = -self.qsearch(b, -beta, -alpha, ply + 1, (st[0] + d[0], st[1] + d[1], st[2] + d[2]))
            b.pop()
            if s > best:
                best = s
                if s > alpha:
                    alpha = s
                    if s >= beta:
                        break
        return best

    # --- main calculation -----------------------------------------------------------
    def search(self, b, depth, alpha, beta, ply, st, null_ok=True):
        self._tick()
        if b.halfmove_clock >= 100:
            return 0
        if b.halfmove_clock >= 4 and b.is_repetition(2):
            return 0
        if b.is_insufficient_material():
            return 0
        in_check = b.is_check()
        if in_check and ply < self.max_ply:
            depth += 1
        if depth <= 0:
            return self.qsearch(b, alpha, beta, ply, st)
        key = b._transposition_key()
        ent = self.tt.get(key)
        tt_move = None
        if ent is not None:
            e_depth, e_flag, e_val, e_move = ent
            tt_move = e_move
            if e_depth >= depth:
                if e_val > MATE - 500:
                    e_val -= ply
                elif e_val < -MATE + 500:
                    e_val += ply
                if e_flag == 0:
                    return e_val
                if e_flag == 1 and e_val >= beta:
                    return e_val
                if e_flag == -1 and e_val <= alpha:
                    return e_val
        static = None
        pv_node = beta - alpha > 1
        # null move: "even if I pass, is he still in trouble?" (not in pawn endings: zugzwang)
        if null_ok and not pv_node and depth >= 3 and not in_check and abs(beta) < MATE - 500:
            own = b.occupied_co[b.turn]
            if own & ~b.pawns & ~b.kings:
                static = taper(st, b.turn)
                if static >= beta:
                    r = 3 if depth >= 6 else 2
                    b.push(chess.Move.null())
                    s = -self.search(b, depth - 1 - r, -beta, -beta + 1, ply + 1, st, False)
                    b.pop()
                    if s >= beta:
                        return beta
        moves = list(b.legal_moves)
        if not moves:
            return -MATE + ply if in_check else 0
        futile = False
        if depth <= 2 and not in_check and not pv_node and abs(alpha) < MATE - 500:
            if static is None:
                static = taper(st, b.turn)
            if static + (120 if depth == 1 else 300) <= alpha:
                futile = True
        a0 = alpha
        best, best_move = -INF, None
        k0, k1 = self.killers[ply] if ply < 128 else (None, None)
        searched = 0
        for i, m in enumerate(self._order(b, moves, tt_move, ply)):
            quiet = not b.is_capture(m) and not m.promotion
            d = move_delta(b, m)
            cst = (st[0] + d[0], st[1] + d[1], st[2] + d[2])
            b.push(m)
            gives = b.is_check()
            if futile and quiet and searched > 0 and not gives:
                b.pop()
                continue
            if searched == 0:
                s = -self.search(b, depth - 1, -beta, -alpha, ply + 1, cst)
            else:
                r = 0
                if depth >= 3 and quiet and not in_check and not gives and i >= 3 and m != k0 and m != k1:
                    r = 1 if i < 8 else 2
                    if r > depth - 2:
                        r = depth - 2
                s = -self.search(b, depth - 1 - r, -alpha - 1, -alpha, ply + 1, cst)
                if r and s > alpha:
                    s = -self.search(b, depth - 1, -alpha - 1, -alpha, ply + 1, cst)
                if alpha < s < beta:
                    s = -self.search(b, depth - 1, -beta, -alpha, ply + 1, cst)
            b.pop()
            searched += 1
            if s > best:
                best, best_move = s, m
                if s > alpha:
                    alpha = s
                    if s >= beta:
                        if quiet and ply < 128:
                            kl = self.killers[ply]
                            if kl[0] != m:
                                kl[1] = kl[0]
                                kl[0] = m
                            hk = (b.turn, m.from_square, m.to_square)
                            self.history[hk] = self.history.get(hk, 0) + depth * depth
                        break
        if best_move is None:
            return taper(st, b.turn) if not in_check else -MATE + ply
        flag = 1 if best >= beta else (0 if best > a0 else -1)
        sv = best
        if sv > MATE - 500:
            sv += ply
        elif sv < -MATE + 500:
            sv -= ply
        self.tt[key] = (depth, flag, sv, best_move)
        return best

    def root(self, b, moves, order, max_depth, window):
        """Score every root move down to (best - window). Returns (scores, depth_done)."""
        scores, done = {}, 0
        order = list(order)
        prev_best = None
        st0 = material_pst(b)
        for d in range(1, max_depth + 1):
            cur = {}
            best = -INF
            try:
                for i, m in enumerate(order):
                    floor = best - window if best > -INF else -INF
                    dl = move_delta(b, m)
                    cs = (st0[0] + dl[0], st0[1] + dl[1], st0[2] + dl[2])
                    b.push(m)
                    if b.is_checkmate():
                        s = MATE - 1
                    elif i == 0:
                        if prev_best is not None and d >= 4 and abs(prev_best) < MATE - 500:
                            lo, hi = prev_best - 40, prev_best + 40  # aspiration window
                            s = -self.search(b, d - 1, -hi, -lo, 1, cs)
                            if s <= lo or s >= hi:
                                s = -self.search(b, d - 1, -INF, INF, 1, cs)
                        else:
                            s = -self.search(b, d - 1, -INF, INF, 1, cs)
                    else:
                        s = -self.search(b, d - 1, -INF, -floor, 1, cs)
                    b.pop()
                    cur[m] = s
                    if s > best:
                        best = s
            except Timeout:
                while len(b.move_stack) > self._root_len:
                    b.pop()
                if order and order[0] in cur and done:
                    for m in cur:
                        scores[m] = cur[m]
                break
            scores, done = cur, d
            prev_best = best
            self.armed = True
            order = sorted(order, key=lambda m: -scores[m])
            if abs(best) >= MATE - 100:
                break
            if time.perf_counter() > self.deadline:
                break
        return scores, done

    def run(self, b, moves, order, max_depth, window):
        self._root_len = len(b.move_stack)
        if len(ECACHE) > 250000:
            ECACHE.clear()
        return self.root(b, moves, order, max_depth, window)


# ---------------------------------------------------------------------------
# Fast calculation core (D-41): the same calculation, compiled (core/jb18core.cpp).
# One helper process per engine, kept for the whole session (its memory of the game persists).
# Falls back to the Python HumanCalc above if the helper is missing or fails.
# ---------------------------------------------------------------------------
import os as _os
import subprocess as _sp
import sys as _sys
import threading as _th

_HERE = _os.path.dirname(_os.path.abspath(__file__))


def core_path():
    cand = []
    if _sys.platform.startswith("win"):
        cand.append(_os.path.join(_HERE, "core", "jb18core-v2.exe"))  # newer build (best-move fix), if present
        cand.append(_os.path.join(_HERE, "core", "jb18core.exe"))
    elif _sys.platform == "darwin":
        cand.append(_os.path.join(_HERE, "core", "jb18core-mac"))
    else:
        cand.append(_os.path.join(_HERE, "core", "jb18core-linux"))
    cand.append(_os.path.join(_HERE, "core", "jb18core"))
    for c in cand:
        if _os.path.isfile(c) and _os.access(c, _os.X_OK):
            return c
    return None


class FastCore:
    def __init__(self, path):
        flags = 0x08000000 if _sys.platform.startswith("win") else 0  # CREATE_NO_WINDOW
        self.p = _sp.Popen([path], stdin=_sp.PIPE, stdout=_sp.PIPE, stderr=_sp.DEVNULL, text=True, bufsize=1,
                           creationflags=flags)
        self.lock = _th.Lock()
        self.ok = self._ask("isready") == "readyok"

    def _ask(self, line):
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()
        return self.p.stdout.readline().strip()

    def newgame(self):
        with self.lock:
            self._ask("newgame")

    def score(self, b, window, max_depth, ms, stop_ev=None):
        root = b.root()
        cmd = "score %d %d %d fen %s" % (int(window), int(max_depth), max(1, int(ms)), root.fen())
        if b.move_stack:
            cmd += " moves " + " ".join(m.uci() for m in b.move_stack)
        with self.lock:
            done = _th.Event()

            def watch():
                while not done.wait(0.01):
                    if stop_ev is not None and stop_ev.is_set():
                        try:
                            self.p.stdin.write("stop\n")
                            self.p.stdin.flush()
                        except Exception:
                            pass
                        return
            w = _th.Thread(target=watch, daemon=True)
            w.start()
            try:
                line = self._ask(cmd)
            finally:
                done.set()
        parts = line.split()
        if not parts or parts[0] != "result":
            raise RuntimeError("core: " + line)
        depth, nodes, seld = int(parts[1]), int(parts[2]), int(parts[3])
        sc = {}
        for i in range(4, len(parts) - 1, 2):
            sc[parts[i]] = int(parts[i + 1])
        return sc, depth, nodes, seld

    def close(self):
        try:
            self.p.stdin.write("quit\n")
            self.p.stdin.flush()
        except Exception:
            pass


_CORE = None
_CORE_FAILED = False
_RESTARTS = [0]


def get_core():
    global _CORE, _CORE_FAILED
    if _CORE is not None or _CORE_FAILED:
        return _CORE
    path = core_path()
    if not path:
        _CORE_FAILED = True
        return None
    try:
        c = FastCore(path)
        if c.ok:
            _CORE = c
        else:
            _CORE_FAILED = True
    except Exception:
        _CORE_FAILED = True
    return _CORE


class FastCalc:
    """Same interface as HumanCalc, answered by the compiled core."""

    def __init__(self, core, deadline, stop_ev=None):
        self.core = core
        self.deadline = deadline
        self.stop_ev = stop_ev
        self.nodes = 0
        self.seldepth = 0

    def run(self, b, moves, order, max_depth, window):
        global _CORE, _CORE_FAILED
        ms = max(1, int(1000 * (self.deadline - time.perf_counter())))
        try:
            sc, depth, self.nodes, self.seldepth = self.core.score(b, -max(1, int(window)), max_depth, ms, self.stop_ev)
        except Exception:
            # the fast core stopped: restart it (up to 3 times a session) and retry once if time allows
            _RESTARTS[0] += 1
            _CORE = None
            if _RESTARTS[0] <= 3:
                core = get_core()
                ms = int(1000 * (self.deadline - time.perf_counter()))
                if core is not None and ms > 30:
                    try:
                        self.core = core
                        sc, depth, self.nodes, self.seldepth = core.score(b, -max(1, int(window)), max_depth, ms, self.stop_ev)
                        out = {m: sc.get(m.uci()) for m in moves}
                        if all(v is not None and v > -INF // 2 for v in out.values()):
                            return out, depth
                    except Exception:
                        _CORE = None
            else:
                _CORE_FAILED = True
            hc = HumanCalc(self.deadline, self.stop_ev, None)
            res = hc.run(b, moves, order, max_depth, window)
            self.nodes = hc.nodes
            return res
        out = {}
        for m in moves:
            v = sc.get(m.uci())
            if v is None or v <= -INF // 2:
                return {}, 0
            out[m] = v
        return out, depth


def make_calc(deadline, stop_ev=None, see_fn=None, tt=None, history=None, use_core=True):
    """His calculation: the fast core when available, otherwise the Python version."""

    if use_core:
        core = get_core()
        if core is not None:
            return FastCalc(core, deadline, stop_ev)
    return HumanCalc(deadline, stop_ev, see_fn, tt=tt, history=history)


def core_newgame():
    if _CORE is not None:
        try:
            _CORE.newgame()
        except Exception:
            pass
