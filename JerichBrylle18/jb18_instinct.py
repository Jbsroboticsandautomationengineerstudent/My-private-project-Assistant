"""Master instinct (D-49): what kind of move would the masters choose here?

Trained on 187,045 moves from every stage (move 9 to the end) of 21,573 games by Carlsen, Caruana,
Kasparov, Fischer, Alekhine, Tal and Morphy: a conditional-logit model over simple, explainable move
features, with separate weights for the middlegame and the endgame. It never copies a move; it gives
him the masters' taste, which he uses to choose between moves he already judges playable.
"""
import json
import os

import chess

VAL = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}
NAMES = ["capture", "gain", "check", "promo", "castle", "P", "N", "B", "R", "Q", "K", "centre", "develop",
         "forward", "retreat", "kingzone", "hanging", "recapture", "passer", "king_active", "attacks", "trade"]
NF = len(NAMES)
_CENTRE = [1.0 - (abs(3.5 - chess.square_file(s)) + abs(3.5 - chess.square_rank(s))) / 7.0 for s in chess.SQUARES]


def phase_of(b):
    npm = sum(VAL[p.piece_type] for p in b.piece_map().values() if p.piece_type not in (chess.PAWN, chess.KING))
    return 0 if npm > 26 else 1  # 0 = opening/middlegame, 1 = endgame-ish


def feats(b, m):
    """Feature vector of move m in position b (side to move = mover)."""
    me = b.turn
    f = [0.0] * NF
    pt = b.piece_type_at(m.from_square)
    cap = b.piece_type_at(m.to_square) if b.is_capture(m) else None
    if b.is_en_passant(m):
        cap = chess.PAWN
    if cap:
        f[0] = 1.0
        f[1] = (VAL[cap] - (VAL[pt] if b.is_attacked_by(not me, m.to_square) else 0)) / 9.0
        f[21] = 1.0 if VAL[cap] == VAL[pt] and pt != chess.PAWN else 0.0
    if b.gives_check(m):
        f[2] = 1.0
    if m.promotion:
        f[3] = 1.0
    if b.is_castling(m):
        f[4] = 1.0
    f[5 + pt - 1] = 1.0
    f[11] = _CENTRE[m.to_square]
    back = 0 if me == chess.WHITE else 7
    if pt in (chess.KNIGHT, chess.BISHOP) and chess.square_rank(m.from_square) == back:
        f[12] = 1.0
    dr = chess.square_rank(m.to_square) - chess.square_rank(m.from_square)
    if me == chess.BLACK:
        dr = -dr
    f[13] = max(0, dr) / 7.0
    f[14] = 1.0 if dr < 0 else 0.0
    if b.move_stack and m.to_square == b.peek().to_square and cap:
        f[17] = 1.0
    k_opp = b.king(not me)
    b.push(m)
    try:
        att = b.attacks(m.to_square)
        if k_opp is not None:
            f[15] = len(att & chess.SquareSet(chess.BB_KING_ATTACKS[k_opp])) / 4.0
        if pt != chess.KING and b.is_attacked_by(b.turn, m.to_square):
            low = any(VAL[b.piece_type_at(s)] < VAL[pt] for s in b.attackers(b.turn, m.to_square))
            if low or not b.is_attacked_by(me, m.to_square):
                f[16] = VAL[pt] / 9.0
        if pt == chess.PAWN:
            ahead = chess.BB_FILES[chess.square_file(m.to_square)]
            for df in (-1, 1):
                fl = chess.square_file(m.to_square) + df
                if 0 <= fl < 8:
                    ahead |= chess.BB_FILES[fl]
            r = chess.square_rank(m.to_square)
            span = chess.BB_RANKS[r + 1:] if me == chess.WHITE else chess.BB_RANKS[:r]
            mask = 0
            for x in span:
                mask |= x
            if not (b.pieces(chess.PAWN, not me) & chess.SquareSet(ahead & mask)):
                f[18] = 1.0
        if pt == chess.KING:
            f[19] = _CENTRE[m.to_square] - _CENTRE[m.from_square]
        f[20] = len(att & b.occupied_co[not me]) / 4.0
    finally:
        b.pop()
    return f


class Instinct:
    def __init__(self, path=None):
        path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "jb18_instinct.json")
        self.w = None
        try:
            with open(path, encoding="utf-8") as fh:
                d = json.load(fh)
            if d.get("names") == NAMES:
                self.w = d["w"]  # [phase][feature]
        except Exception:
            self.w = None

    def logits(self, b, moves):
        if self.w is None:
            return None
        w = self.w[phase_of(b)]
        return {m: sum(wi * fi for wi, fi in zip(w, feats(b, m))) for m in moves}
