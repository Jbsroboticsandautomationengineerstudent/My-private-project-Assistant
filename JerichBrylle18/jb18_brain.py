# -*- coding: utf-8 -*-
"""
JB-18 human brain (D-46): the inner life that sits on top of his calculation and personality.

It never invents moves and never overrules his calculation: it only leans his choice among the moves
his calculation already judged playable (his tolerance window), and shapes how often a human
oversight slips in. How strongly it leans scales with his tier - a Novice is pushed around by
feelings, the Master feels them but his faith keeps him composed.

Parts (each is a small, explicit model - no black box):
  Limbic state      confidence, frustration (tilt), fear, excitement - updated from his own
                    evaluation over the game; faith makes frustration fade fast (Iglesia ni Cristo:
                    "a hidden path always exists").
  Working memory    one concrete plan held over several moves (attack the king's wing, push the
                    passed pawn, trade into a won ending, centralise the king, improve the worst
                    piece, hold and counter-punch). Moves that serve the plan feel right.
  Theory of mind    a model of the opponent built from his moves and clock: aggressive or
                    cautious, greedy or careful, fast or slow. He plays safer against a sharp
                    tactician and makes a mess against a careful defender. Kept across a match.
  Focus / tunnel    where his attention is (his plan's sector and the last moves). His oversights
                    happen while he is looking somewhere else.
  Energy            mental fatigue grows in long games; it raises the chance of a slip.
  Ego               he wants to win: he avoids repeating the position when he is fine, and
                    welcomes a draw only when he is clearly worse.
  Inspiration       each game one of the masters he studied colours his mood (Morphy, Tal,
                    Alekhine, Kasparov, Fischer, Carlsen, Caruana), with strength measured from
                    their games (core/master_fingerprints.json). It tilts his own personality
                    weights - it never copies a move.
"""
from __future__ import annotations

import json
import math
import os

import chess

HERE = os.path.dirname(os.path.abspath(__file__))
V = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}
TERMS = ("ctrl", "thrift", "psych", "skate", "hack", "faith", "pioneer")


def load_fingerprints():
    for p in (os.path.join(HERE, "core", "master_fingerprints.json"), os.path.join(HERE, "master_fingerprints.json")):
        if os.path.isfile(p):
            try:
                with open(p, encoding="utf-8") as fh:
                    return json.load(fh)
            except Exception:
                pass
    return {}


def inspiration_tilts(fp):
    """Turn each master's measured fingerprint into a gentle tilt (±25 %) of his own terms."""
    if not fp:
        return {}
    keys = ("checks_per_100", "sacrifice_pct", "opposite_castling_pct", "endgame_pct", "endgame_win_pct",
            "draw_pct", "win_pct", "avg_moves", "early_queen_trade_pct")
    mean = {k: sum(v[k] for v in fp.values()) / len(fp) for k in keys}
    sd = {k: (sum((v[k] - mean[k]) ** 2 for v in fp.values()) / len(fp)) ** 0.5 or 1.0 for k in keys}
    out = {}
    for name, v in fp.items():
        z = {k: (v[k] - mean[k]) / sd[k] for k in keys}
        t = {
            "hack": 0.10 * z["checks_per_100"] + 0.10 * z["sacrifice_pct"] + 0.05 * z["opposite_castling_pct"],
            "pioneer": 0.08 * z["sacrifice_pct"] + 0.06 * z["win_pct"] - 0.04 * z["avg_moves"],
            "psych": 0.07 * z["win_pct"] - 0.05 * z["draw_pct"],
            "skate": 0.08 * z["avg_moves"] + 0.06 * z["endgame_pct"],
            "thrift": 0.08 * z["endgame_win_pct"] + 0.04 * z["early_queen_trade_pct"],
            "ctrl": 0.06 * z["draw_pct"] - 0.04 * z["sacrifice_pct"],
            "faith": 0.05 * z["sacrifice_pct"],
        }
        out[name] = {k: max(-0.25, min(0.25, x)) for k, x in t.items()}
        out[name]["_risk"] = max(-0.3, min(0.3, 0.12 * z["sacrifice_pct"] + 0.08 * z["checks_per_100"] - 0.06 * z["draw_pct"]))
    return out


def material(b, c):
    return sum(V[p.piece_type] for p in b.piece_map().values() if p.color == c)


def king_zone_attackers(b, color):
    """How many enemy attacks land on `color`'s king and the squares around it."""
    k = b.king(color)
    if k is None:
        return 0
    zone = chess.SquareSet(chess.BB_KING_ATTACKS[k] | chess.BB_SQUARES[k])
    n = 0
    for sq in zone:
        n += len(b.attackers(not color, sq))
    return n


class Brain:
    def __init__(self, rng, faith=0.8):
        self.rng = rng
        self.faith = faith
        self.fp = load_fingerprints()
        self.tilts = inspiration_tilts(self.fp)
        # theory of mind persists across a match (same opponent in a GUI match)
        self.opp = {"aggression": 0.3, "greed": 0.3, "speed": 0.5, "moves": 0}
        self.frustration_carry = 0.0
        self.new_game()

    # ------------------------------------------------------------------ game lifecycle
    def new_game(self):
        self.confidence = 0.0
        self.frustration = 0.5 * self.frustration_carry * (1 - self.faith)  # faith: last game is let go
        self.fear = 0.0
        self.excitement = 0.0
        self.evals_by = {chess.WHITE: [], chess.BLACK: []}  # his own eval history per colour he plays
        self.evals = self.evals_by[chess.WHITE]
        self.plans = {chess.WHITE: (None, 0), chess.BLACK: (None, 0)}  # one plan in mind per colour he plays
        self.plan = None
        self.plan_since = 0
        self.focus = None  # set of squares his attention is on
        self.last_opp_clock = None
        self.inspiration = None
        if self.tilts and self.rng.random() < 0.8:
            names = sorted(self.tilts)
            weights = [max(0.2, self.fp[n]["games"] ** 0.25) for n in names]
            r = self.rng.random() * sum(weights)
            for n, w in zip(names, weights):
                r -= w
                if r <= 0:
                    self.inspiration = n
                    break
        for k in ("aggression", "greed", "speed"):  # the opponent picture fades a little between games
            self.opp[k] = 0.8 * self.opp[k] + 0.2 * {"aggression": 0.3, "greed": 0.3, "speed": 0.5}[k]

    def inspire_weights(self, w, terms):
        """Tilt his personality weights by today's inspiration (total weight unchanged)."""
        if not self.inspiration or self.inspiration not in self.tilts:
            return w
        t = self.tilts[self.inspiration]
        tot = sum(w)
        w2 = [x * (1 + t.get(name, 0.0)) for x, name in zip(w, terms)]
        s = sum(w2) or 1.0
        return [x * tot / s for x in w2]

    # ------------------------------------------------------------------ perception
    def observe(self, board, me, clock):
        """Read the opponent's last move and clock (theory of mind)."""
        if not board.move_stack or board.turn != me:
            return
        last = board.move_stack[-1]
        prev = board.copy(stack=False)
        try:
            prev = board.copy()
            prev.pop()
        except Exception:
            return
        aggressive = prev.is_capture(last) or board.is_check() or king_zone_attackers(board, me) >= 4
        greedy = prev.is_capture(last) and not board.attackers(me, last.to_square) == chess.SquareSet()
        a = 0.15
        self.opp["aggression"] = (1 - a) * self.opp["aggression"] + a * (1.0 if aggressive else 0.0)
        self.opp["greed"] = (1 - a) * self.opp["greed"] + a * (1.0 if greedy else 0.0)
        oc = clock.get("opp_time") if clock else None
        if oc is not None:
            if self.last_opp_clock is not None and self.last_opp_clock > oc:
                used = self.last_opp_clock - oc + (clock.get("opp_inc") or 0.0)
                ref = max(0.5, (clock.get("my_time") or 60.0) / 40.0)
                fast = 1.0 if used < 0.5 * ref else (0.0 if used > 1.5 * ref else 0.5)
                self.opp["speed"] = (1 - a) * self.opp["speed"] + a * fast
            self.last_opp_clock = oc
        self.opp["moves"] += 1
        self.focus = set(chess.SquareSet(chess.BB_KING_ATTACKS[last.to_square] | chess.BB_SQUARES[last.to_square]))

    def feel(self, board, me, v_now):
        """Limbic update from his own evaluation (centipawns, his view)."""
        self.evals = self.evals_by[me]
        self.plan, self.plan_since = self.plans[me]
        prev = self.evals[-1] if self.evals else v_now
        drop = prev - v_now
        decay = 0.55 if self.faith >= 0.5 else 0.8
        self.frustration *= decay
        if drop >= 120 and abs(prev) < 2000:
            self.frustration = min(1.0, self.frustration + min(1.0, drop / 400.0))
        danger = king_zone_attackers(board, me)
        self.fear = 0.6 * self.fear + 0.4 * min(1.0, max(0.0, (danger - 2) / 5.0))
        my_attack = king_zone_attackers(board, not me)
        rising = v_now - prev
        self.excitement = 0.6 * self.excitement + 0.4 * min(1.0, max(0.0, (my_attack - 2) / 5.0 + max(0, rising) / 300.0))
        self.confidence = 0.7 * self.confidence + 0.3 * math.tanh(v_now / 300.0)
        self.evals.append(v_now)
        self.frustration_carry = self.frustration
        self._update_plan(board, me, v_now)
        self.plans[me] = (self.plan, self.plan_since)

    # ------------------------------------------------------------------ working memory: one plan
    def _update_plan(self, board, me, v):
        ply = board.ply()
        if self.plan and ply - self.plan_since < 14 and abs(v - (self.evals[-2] if len(self.evals) > 1 else v)) < 150:
            return
        npm = material(board, me) + material(board, not me) - len(board.pieces(chess.PAWN, me)) - len(board.pieces(chess.PAWN, not me))
        ek = board.king(not me)
        plan = None
        passed = [sq for sq in board.pieces(chess.PAWN, me)
                  if not any(board.piece_at(s) == chess.Piece(chess.PAWN, not me)
                             for s in chess.SquareSet(_passed_mask(sq, me)))]
        adv = [sq for sq in passed if (chess.square_rank(sq) if me == chess.WHITE else 7 - chess.square_rank(sq)) >= 3]
        if npm <= 14:
            plan = ("push the passed pawn", set(adv)) if adv else ("centralise the king", {27, 28, 35, 36})
        elif v >= 180 and npm > 14:
            plan = ("trade into a won ending", set())
        elif v <= -150:
            plan = ("hold and counter-punch", set())
        elif ek is not None and board.queens & board.occupied_co[me]:
            f = chess.square_file(ek)
            if f >= 5:
                plan = ("attack on the kingside", set(chess.SquareSet(chess.BB_FILE_F | chess.BB_FILE_G | chess.BB_FILE_H)))
            elif f <= 2:
                plan = ("attack on the queenside", set(chess.SquareSet(chess.BB_FILE_A | chess.BB_FILE_B | chess.BB_FILE_C)))
        if plan is None:
            plan = ("improve the worst piece", set())
        if not self.plan or plan[0] != self.plan[0]:
            self.plan_since = ply
        self.plan = plan

    # ------------------------------------------------------------------ influence on his choice
    def amplitude(self, dial):
        """How much feelings move him: a Novice is pushed around, the Master stays composed."""
        s = max(0.0, min(1.0, (dial - 400) / 2400.0))
        return 1.0 - 0.75 * s

    def risk(self, dial):
        A = self.amplitude(dial)
        r = 0.6 * self.excitement + 0.5 * self.frustration - 0.6 * self.fear
        r += 0.35 * (0.5 - self.opp["aggression"]) * 2 * 0.5  # careful opponent -> make a mess
        r -= 0.25 * max(0.0, self.opp["aggression"] - 0.5) * 2  # sharp opponent -> play safer
        if self.inspiration and self.inspiration in self.tilts:
            r += self.tilts[self.inspiration]["_risk"]
        return max(-1.0, min(1.0, A * r + (1 - A) * 0.3 * r))

    def tau_mult(self, dial):
        return 1.0 + self.amplitude(dial) * 0.6 * self.frustration

    def blink_mult(self, dial, ply):
        A = self.amplitude(dial)
        fatigue = max(0.0, min(1.0, (ply - 80) / 120.0))
        return max(0.7, min(2.5, 1.0 + A * (0.8 * self.frustration + 0.5 * self.fear + 0.6 * fatigue)))

    def in_focus(self, m):
        f = self.focus
        plan_sq = self.plan[1] if self.plan else set()
        return (f is not None and (m.from_square in f or m.to_square in f)) or m.to_square in plan_sq

    def plan_bonus(self, board, m, me, v_after, v_best):
        """How well a move serves the plan he is holding in mind (0..1)."""
        if not self.plan:
            return 0.0
        name, sqs = self.plan
        pt = board.piece_type_at(m.from_square)
        ek = board.king(not me)
        if name.startswith("attack") and ek is not None and pt not in (chess.KING, None):
            d0 = chess.square_distance(m.from_square, ek)
            d1 = chess.square_distance(m.to_square, ek)
            return 1.0 if d1 < d0 else 0.0
        if name == "push the passed pawn":
            if pt == chess.PAWN and m.from_square in sqs:
                return 1.0
            if pt == chess.ROOK and any(chess.square_file(m.to_square) == chess.square_file(s) for s in sqs):
                return 0.6
            return 0.0
        if name == "centralise the king":
            if pt == chess.KING:
                c = {27, 28, 35, 36}
                d0 = min(chess.square_distance(m.from_square, s) for s in c)
                d1 = min(chess.square_distance(m.to_square, s) for s in c)
                return 1.0 if d1 < d0 else 0.0
            return 0.0
        if name == "trade into a won ending":
            if board.is_capture(m):
                victim = board.piece_type_at(m.to_square)
                if victim and victim != chess.PAWN and V.get(victim, 0) >= V.get(pt, 0):
                    return 1.0
            return 0.0
        if name == "hold and counter-punch":
            return 0.6 if board.gives_check(m) or board.is_capture(m) else 0.0
        if name == "improve the worst piece" and pt in (chess.KNIGHT, chess.BISHOP, chess.ROOK):
            before = len(board.attacks(m.from_square))
            b2 = board.copy(stack=False)
            b2.push(m)
            after = len(b2.attacks(m.to_square))
            return 1.0 if after >= before + 3 else 0.0
        return 0.0

    def draw_feeling(self, board, m, v_best):
        """Ego: no repetition when he is fine; a draw is welcome only when he is clearly worse."""
        b2 = board.copy()
        b2.push(m)
        if b2.can_claim_draw() or b2.is_repetition(2):
            if v_best >= -40:
                return -1.0
            if v_best <= -150:
                return +1.0
        return 0.0

    def describe(self):
        parts = []
        if self.frustration > 0.35:
            parts.append("frustrated, breathing, letting it go")
        elif self.fear > 0.4:
            parts.append("feels danger near his king")
        elif self.excitement > 0.4:
            parts.append("excited, the attack is coming")
        elif self.confidence > 0.4:
            parts.append("calm and confident")
        if self.plan:
            parts.append("plan: " + self.plan[0])
        if self.inspiration:
            parts.append("inspired by " + self.inspiration)
        if self.opp["moves"] >= 6:
            if self.opp["aggression"] > 0.55:
                parts.append("reads a sharp opponent")
            elif self.opp["aggression"] < 0.2:
                parts.append("reads a careful opponent")
        return " | ".join(parts)


def _passed_mask(sq, color):
    f, r = chess.square_file(sq), chess.square_rank(sq)
    bb = 0
    for ff in (f - 1, f, f + 1):
        if 0 <= ff < 8:
            rr = range(r + 1, 8) if color == chess.WHITE else range(0, r)
            for x in rr:
                bb |= chess.BB_SQUARES[chess.square(ff, x)]
    return bb
