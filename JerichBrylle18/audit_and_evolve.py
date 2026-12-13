#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
audit_and_evolve.py - JerichBrylle 18 audit, calibration and constrained self-improvement harness.

  python audit_and_evolve.py --games 40 --target-elo 1987 --seed 1 \
      [--reference-engine PATH --reference-elo 1500] [--human-pgn FILE]
  python audit_and_evolve.py --calibrate --positions 6000 --seed 7

Every game runs on a virtual clock (no real sleeping). Prints the six-part scorecard, writes
jb18_gap_report.json, and runs one Natural Evolution Strategies step whose accepted weights go to
jb18_weights.json (versioned, with history). Numbers are labelled MEASURED or ESTIMATED.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import sys
import time

import numpy as np
import chess
import chess.engine
import chess.pgn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import jerichbrylle18 as J  # noqa: E402

PHASES = ("opening", "middlegame", "endgame")


def phase_of(b):
    if b.fullmove_number <= 12:
        return "opening"
    return "endgame" if J.game_phase_eg(b) >= 0.6 else "middlegame"


# ---------------------------------------------------------------------------
# Players
# ---------------------------------------------------------------------------
class RandomPlayer:
    name = "random"

    def __init__(self, seed):
        self.rng = random.Random(seed)

    def new_game(self):
        pass

    def move(self, b, clock):
        return self.rng.choice(list(b.legal_moves)), 0.05, None


class GreedyPlayer:
    """Captures the most valuable thing it can by SEE, else a random move."""
    name = "greedy"

    def __init__(self, seed):
        self.rng = random.Random(seed)

    def new_game(self):
        pass

    def move(self, b, clock):
        ms = list(b.legal_moves)
        caps = [(J.see_move(b, m), m) for m in ms if b.is_capture(m)]
        caps = [c for c in caps if c[0] > 0]
        if caps:
            return max(caps, key=lambda c: c[0])[1], 0.05, None
        return self.rng.choice(ms), 0.05, None


class JBPlayer:
    def __init__(self, elo, seed, mode="DarkHumble_Observer", theta=None, blink=True, drift=100, label=None):
        self.core = J.JB18Core(seed=seed)
        self.core.set_option("Strength_Preset", "Custom")
        self.core.set_option("Target_ELO", elo)
        self.core.set_option("Personality_Mode", mode)
        self.core.set_option("Human_Blink_Enabled", "true" if blink else "false")
        self.core.set_option("Session_Mood_Drift", drift)
        if theta is not None:
            self.core.theta.update(json.loads(json.dumps(theta)))
            self.core.draw_mood(redraw=False)
        self.elo = elo
        self.name = label or ("JB18@%d" % elo)

    def new_game(self):
        self.core.new_game()

    def move(self, b, clock):
        d = self.core.think(b, clock)
        return d.move, d.think, d


class RefPlayer:
    def __init__(self, path, elo, movetime=0.05):
        self.eng = chess.engine.SimpleEngine.popen_uci(path)
        opts = self.eng.options
        if "UCI_LimitStrength" in opts:
            lo = opts["UCI_Elo"].min if "UCI_Elo" in opts else elo
            self.elo = max(elo, lo or elo)
            self.eng.configure({"UCI_LimitStrength": True, "UCI_Elo": self.elo})
        else:
            self.elo = elo
        self.movetime = movetime
        self.name = "ref@%d" % self.elo

    def new_game(self):
        pass

    def move(self, b, clock):
        r = self.eng.play(b, chess.engine.Limit(time=self.movetime))
        return r.move, self.movetime, None

    def close(self):
        try:
            self.eng.quit()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Game loop on a virtual clock
# ---------------------------------------------------------------------------
def play_game(white, black, base=180.0, inc=2.0, max_plies=220, opening_plies=0, rng=None):
    b = chess.Board()
    if rng and opening_plies:
        for _ in range(opening_plies):
            ms = list(b.legal_moves)
            if not ms:
                break
            b.push(rng.choice(ms))
    white.new_game()
    black.new_game()
    clocks = {chess.WHITE: base, chess.BLACK: base}
    records = []
    result = None
    flagged = None
    while True:
        if b.is_game_over(claim_draw=True):
            result = b.result(claim_draw=True)
            break
        if b.ply() >= max_plies:
            v = J.static_eval_white(b)
            result = "1-0" if v > 300 else ("0-1" if v < -300 else "1/2-1/2")
            break
        side = b.turn
        pl = white if side == chess.WHITE else black
        clock = {"mode": "clock", "my_time": clocks[side], "my_inc": inc}
        mv, t, dec = pl.move(b, clock)
        if dec is not None:
            t = max(t, dec.compute)
        clocks[side] -= t
        if clocks[side] <= 0:
            flagged = side
            result = "0-1" if side == chess.WHITE else "1-0"
            break
        clocks[side] += inc
        if dec is not None:
            records.append({"fen": b.fen(), "ply": b.ply(), "color": side, "move": mv.uci(), "dec": dec,
                            "think": t, "clock_before": clock["my_time"], "phase": phase_of(b),
                            "board": b.copy(stack=8)})
        b.push(mv)
    return {"result": result, "records": records, "moves": [m.uci() for m in b.move_stack],
            "flagged": flagged, "final": b, "white": white.name, "black": black.name}


def score_for(res, color):
    r = res["result"]
    if r == "1/2-1/2":
        return 0.5
    return 1.0 if (r == "1-0") == (color == chess.WHITE) else 0.0


def match(jb, opp, games, rng, opening_plies=2):
    out = []
    for g in range(games):
        if g % 2 == 0:
            res = play_game(jb, opp, opening_plies=opening_plies, rng=rng)
            col = chess.WHITE
        else:
            res = play_game(opp, jb, opening_plies=opening_plies, rng=rng)
            col = chess.BLACK
        res["jb_color"] = col
        res["score"] = score_for(res, col)
        res["opp"] = opp.name
        out.append(res)
    return out


def elo_from_score(s, n_games, var):
    """Performance difference with a 95% interval from the score's standard error. MEASURED."""
    s = min(max(s, 1e-3), 1 - 1e-3)
    d = -400 * math.log10(1 / s - 1)
    se = math.sqrt(max(var, 1e-9) / max(n_games, 1))
    lo, hi = min(max(s - 1.96 * se, 1e-3), 1 - 1e-3), min(max(s + 1.96 * se, 1e-3), 1 - 1e-3)
    return d, -400 * math.log10(1 / lo - 1), -400 * math.log10(1 / hi - 1)


# ---------------------------------------------------------------------------
# Scorecard pieces
# ---------------------------------------------------------------------------
def jb_moves(games):
    for g in games:
        for r in g["records"]:
            if r["color"] == g["jb_color"]:
                yield g, r


def move_drop(r, ref):
    """Centipawn loss of a JB move: reference engine when available, else gate value (approx.)."""
    if ref is not None:
        b = chess.Board(r["fen"])
        try:
            info = ref.analyse(b, chess.engine.Limit(depth=10), multipv=1)
            best = info[0]["score"].pov(b.turn).score(mate_score=3000)
            b.push(chess.Move.from_uci(r["move"]))
            info2 = ref.analyse(b, chess.engine.Limit(depth=10))
            after = -info2["score"].pov(b.turn).score(mate_score=3000)
            return max(0.0, float(best - after))
        except Exception:
            pass
    return max(0.0, float(r["dec"].info.get("drop", 0.0)))


def error_profile(games, ref):
    per_phase = {p: [] for p in PHASES}
    per_game_acc = []
    for g in games:
        drops = []
        for r in g["records"]:
            if r["color"] != g["jb_color"]:
                continue
            d = min(1000.0, move_drop(r, ref))
            r["drop_cp"] = d
            per_phase[r["phase"]].append(d)
            drops.append(d)
        if drops:
            per_game_acc.append(100 * statistics.mean(math.exp(-0.004 * x) for x in drops))
    out = {}
    for p in PHASES:
        xs = per_phase[p]
        out[p] = {"n": len(xs), "acpl": statistics.mean(xs) if xs else float("nan"),
                  "err150_per100": 100 * sum(1 for x in xs if x >= 150) / len(xs) if xs else float("nan")}
    allx = [x for p in PHASES for x in per_phase[p]]
    out["all"] = {"n": len(allx), "acpl": statistics.mean(allx) if allx else float("nan"),
                  "err150_per100": 100 * sum(1 for x in allx if x >= 150) / len(allx) if allx else float("nan")}
    return out, per_game_acc


def human_pgn_stats(path, elo, ref, max_positions=1500):
    """Human move agreement inputs and the human error profile / clock data from a PGN."""
    core = J.JB18Core(seed=11)
    core.set_option("Target_ELO", elo)
    core.set_option("Human_Blink_Enabled", "false")
    pos = []
    clocks = []
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        while len(pos) < max_positions:
            game = chess.pgn.read_game(fh)
            if game is None:
                break
            b = game.board()
            prev_clk = {chess.WHITE: None, chess.BLACK: None}
            tc_inc = 0.0
            tc = game.headers.get("TimeControl", "")
            if "+" in tc:
                try:
                    tc_inc = float(tc.split("+")[1])
                except ValueError:
                    pass
            for node in game.mainline():
                mv = node.move
                side = b.turn
                clk = node.clock()
                if clk is not None and prev_clk[side] is not None:
                    spent = prev_clk[side] - clk + tc_inc
                    if spent >= 0:
                        moves = list(b.legal_moves)
                        h = J.norm_entropy(list(J.heuristic_prior(b, moves).values()))
                        clocks.append((spent, h))
                if clk is not None:
                    prev_clk[side] = clk
                if b.ply() >= 8 and len(pos) < max_positions:
                    pos.append((b.copy(stack=8), mv, phase_of(b)))
                b.push(mv)
    agree_jb = agree_q = 0
    drops = {p: [] for p in PHASES}
    for b, mv, ph in pos:
        d = core.think(b, {})
        mode = max(range(len(d.info["pi"])), key=lambda i: d.info["pi"][i]) if d.info["all_hat"] else 0
        jb_top = d.info["all_hat"][mode][0] if d.info["all_hat"] else d.move
        q = J.heuristic_prior(b)
        q_top = max(q, key=q.get)
        agree_jb += jb_top == mv
        agree_q += q_top == mv
        if ref is not None:
            r = {"fen": b.fen(), "move": mv.uci(), "dec": d}
            drops[ph].append(min(1000.0, move_drop(r, ref)))
        else:
            work = b.copy()
            vals = {}
            for m in work.legal_moves:
                work.push(m)
                vals[m] = -J.fallback_value(work)
                work.pop()
            drops[ph].append(min(1000.0, max(vals.values()) - vals.get(mv, max(vals.values()))))
    n = max(1, len(pos))
    prof = {}
    for p in PHASES:
        xs = drops[p]
        prof[p] = {"n": len(xs), "acpl": statistics.mean(xs) if xs else float("nan"),
                   "err150_per100": 100 * sum(1 for x in xs if x >= 150) / len(xs) if xs else float("nan")}
    allx = [x for p in PHASES for x in drops[p]]
    prof["all"] = {"n": len(allx), "acpl": statistics.mean(allx) if allx else float("nan"),
                   "err150_per100": 100 * sum(1 for x in allx if x >= 150) / len(allx) if allx else float("nan")}
    return {"n": len(pos), "agree_jb": agree_jb / n, "agree_q": agree_q / n, "profile": prof, "clocks": clocks}


def pearson(xs, ys):
    if len(xs) < 3:
        return float("nan")
    return float(np.corrcoef(np.array(xs), np.array(ys))[0, 1])


def clock_realism(games):
    lt, cx, recap = [], [], []
    for g, r in jb_moves(games):
        d = r["dec"]
        if r["think"] > 0:
            lt.append(math.log(r["think"]))
            cx.append(d.info.get("H_board", 0.0) + d.info.get("D_novel", 0.0))
            if d.info.get("F_forcing", 0.0) >= 0.99:
                recap.append(r["think"])
    bins = [0, 0.25, 0.5, 1, 2, 5, 1e9]
    hist = [sum(1 for x in recap if bins[i] <= x < bins[i + 1]) for i in range(len(bins) - 1)]
    return {"corr_logT_complexity": pearson(lt, cx), "n": len(lt), "recapture_hist": hist, "bins": bins}


def variety(games, accs):
    contrib_by_game = {t: [] for t in J.ALL_TERMS}
    quiet_rates = []
    openings = []
    for g in games:
        cs = {t: [] for t in J.ALL_TERMS}
        qs = []
        for r in g["records"]:
            if r["color"] != g["jb_color"]:
                continue
            info = r["dec"].info
            for t, v in info.get("contrib", {}).items():
                cs[t].append(v)
            qs.append(1.0 if info.get("quiet") else 0.0)
        for t in J.ALL_TERMS:
            if cs[t]:
                contrib_by_game[t].append(statistics.mean(cs[t]))
        if qs:
            quiet_rates.append(statistics.mean(qs))
        openings.append(" ".join(g["moves"][:6]))
    return {"acc_sd": statistics.pstdev(accs) if len(accs) > 1 else float("nan"),
            "contrib_sd": {t: (statistics.pstdev(v) if len(v) > 1 else float("nan")) for t, v in contrib_by_game.items()},
            "quiet_rate_mean": statistics.mean(quiet_rates) if quiet_rates else float("nan"),
            "quiet_rate_sd": statistics.pstdev(quiet_rates) if len(quiet_rates) > 1 else float("nan"),
            "distinct_openings": len(set(openings)), "games": len(games)}


LABEL = {"conform": "humble"}


def explainability(games):
    ok = tot = 0
    for g, r in jb_moves(games):
        d = r["dec"]
        if d.info.get("forced"):
            continue
        tot += 1
        contrib = d.info["contrib"]
        top = max(contrib, key=lambda k: abs(contrib[k]))
        parts = d.rationale.split(" | ")
        named = parts[1].split()[0] if len(parts) > 1 else ""
        ok += bool(d.rationale) and named == LABEL.get(top, top)
    return {"checked": tot, "pass": ok, "rate": ok / tot if tot else float("nan")}


def structure_class(b):
    pawns = chess.popcount(b.pawns)
    files_open = sum(1 for f in range(8) if not (b.pawns & chess.BB_FILES[f]))
    if pawns >= 12 and files_open <= 1:
        return "closed"
    if files_open >= 3:
        return "open"
    return "semi-open"


def loss_diagnosis(games):
    """For each loss: the JB move with the largest value drop and the terms that voted for it."""
    votes = {t: 0 for t in J.ALL_TERMS}
    by_phase = {p: {t: 0 for t in J.ALL_TERMS} for p in PHASES}
    by_struct = {}
    items = []
    for g in games:
        if g["score"] != 0.0:
            continue
        recs = [r for r in g["records"] if r["color"] == g["jb_color"] and not r["dec"].info.get("forced")]
        if not recs:
            continue
        worst = max(recs, key=lambda r: r.get("drop_cp", r["dec"].info.get("drop", 0.0)))
        info = worst["dec"].info
        chosen = chess.Move.from_uci(worst["move"])
        cands = info.get("all_hat", [])
        others = [c for c in cands if c[0] != chosen]
        voted = []
        mine = next((c for c in cands if c[0] == chosen), None)
        if mine is not None and others:
            for t in J.ALL_TERMS:
                sign = -1.0 if t == "conform" else 1.0
                mean_o = statistics.mean(sign * c[1][t] for c in others)
                if sign * mine[1][t] > mean_o + 1e-9:
                    voted.append(t)
        sc = structure_class(chess.Board(worst["fen"]))
        for t in voted:
            votes[t] += 1
            by_phase[worst["phase"]][t] += 1
            by_struct.setdefault(sc, {}).setdefault(t, 0)
            by_struct[sc][t] += 1
        items.append({"game": g["white"] + " vs " + g["black"], "ply": worst["ply"], "fen": worst["fen"],
                      "move": worst["move"], "drop_cp": worst.get("drop_cp", info.get("drop", 0.0)),
                      "phase": worst["phase"], "structure": sc, "voted": voted,
                      "rationale": worst["dec"].rationale})
    top = max(votes, key=votes.get) if any(votes.values()) else None
    return {"losses": len(items), "votes": votes, "by_phase": by_phase, "by_structure": by_struct,
            "most_frequent_gap_term": top, "items": items}


# ---------------------------------------------------------------------------
# Constrained self-improvement (one NES step)
# ---------------------------------------------------------------------------
def theta_vec(th):
    a = th.get("alpha_gm") or [1 / 3, 1 / 3, 1 / 3]
    return np.array(list(th["gain"]) + [th["lambda"]] + list(a), dtype=float)


def vec_theta(v, version=0):
    a = np.maximum(v[8:11], 1e-3)
    return {"gain": [float(max(0.05, x)) for x in v[:7]], "lambda": float(max(0.05, v[7])),
            "alpha_gm": [float(x) for x in a / a.sum()], "version": version}


def policy_probe(theta, positions, elo, seed):
    """pi over M_safe, quiet-move rate and contribution profile on a fixed position set."""
    pl = JBPlayer(elo, seed, theta=theta, blink=False, drift=0)
    core = pl.core
    pis, quiet, prof = [], [], {t: 0.0 for t in J.ALL_TERMS}
    for i, b in enumerate(positions):
        core.rng = random.Random(seed * 7919 + i)
        core.eta = J.C["mu_focus"]
        d = core.think(b, {}, want_rationale=False)
        pis.append(([c[0].uci() for c in d.info["all_hat"]], d.info["pi"]))
        mode = max(range(len(d.info["pi"])), key=lambda k: d.info["pi"][k])
        mv = d.info["all_hat"][mode][0] if d.info["all_hat"] else d.move
        quiet.append(1.0 if J.is_quiet(b, mv) else 0.0)
        for t, v in d.info.get("contrib", {}).items():
            prof[t] += abs(v)
    s = sum(prof.values()) or 1.0
    return pis, statistics.mean(quiet) if quiet else 0.0, {t: v / s for t, v in prof.items()}


def mean_kl(pa, pb):
    kls = []
    for (ma, a), (mb, b) in zip(pa, pb):
        if ma != mb:
            continue
        kls.append(sum(x * math.log(max(x, 1e-12) / max(y, 1e-12)) for x, y in zip(a, b)))
    return statistics.mean(kls) if kls else 0.0


def fitness(theta, pool, elo, games, seed):
    rng = random.Random(seed)
    jb = JBPlayer(elo, seed, theta=theta, label="cand")
    tot = n = 0
    for opp in pool:
        for res in match(jb, opp, games, rng):
            tot += res["score"]
            n += 1
    return tot / max(1, n)


def nes_step(args, pool, log):
    wpath = os.path.join(HERE, "jb18_weights.json")
    hist = J._load_json("jb18_weights.json") or {"version": 0, "history": []}
    base = J.JB18Core(seed=1).theta
    th0 = {"gain": base["gain"], "lambda": base["lambda"], "alpha_gm": base.get("alpha_gm"),
           "version": base.get("version", 0)}
    v0 = theta_vec(th0)
    rng = np.random.default_rng(args.seed)
    sigma, lr = args.nes_sigma, args.nes_lr
    grads = np.zeros_like(v0)
    fits = []
    for k in range(args.nes_pairs):
        eps = rng.standard_normal(v0.shape)
        fp = fitness(vec_theta(v0 + sigma * eps), pool, args.target_elo, args.nes_games, args.seed + 100 + k)
        fm = fitness(vec_theta(v0 - sigma * eps), pool, args.target_elo, args.nes_games, args.seed + 100 + k)
        grads += (fp - fm) * eps
        fits.append((fp, fm))
    g = grads / (2 * sigma * max(1, args.nes_pairs))
    dv = lr * g
    nrm = float(np.linalg.norm(dv))
    if nrm > args.delta_max:
        dv *= args.delta_max / nrm
    # fixed probe set
    prng = random.Random(args.seed + 999)
    probe = []
    while len(probe) < args.probe_positions:
        b = chess.Board()
        for _ in range(prng.randint(6, 40)):
            ms = list(b.legal_moves)
            if not ms:
                break
            b.push(prng.choice(ms))
        if not b.is_game_over() and len(list(b.legal_moves)) > 1:
            probe.append(b)
    pa, q0, prof0 = policy_probe(th0, probe, args.target_elo, args.seed)
    accepted_dv = None
    kl = style_dev = None
    for _ in range(6):
        th1 = vec_theta(v0 + dv, th0["version"] + 1)
        pb, q1, prof1 = policy_probe(th1, probe, args.target_elo, args.seed)
        kl = mean_kl(pa, pb)
        style_dev = max(abs(q1 - q0), max(abs(prof1[t] - prof0[t]) for t in prof0))
        if kl <= args.kl_max and style_dev <= args.style_band:
            accepted_dv = dv
            break
        dv = dv * 0.5
    decision = {"pair_fitness": fits, "grad_norm": float(np.linalg.norm(g)), "step_norm": float(np.linalg.norm(dv)),
                "kl": kl, "style_dev": style_dev, "margin": args.accept_margin}
    if accepted_dv is None:
        decision["accepted"] = False
        decision["reason"] = "KL/style constraint not met after shrinking"
        log(decision)
        return decision
    th1 = vec_theta(v0 + accepted_dv, th0["version"] + 1)
    f_new = fitness(th1, pool, args.target_elo, args.accept_games, args.seed + 5000)
    f_old = fitness(th0, pool, args.target_elo, args.accept_games, args.seed + 5000)
    decision.update({"fresh_new": f_new, "fresh_old": f_old})
    if f_new >= f_old + args.accept_margin:
        decision["accepted"] = True
        hist.setdefault("history", []).append({"version": th0["version"], "theta": th0,
                                               "time": time.strftime("%Y-%m-%d %H:%M:%S")})
        out = {"version": th1["version"], "theta": th1, "history": hist.get("history", []),
               "last_decision": {k: v for k, v in decision.items() if k != "pair_fitness"}}
        with open(wpath, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)
        decision["written"] = wpath
    else:
        decision["accepted"] = False
        decision["reason"] = "fresh games did not beat the old weights by the stated margin; reverted"
    log(decision)
    return decision


# ---------------------------------------------------------------------------
# Calibration corpus (section 4.0): s_x and latent scales over >= 5000 positions
# ---------------------------------------------------------------------------
def build_corpus(n_positions, seed):
    rng = random.Random(seed)
    boards = []
    elos = [400, 1200, 1987, 2400]
    g = 0
    while len(boards) < n_positions:
        a = JBPlayer(rng.choice(elos), seed + g, blink=True)
        kind = g % 3
        if kind == 0:
            bopp = JBPlayer(rng.choice(elos), seed + g + 50000)
        else:
            bopp = RandomPlayer(seed + g) if kind == 1 else GreedyPlayer(seed + g)
        res = play_game(a, bopp, opening_plies=rng.randint(0, 6), rng=rng, max_plies=160)
        for r in res["records"]:
            boards.append(r["board"])
        g += 1
    return boards[:n_positions]


def study(args):
    """Endless study (D-35): repeated constrained NES steps against a sparring pool. Each accepted step
    is saved to jb18_weights.json (old versions kept in its history); Ctrl+C stops cleanly."""
    pool = [GreedyPlayer(args.seed + 2)]
    if args.reference_engine:
        pool.append(RefPlayer(args.reference_engine, args.reference_elo))
    pool.append(JBPlayer(max(400, args.target_elo - 400), args.seed + 3, label="JB18-sparring"))
    r = 0
    acc = 0
    try:
        while args.study == 0 or r < args.study:
            r += 1
            args.seed += 7
            print("[study] round %d (seed %d) ..." % (r, args.seed), flush=True)
            d = nes_step(args, pool, lambda d_: print("    " + json.dumps(
                {k: v for k, v in d_.items() if k != "pair_fitness"}, default=str), flush=True))
            acc += 1 if d.get("accepted") else 0
            print("[study] %d rounds, %d improvements kept" % (r, acc), flush=True)
    except KeyboardInterrupt:
        print("[study] stopped by user after %d rounds, %d improvements kept" % (r, acc))
    finally:
        for p_ in pool:
            if hasattr(p_, "close"):
                p_.close()


def calibrate(args):
    t0 = time.time()
    print("building corpus of %d positions ..." % args.positions, flush=True)
    boards = build_corpus(args.positions, args.seed)
    # latent scale: mean raw activity per piece type with scale 1
    saved = dict(J.LATENT_SCALE)
    for k in J.LATENT_SCALE:
        J.LATENT_SCALE[k] = 1.0
    sums = {k: [0.0, 0] for k in J.LATENT_SCALE}
    for b in boards:
        for c in (chess.WHITE, chess.BLACK):
            F = J.Feat(b, c)
            for s, t in F.pt.items():
                if F.col[s] == c and t in sums:
                    sums[t][0] += F.latent(s)
                    sums[t][1] += 1
    latent = {}
    for t, (s, n) in sums.items():
        mean = s / max(1, n)
        latent[t] = (J.M_STATIC[t] / mean) if mean > 0 else saved[t]
        J.LATENT_SCALE[t] = latent[t]
    core = J.JB18Core(seed=args.seed)
    core.set_option("Human_Blink_Enabled", "false")
    scale = {}
    for pass_ in range(2):
        vals = {t: [] for t in J.ALL_TERMS}
        for b in boards:
            if len(list(b.legal_moves)) < 2:
                continue
            d = core.think(b, {}, want_rationale=False)
            for c in d.info["all_hat"]:
                for t in J.ALL_TERMS:
                    vals[t].append(c[3][t])
        for t in J.ALL_TERMS:
            xs = [x for x in vals[t] if x == x]
            nz = [x for x in xs if x != 0]
            if len(nz) < 0.5 * len(xs) and len(nz) > 30:
                xs = nz  # sparse term: std over active rows so it does not saturate (deviation D-09)
            sd = statistics.pstdev(xs) if len(xs) > 1 else 1.0
            scale[t] = sd if sd > 1e-6 else J.SCALE[t]
            J.SCALE[t] = scale[t]
        print("pass %d done (%d candidate rows)" % (pass_ + 1, len(vals["ctrl"])), flush=True)
    cal = J._load_json("jb18_calibration.json") or {}
    cal.update({"scale": {k: round(v, 4) for k, v in scale.items()},
                "latent_scale": {str(k): round(v, 4) for k, v in latent.items()},
                "corpus_positions": len(boards), "seed": args.seed,
                "generated": time.strftime("%Y-%m-%d %H:%M:%S")})
    with open(os.path.join(HERE, "jb18_calibration.json"), "w", encoding="utf-8") as fh:
        json.dump(cal, fh, indent=2)
    print("SCALE =", {k: round(v, 4) for k, v in scale.items()})
    print("LATENT_SCALE =", {J.chess.piece_symbol(k).upper(): round(v, 4) for k, v in latent.items()})
    print("wrote jb18_calibration.json in %.0fs" % (time.time() - t0))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def fmt(x, nd=1):
    return "n/a" if x != x else ("%.*f" % (nd, x))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", type=int, default=40)
    ap.add_argument("--target-elo", type=int, default=1987)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--reference-engine", default=None)
    ap.add_argument("--reference-elo", type=int, default=1500)
    ap.add_argument("--human-pgn", default=None)
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--study", type=int, default=None, metavar="ROUNDS",
                    help="keep studying: repeat constrained NES steps (0 = until Ctrl+C)")
    ap.add_argument("--positions", type=int, default=6000)
    ap.add_argument("--no-evolve", action="store_true")
    ap.add_argument("--nes-pairs", type=int, default=4)
    ap.add_argument("--nes-games", type=int, default=4)
    ap.add_argument("--nes-sigma", type=float, default=0.10)
    ap.add_argument("--nes-lr", type=float, default=0.5)
    ap.add_argument("--delta-max", type=float, default=0.15)
    ap.add_argument("--kl-max", type=float, default=0.05)
    ap.add_argument("--style-band", type=float, default=0.10)
    ap.add_argument("--probe-positions", type=int, default=60)
    ap.add_argument("--accept-games", type=int, default=12)
    ap.add_argument("--accept-margin", type=float, default=0.05)
    ap.add_argument("--out", default=os.path.join(HERE, "jb18_gap_report.json"))
    args = ap.parse_args()
    if args.calibrate:
        calibrate(args)
        return
    if args.study is not None:
        study(args)
        return
    t0 = time.time()
    rng = random.Random(args.seed)
    ref = None
    refp = None
    if args.reference_engine:
        refp = RefPlayer(args.reference_engine, args.reference_elo)
        ref = chess.engine.SimpleEngine.popen_uci(args.reference_engine)
    jb = JBPlayer(args.target_elo, args.seed)
    others = sorted({e for e in (1200, 2400) if e != args.target_elo})
    pool = [RandomPlayer(args.seed + 1), GreedyPlayer(args.seed + 2)] + \
        [JBPlayer(e, args.seed + 3 + i, label="JB18@%d" % e) for i, e in enumerate(others)]
    if refp:
        pool.append(refp)
    per = max(2, args.games // len(pool))
    games = []
    table = []
    for opp in pool:
        rs = match(jb, opp, per, rng)
        games += rs
        sc = [r["score"] for r in rs]
        table.append((opp.name, len(sc), sum(sc) / len(sc), statistics.pvariance(sc) if len(sc) > 1 else 0.25,
                      sum(1 for r in rs if r["flagged"] == r["jb_color"])))
    print("=" * 78)
    print("JerichBrylle 18 scorecard | Target_ELO %d | mode %s | seed %d | %d games"
          % (args.target_elo, jb.core.mode(), args.seed, len(games)))
    print("=" * 78)
    print("[1] Strength (MEASURED match scores)")
    for nm, n, s, var, fl in table:
        line = "    vs %-12s n=%-3d score %.3f  losses on time %d" % (nm, n, s, fl)
        if nm.startswith("ref@"):
            d, lo, hi = elo_from_score(s, n, var)
            line += "  -> Elo %.0f [95%% %.0f, %.0f] (MEASURED vs %s)" % (refp.elo + d, refp.elo + lo,
                                                                         refp.elo + hi, nm)
        print(line)
    if not refp:
        print("    absolute Elo UNMEASURED (no reference engine); ordering only:")
        for nm, n, s, var, fl in sorted(table, key=lambda x: -x[2]):
            print("      JB18@%d %s %s (%.3f)" % (args.target_elo, ">" if s > 0.5 else ("=" if s == 0.5 else "<"), nm, s))
    hs = human_pgn_stats(args.human_pgn, args.target_elo, ref) if args.human_pgn else None
    print("[2] Human move agreement")
    if hs:
        print("    positions %d | JB18 top-1 %.3f | raw q_human top-1 %.3f (MEASURED)" % (hs["n"], hs["agree_jb"], hs["agree_q"]))
    else:
        print("    not measured (no --human-pgn)")
    prof, accs = error_profile(games, ref)
    tag = "MEASURED with reference engine" if ref else "APPROXIMATE (JB-18 gate value)"
    print("[3] Error profile (%s)" % tag)
    for p in PHASES + ("all",):
        x = prof[p]
        hp = hs["profile"][p] if hs else None
        print("    %-10s n=%-4d ACPL %6s  err>=150/100 %5s%s" % (
            p, x["n"], fmt(x["acpl"]), fmt(x["err150_per100"]),
            ("   | human ACPL %s err/100 %s" % (fmt(hp["acpl"]), fmt(hp["err150_per100"]))) if hp else ""))
    cr = clock_realism(games)
    print("[4] Clock realism (MEASURED on virtual clock)")
    print("    corr(log T, complexity) = %s over %d moves" % (fmt(cr["corr_logT_complexity"], 3), cr["n"]))
    print("    recapture latency histogram %s for bins %s s" % (cr["recapture_hist"], cr["bins"][:-1]))
    if hs and hs["clocks"]:
        xs = [math.log(max(0.05, c[0])) for c in hs["clocks"]]
        ys = [c[1] for c in hs["clocks"]]
        print("    human PGN: corr(log T, H_board) = %s over %d moves" % (fmt(pearson(xs, ys), 3), len(xs)))
    v = variety(games, accs)
    print("[5] Variety and phase profile (MEASURED)")
    print("    accuracy sd between games %s | quiet-move rate %s (sd %s) | distinct openings %d/%d"
          % (fmt(v["acc_sd"]), fmt(v["quiet_rate_mean"], 3), fmt(v["quiet_rate_sd"], 3), v["distinct_openings"], v["games"]))
    print("    term contribution sd across games: " + ", ".join("%s %s" % (t, fmt(s, 4)) for t, s in v["contrib_sd"].items()))
    ex = explainability(games)
    print("[6] Explainability: %d/%d rationale lines name the true top term (%s)" % (ex["pass"], ex["checked"], fmt(ex["rate"], 3)))
    ld = loss_diagnosis(games)
    print("[+] Loss diagnosis: %d losses | most frequent gap term: %s" % (ld["losses"], ld["most_frequent_gap_term"]))
    print("    votes " + ", ".join("%s %d" % kv for kv in ld["votes"].items()))
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"target_elo": args.target_elo, "seed": args.seed, "scorecard": {
            "strength": [{"opp": t[0], "n": t[1], "score": t[2], "time_losses": t[4]} for t in table],
            "error_profile": prof, "clock": cr, "variety": v, "explainability": ex,
            "human": {k: hs[k] for k in ("n", "agree_jb", "agree_q", "profile")} if hs else None},
            "gap_report": ld}, fh, indent=2, default=str)
    print("    gap report written to %s" % args.out)
    if not args.no_evolve:
        print("[NES] one constrained update step ...")
        evo_pool = [p for p in pool if not p.name.startswith("JB18@")][:3]
        nes_step(args, evo_pool, lambda d: print("    " + json.dumps({k: v for k, v in d.items() if k != "pair_fitness"}, default=str)))
    if refp:
        refp.close()
    if ref:
        ref.quit()
    print("done in %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
