#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Acceptance tests for JerichBrylle 18 (section 7). Run: python test_jb18.py [--quick]"""
from __future__ import annotations

import math
import os
import random
import statistics
import subprocess
import sys
import tempfile
import time

import chess
import chess.engine

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import jerichbrylle18 as J  # noqa: E402

ENGINE = [sys.executable, os.path.join(HERE, "jerichbrylle18.py")]
RESULTS = []


def mk(seed=0, calc=False):
    """Core for the zero-tree pipeline tests (calculation off unless asked)."""
    c = J.JB18Core(seed=seed)
    c.set_option("Strength_Preset", "Custom")  # zero-tree tests use the Target_ELO dial (1987)
    c.set_option("Human_Calculation", "true" if calc else "false")
    return c


def report(name, ok, detail):
    RESULTS.append((name, ok, detail))
    print("[%s] %s: %s" % ("PASS" if ok else "FAIL", name, detail), flush=True)


# ---------------------------------------------------------------------------
# Trait positions (section 3): (term, high (fen, move), low (fen, move), meaning)
# ---------------------------------------------------------------------------
TRAITS = [
    ("ctrl", ("2r3k1/pp3ppp/8/3n4/8/2N1B3/PP2RPPP/4R1K1 w - - 0 1", "g2g3"), "MIRROR",
     "connected rooks + defended minors vs loose knight / reverse"),
    ("thrift", ("r1b2rk1/pp3ppp/3N4/2p1P3/8/8/PP3PPP/R4RK1 w - - 0 1", "a2a3"),
     ("rnbqkbnr/pppppppp/8/8/8/PPPPPPPP/8/RNBQKBNR w KQkq - 0 1", "h3h4"),
     "knight on an unchallengeable d6 outpost vs pieces buried behind their pawns"),
    ("psych", ("r1bqkb1r/p1p2p1p/n2pp3/1p4p1/6P1/2P1PN1P/PPP2PB1/R1BQK1R1 w Qkq - 0 9", "f3d4"),
     ("2R5/p3r2k/p7/2P2P2/2K5/N5P1/PR2B3/2B5 b - - 4 33", "a6a5"),
     "quiet Nd4 unmasks Bg2 on a8: most natural replies drop the rook vs a dead endgame"),
    ("skate", ("r1bq1rk1/pp2bppp/2n1pn2/3p4/3P4/2NBPN2/PP3PPP/R2QK2R w KQ - 0 1", "f3e5"),
     ("r1bq1rk1/pp2bppp/2n1pn2/3p4/3P4/2NBPN2/PP3PPP/R2QK2R w KQ - 0 1", "d3f1"),
     "multi-purpose forward Ne5 vs unforced retreat Bf1"),
    ("hack", ("rn1q1rk1/pb3p1p/1p2p1p1/2pp4/3P4/2PBPN2/PP1N1PPP/R2QK2R w KQ - 0 1", "h2h4"),
     ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", "g1f3"),
     "dark-square holes f6/h6 around a king without its dark bishop vs intact start position"),
    ("faith", ("r1bq1rk1/pp2bppp/2n1pn2/3p4/3P4/3BPN2/PP3PPP/R1BQ1RK1 w - - 0 1", "d1c2"),
     ("r1bq1rk1/pp2bppp/4pn2/3p4/3P4/2NBPN2/PP3PPP/R1BQ1RK1 w - - 0 1", "d1c2"),
     "a knight down, Qc2 keeps queens and aims at h7 vs the same move when ahead (inactive)"),
    ("pioneer", ("r4rk1/pp2qppp/2n1pn2/8/3P4/2N2N2/PP2QPPP/R4RK1 w - - 0 1", "f1c1"),
     ("r4rk1/pp2qppp/2n1pn2/8/3P4/2N2N2/PP2QPPP/R4RK1 w - - 0 1", "h2h3"),
     "Rc1 seizes the open c-file Black was about to take vs a waiting move"),
    ("conform", ("r1bqkb1r/pppp1ppp/2n2n2/4p3/4P3/2N2N2/PPPP1PPP/R1BQKB1R w KQkq - 4 4", "f1b5"),
     ("r1bqkb1r/p1p2p1p/n2pp3/1p4p1/6P1/2P1PN1P/PPP2PB1/R1BQK1R1 w Qkq - 0 9", "f3d4"),
     "symmetrical Four Knights Bb5 (cliche, penalised) vs quiet move with lethal depth (bonus)"),
]


def mirror_low(fen, move_uci):
    """Colour-mirrored position with the *weak* side to move (used for the ctrl low case)."""
    b = chess.Board(fen).mirror()
    b.turn = chess.WHITE
    b.castling_rights = 0
    b.ep_square = None
    mv = next(m for m in b.legal_moves if b.piece_type_at(m.from_square) == chess.PAWN and not b.is_capture(m))
    return b.fen(), mv.uci()


def test_traits():
    core = mk(seed=1)
    allok = True
    lines = []
    for term, hi, lo, meaning in TRAITS:
        if lo == "MIRROR":
            lo = mirror_low(*hi)
        vh = core.probe(chess.Board(hi[0]), chess.Move.from_uci(hi[1]))["hat"][term]
        vl = core.probe(chess.Board(lo[0]), chess.Move.from_uci(lo[1]))["hat"][term]
        ok = vh > vl
        allok &= ok
        lines.append("%s hi %+.3f > lo %+.3f %s" % (term, vh, vl, "ok" if ok else "FAIL"))
    # mop-up (section 4.4 J) and the GM simplex row
    e_edge = J.term_mopup(chess.Board("k7/8/1K6/8/8/8/8/2Q5 b - - 0 1"), chess.WHITE, 9.0)
    e_center = J.term_mopup(chess.Board("8/8/8/3k4/8/8/8/K1Q5 b - - 0 1"), chess.WHITE, 9.0)
    ok = e_edge > e_center and e_edge <= 0.5
    allok &= ok
    lines.append("mopup edge %.3f > centre %.3f (<=0.5) %s" % (e_edge, e_center, "ok" if ok else "FAIL"))
    c0 = mk(seed=3)
    c0.set_option("Session_Mood_Drift", 0)
    c1 = mk(seed=3)
    w_fixed = list(c0.w)
    c1.new_game()
    moods = [tuple(round(x, 3) for x in c1.alpha)]
    c1.new_game()
    moods.append(tuple(round(x, 3) for x in c1.alpha))
    ok = abs(sum(c1.alpha) - 1) < 1e-9 and moods[0] != moods[1] and abs(c0.alpha[0] - c0.alpha_gm()[0]) < 1e-9
    allok &= ok
    lines.append("simplex sums to 1, drift redraws mood %s, drift 0 fixed %s %s" %
                 (moods, [round(x, 3) for x in w_fixed[:3]], "ok" if ok else "FAIL"))
    report("6 Trait tests", allok, "; ".join(lines))


def test_sign():
    core = mk(seed=1)
    core.set_option("Human_Blink_Enabled", "false")
    ok = True
    det = []
    for fen, want in (("4k3/8/8/3q4/8/8/3R4/4K3 w - - 0 1", "d2d5"), ("4k3/3r4/8/8/3Q4/8/8/4K3 b - - 0 1", "d7d4")):
        b = chess.Board(fen)
        vals = core._values_fallback(b.copy(), list(b.legal_moves), False)
        top = max(zip(vals, b.legal_moves), key=lambda x: x[0])[1].uci()
        det.append("%s top=%s" % ("white" if b.turn else "black", top))
        ok &= top == want
    report("4 Sign and perspective", ok, ", ".join(det))


def test_bounds(n=1000):
    core = mk(seed=9)
    rng = random.Random(9)
    bad = 0
    rows = 0
    pos = 0
    while pos < n:
        b = chess.Board()
        for _ in range(rng.randint(0, 80)):
            ms = list(b.legal_moves)
            if not ms:
                break
            b.push(rng.choice(ms))
        if b.is_game_over() or len(list(b.legal_moves)) < 2:
            continue
        d = core.think(b, {}, want_rationale=False)
        pos += 1
        for c in d.info["all_hat"]:
            for t, v in c[1].items():
                rows += 1
                if not (v == v) or v < -1 or v > 1:
                    bad += 1
            if not math.isfinite(c[2]):
                bad += 1
    report("5 Bounds", bad == 0, "%d positions, %d term values, %d out of [-1,1] or NaN" % (pos, rows, bad))


def test_budget_speed_blink():
    times = []
    over = 0
    moves = 0
    for seed in (1, 2):
        core = mk(seed=seed)
        b = chess.Board()
        while not b.is_game_over(claim_draw=True) and b.ply() < 200:
            d = core.think(b, {}, want_rationale=False)
            times.append(d.compute)
            moves += 1
            if d.evals > d.info["budget"]:
                over += 1
            b.push(d.move)
    report("3 Zero-tree budget", over == 0, "%d moves, max(evals - budget) never positive (violations %d)" % (moves, over))
    times.sort()
    report("10 Speed (fallback)", statistics.median(times) < 0.300,
           "median %.1f ms, p95 %.1f ms, worst %.1f ms over %d moves (MEASURED)" % (
               1000 * statistics.median(times), 1000 * times[int(0.95 * len(times))], 1000 * times[-1], len(times)))
    # blink
    rng = random.Random(5)
    adm = viol = 0
    for blink in (True, False):
        core = mk(seed=17)
        core.set_option("Target_ELO", 400)
        core.set_option("Human_Blink_Enabled", "true" if blink else "false")
        cnt = 0
        for i in range(400):
            b = chess.Board()
            for _ in range(rng.randint(4, 50)):
                ms = list(b.legal_moves)
                if not ms:
                    break
                b.push(rng.choice(ms))
            if b.is_game_over():
                continue
            d = core.think(b, {}, want_rationale=False)
            if d.info.get("blink"):
                cnt += 1
                lo, hi = d.info["blink_window"]
                for dr, q in zip(d.info["blink_drops"], d.info["blink_q"]):
                    if not (lo < dr <= hi) or q < J.C["blink_q_floor"]:
                        viol += 1
        if blink:
            adm = cnt
        else:
            off = cnt
    report("7 Blink behaviour", viol == 0 and adm > 0 and off == 0,
           "blink on: %d moves with admitted oversights, %d window/floor violations; blink off: %d" % (adm, viol, off))


def uci_engine(extra_env=None, cmd=None):
    env = dict(os.environ)
    if extra_env:
        env.update(extra_env)
    return chess.engine.SimpleEngine.popen_uci(cmd or ENGINE, env=env)


def test_protocol():
    ok = True
    det = []
    eng = uci_engine()
    eng.configure({"Human_Clock_Enabled": False, "Seed": 3, "Learning": False})
    b = chess.Board()
    while not b.is_game_over(claim_draw=True) and b.ply() < 300:
        r = eng.play(b, chess.engine.Limit(time=1.0))
        if r.move not in b.legal_moves:
            ok = False
            det.append("illegal %s" % r.move)
            break
        b.push(r.move)
    det.append("self-play game %d plies, result %s" % (b.ply(), b.result(claim_draw=True)))
    special = {
        "promotion": "8/P6k/8/8/8/8/8/K7 w - - 0 1",
        "en passant": "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2",
        "castling": "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1",
        "single legal move": "8/8/8/8/8/6k1/8/6rK w - - 0 1",
        "black promotion": "k7/8/8/8/8/8/p6K/8 b - - 0 1",
    }
    for name, fen in special.items():
        bb = chess.Board(fen)
        r = eng.play(bb, chess.engine.Limit(time=1.0))
        legal = r.move in bb.legal_moves
        ok &= legal
        det.append("%s %s %s" % (name, bb.san(r.move) if legal else r.move, "legal" if legal else "ILLEGAL"))
    # ep and castling actually produced via forced positions
    bb = chess.Board("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2")
    ep_ok = any(bb.is_en_passant(m) for m in bb.legal_moves)
    det.append("ep generated by python-chess %s" % ep_ok)
    eng.quit()
    report("1 Protocol", ok, "; ".join(det))


def test_no_deps():
    wrapper = os.path.join(tempfile.mkdtemp(), "jb_noort.py")
    with open(wrapper, "w") as fh:
        fh.write("import sys, runpy\nsys.modules['onnxruntime'] = None\nsys.path.insert(0, %r)\n"
                 "runpy.run_path(%r, run_name='__main__')\n" % (HERE, os.path.join(HERE, "jerichbrylle18.py")))
    p = subprocess.Popen([sys.executable, wrapper], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    out, _ = p.communicate("uci\nisready\nposition startpos moves e2e4\ngo movetime 300\n", timeout=30)
    time.sleep(0)
    ok = "uciok" in out and "readyok" in out and "bestmove" in out and "mode fallback" in out
    line = [l for l in out.splitlines() if l.startswith("info string JerichBrylle")]
    report("2 No dependencies", ok, "onnxruntime blocked; %s; %s" % (line[0] if line else "?",
                                                                   [l for l in out.splitlines() if l.startswith("bestmove")]))


def test_determinism():
    games = []
    for _ in range(2):
        eng = uci_engine()
        # depth-bound dial: at Max the calculation stops on the clock, so games are not repeatable
        eng.configure({"Seed": 42, "Human_Clock_Enabled": False, "Learning": False, "Strength_Preset": "Custom"})
        b = chess.Board()
        while not b.is_game_over(claim_draw=True) and b.ply() < 120:
            b.push(eng.play(b, chess.engine.Limit(depth=1), game=1).move)
        eng.quit()
        games.append([m.uci() for m in b.move_stack])
    report("8 Determinism", games[0] == games[1], "two fresh processes, Seed 42: %d plies each, identical=%s" %
           (len(games[0]), games[0] == games[1]))


def test_clock(quick=False):
    """Simulated 1+0 game on the engine's own clock: JB vs JB in two processes, real time."""
    engs = [uci_engine(), uci_engine()]
    for e in engs:
        e.configure({"Seed": 7, "Learning": False})
    b = chess.Board()
    clocks = [60.0, 60.0]
    viol = []
    worst_ratio = 0.0
    max_plies = 60 if quick else 400
    while not b.is_game_over(claim_draw=True) and b.ply() < max_plies:
        side = 0 if b.turn == chess.WHITE else 1
        t0 = time.perf_counter()
        r = engs[side].play(b, chess.engine.Limit(white_clock=clocks[0], black_clock=clocks[1],
                                                  white_inc=0, black_inc=0))
        el = time.perf_counter() - t0
        T = clocks[side]
        cap = min(0.2 * T, T - max(0.1, 0.05 * T))
        worst_ratio = max(worst_ratio, el / max(cap, 1e-6))
        if el > cap + 0.08:  # 80 ms transport tolerance (process pipes)
            viol.append((b.ply(), round(el, 3), round(cap, 3)))
        clocks[side] -= el
        if clocks[side] <= 0:
            viol.append(("flag", b.ply()))
            break
        b.push(r.move)
    for e in engs:
        e.quit()
    # stop during pacing
    p = subprocess.Popen(ENGINE, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    p.stdin.write("uci\nsetoption name Seed value 5\nsetoption name Learning value false\nisready\n")
    p.stdin.flush()
    while "readyok" not in p.stdout.readline():
        pass
    p.stdin.write("position fen r2q1rk1/pp2bppp/2n1pn2/3p4/3P4/2NBPN2/PP3PPP/R2Q1RK1 w - - 0 10\n"
                  "go wtime 900000 btime 900000\n")
    p.stdin.flush()
    time.sleep(0.4)
    p.stdin.write("isready\n")
    p.stdin.flush()
    t_ready = time.perf_counter()
    got_ready = None
    line = ""
    while True:
        line = p.stdout.readline()
        if "readyok" in line:
            got_ready = time.perf_counter() - t_ready
            break
        if line.startswith("bestmove"):
            break
    t0 = time.perf_counter()
    p.stdin.write("stop\n")
    p.stdin.flush()
    while not line.startswith("bestmove"):
        line = p.stdout.readline()
    lat = time.perf_counter() - t0
    p.stdin.write("quit\n")
    p.stdin.flush()
    p.wait(timeout=5)
    ok = not viol and lat < 0.5 and got_ready is not None
    report("9 Clock safety", ok, "1+0 game %d plies, final clocks %.1fs/%.1fs, worst elapsed/cap %.2f, violations %s; "
           "isready while thinking answered in %s s; stop->bestmove %.3f s (%s)" % (
               b.ply(), clocks[0], clocks[1], worst_ratio, viol or "none",
               "%.3f" % got_ready if got_ready is not None else "n/a", lat, line.strip()))


def test_onnx_contract():
    """Bonus: Lc0 contract on a synthetic ONNX model (random weights) - shapes, mapping, legal play."""
    try:
        import onnx
        from onnx import helper, TensorProto, numpy_helper
        import numpy as np
        import onnxruntime  # noqa: F401  (presence check)
    except Exception as e:
        report("B ONNX contract", True, "skipped (onnx/onnxruntime not installed here: %s)" % e)
        return
    rng = np.random.default_rng(0)
    Wp = numpy_helper.from_array(rng.standard_normal((112 * 64, 1858)).astype(np.float32) * 0.01, "Wp")
    Wv = numpy_helper.from_array(rng.standard_normal((112 * 64, 3)).astype(np.float32) * 0.01, "Wv")
    shp = numpy_helper.from_array(np.array([-1, 112 * 64], dtype=np.int64), "shp")
    nodes = [helper.make_node("Reshape", ["/input/planes", "shp"], ["flat"]),
             helper.make_node("MatMul", ["flat", "Wp"], ["/output/policy"]),
             helper.make_node("MatMul", ["flat", "Wv"], ["wl"]),
             helper.make_node("Softmax", ["wl"], ["/output/wdl"], axis=1)]
    g = helper.make_graph(nodes, "lc0like",
                          [helper.make_tensor_value_info("/input/planes", TensorProto.FLOAT, ["N", 112, 8, 8])],
                          [helper.make_tensor_value_info("/output/policy", TensorProto.FLOAT, ["N", 1858]),
                           helper.make_tensor_value_info("/output/wdl", TensorProto.FLOAT, ["N", 3])],
                          [Wp, Wv, shp])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    path = os.path.join(tempfile.mkdtemp(), "lc0like.onnx")
    onnx.save(m, path)
    core = mk(seed=4)
    core.set_option("ONNX_Model_Path", path)
    core.ensure_models()
    det = [core.net_status]
    ok = core.net is not None
    # policy mapping covers every legal move uniquely in many positions, both colours
    rng2 = random.Random(1)
    miss = 0
    for _ in range(200):
        b = chess.Board()
        for _ in range(rng2.randint(0, 60)):
            ms = list(b.legal_moves)
            if not ms:
                break
            b.push(rng2.choice(ms))
        idx = [J.lc0_index(b, mv) for mv in b.legal_moves]
        if None in idx or len(set(idx)) != len(idx):
            miss += 1
    det.append("policy map: 1858 entries, %d/200 positions with an unmapped or colliding legal move" % miss)
    ok &= miss == 0
    b = chess.Board()
    legal = True
    budget_ok = True
    for _ in range(30):
        if b.is_game_over():
            break
        d = core.think(b, {})
        legal &= d.move in b.legal_moves
        budget_ok &= d.evals <= d.info["budget"]
        b.push(d.move)
    det.append("30 plies in network mode legal=%s budget=%s" % (legal, budget_ok))
    ok &= legal and budget_ok
    bad = os.path.join(tempfile.mkdtemp(), "bad.onnx")
    g2 = helper.make_graph([helper.make_node("Identity", ["x"], ["y"])], "bad",
                           [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N", 10])],
                           [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["N", 10])])
    mb = helper.make_model(g2, opset_imports=[helper.make_opsetid("", 13)])
    mb.ir_version = 8
    onnx.save(mb, bad)
    c2 = mk(seed=4)
    c2.set_option("ONNX_Model_Path", bad)
    c2.ensure_models()
    declined = c2.net is None and "declined" in c2.net_status
    det.append("mismatched model declined: %s (%s)" % (declined, c2.net_status))
    ok &= declined
    report("B ONNX contract", ok, "; ".join(det))


def test_calc():
    """D-31 human calculation: sees 2-move tactics the zero-tree gate cannot, and obeys time."""
    cases = [
        # mate in 2 (back-rank): 1.Re8+ Rxe8 2.Rxe8#
        ("r5k1/5ppp/8/8/8/8/4RPPP/4R1K1 w - - 0 1", ("e2e8",)),
        # knight fork wins the queen: 1.Nc7+
        ("r3k3/1p3ppp/8/1q1N4/8/7P/5PP1/6K1 w - - 0 1", ("d5c7", "d5f6")),
    ]
    ok_all, notes = True, []
    for fen, good in cases:
        b = chess.Board(fen)
        hits = 0
        for seed in range(3):
            c = mk(seed=seed + 1, calc=True)
            d = c.think(b, {"mode": "movetime", "movetime": 3.0}, want_rationale=False)
            hits += d.move.uci() in good
        notes.append("%s %d/3" % (b.san(chess.Move.from_uci(good[0])), hits))
        ok_all &= hits >= 2
    # time obeyed: busy middlegame, 0.5 s budget
    b = chess.Board("r2q1rk1/pp2bppp/2n1pn2/3p4/3P4/2NBPN2/PP3PPP/R2Q1RK1 w - - 0 10")
    c = mk(seed=5, calc=True)
    t = time.perf_counter()
    d = c.think(b, {"mode": "movetime", "movetime": 0.5}, want_rationale=False)
    el = time.perf_counter() - t
    ok_all &= el < 0.8 and d.calc_depth >= 1
    notes.append("0.5 s budget used %.2f s, depth %d, %d nodes" % (el, d.calc_depth, d.calc_nodes))
    report("12 Human calculation (D-31)", ok_all, "; ".join(notes))


def test_openings_learning():
    """D-32..D-35: knows the openings but walks his own way; learns from games; presets."""
    import tempfile
    import jb18_book as BK
    notes, ok = [], True
    known = left = book_moves = 0
    names = set()
    for seed in range(1, 11):
        c = mk(seed=seed, calc=True)
        c.set_option("Learning", "false")
        c.set_option("Jerich_Gambit", "false")  # this test is about the general opening knowledge
        b = chess.Board()
        for _ in range(12):
            d = c.think(b, {"mode": "movetime", "movetime": 0.3})
            if d.info.get("book_move"):
                book_moves += 1
                names.add((c.book.name_of(b) or ["", ""])[1].split(":")[0])
                assert c.book.moves(b).get(d.move.uci()) is not None or \
                    d.move.uci() in c.master_book.get(b.epd(), {})
            if d.info.get("left_theory"):
                left += 1
            b.push(d.move)
        known += c.book.lines
    ok &= book_moves > 20 and left >= 1 and known // 10 == 3865  # master book (D-48) keeps him in theory longer
    notes.append("3865 lines known; 120 opening moves: %d theory, %d deliberate exits; openings seen: %d"
                 % (book_moves, left, len(names)))
    # learning: a collapsed evaluation becomes a lesson that is recalled next time
    tmp = os.path.join(tempfile.mkdtemp(), "mem.json")
    mem = BK.Memory(tmp)
    b = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")
    bad = chess.Move.from_uci("f3g5")
    mem.record(b, bad, 40, False)
    mem.record(chess.Board(), chess.Move.from_uci("e2e4"), -500, False)
    mem.finish(chess.Board(), chess.WHITE)
    c = mk(seed=3, calc=True)
    c.memory = BK.Memory(tmp)
    d = c.think(b, {"mode": "movetime", "movetime": 0.5})
    pen = BK.Memory(tmp).lesson_penalty(b, "f3g5")
    ok &= pen > 0 and "Ng5" in (d.info.get("lessons") or {}) and BK.Memory(tmp).data["games"] == 1
    notes.append("lesson stored (penalty %d cp) and recalled: %s" % (pen, d.info.get("lessons")))
    c.set_option("Strength_Preset", "800")
    e1 = c.opts["Target_ELO"]
    c.set_option("Strength_Preset", "Max")
    e2 = c.opts["Target_ELO"]
    ok &= e1 == 1200 and e2 == 2800
    notes.append("presets 800->dial %d, Max->dial %d" % (e1, e2))
    report("13 Openings, learning, presets (D-32..35)", ok, "; ".join(notes))


def test_signature():
    """D-38: the Jerich Gambit is prepared, conflict-free and actually played."""
    import jb18_book as BK
    sig, conflicts = BK.build_signature()
    hits = []
    for line, want in (("e4 e5 Nf3 Nc6 Bc4 Bc5", "b2b4"), ("d4 Nf6 c4 c5 d5", "b7b5"),
                       ("e4 c5", "d2d4"), ("e4 e5 Nf3 Nc6 Bc4 Nf6 Ng5 d5 exd5", "c6a5")):
        b = chess.Board()
        for san in line.split():
            b.push_san(san)
        n = 0
        for seed in range(1, 6):
            c = mk(seed=seed, calc=True)
            c.set_option("Strength_Preset", "Max")
            c.set_option("Learning", "false")
            c.jerich_today = True  # a Jerich Gambit day
            d = c.think(b, {"mode": "movetime", "movetime": 0.5})
            n += d.move.uci() == want and "Jerich Gambit" in d.rationale
        hits.append(n)
    days = 0
    for seed in range(1, 41):
        days += J.JB18Core(seed=seed).jerich_today
    ok = len(sig) == 143 and not conflicts and min(hits) >= 4 and 20 <= days <= 38
    report("14 Jerich Gambit (D-38)", ok, "%d prepared positions, conflicts %s; played 4.b4 %d/5, 3...b5 %d/5, "
           "2.d4 %d/5, 5...Na5 %d/5; Jerich days %d/40 games" % (len(sig), conflicts or "none", *hits, days))


def test_fast_core():
    """D-41: the compiled core agrees with the Python rules and evaluation, and is much faster."""
    import jb18_calc as CC
    path = CC.core_path()
    if not path:
        report("15 Fast core (D-41)", False, "no core binary for this platform in core/")
        return
    p = subprocess.Popen([path], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)

    def ask(x):
        p.stdin.write(x + "\n")
        p.stdin.flush()
        return p.stdout.readline().strip()

    def perft_py(b, d):
        if d == 0:
            return 1
        n = 0
        for m in b.legal_moves:
            b.push(m)
            n += perft_py(b, d - 1)
            b.pop()
        return n
    rng = random.Random(12)
    bad_perft = bad_eval = n = 0
    ask("extra off")  # compare the shared PeSTO judgment; the tuned extra terms live only in the core
    for _ in range(200):
        b = chess.Board()
        for _ in range(rng.randint(0, 120)):
            ms = list(b.legal_moves)
            if not ms:
                break
            b.push(rng.choice(ms))
        if b.is_game_over():
            continue
        n += 1
        if int(ask("perft 2 fen " + b.fen()).split()[1]) != perft_py(b, 2):
            bad_perft += 1
        if int(ask("eval fen " + b.fen()).split()[1]) != CC.evaluate(b):
            bad_eval += 1
    ask("extra on")
    kiwi = int(ask("perft 3 fen r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1").split()[1])
    t = time.perf_counter()
    r = ask("score 40 64 1000 fen r2q1rk1/pp2bppp/2n1pn2/3p4/3P4/2NBPN2/PP3PPP/R2Q1RK1 w - - 0 10").split()
    el = time.perf_counter() - t
    nps = int(r[2]) / el
    p.stdin.write("quit\n")
    p.stdin.flush()
    ok = bad_perft == 0 and bad_eval == 0 and kiwi == 97862 and nps > 500000
    report("15 Fast core (D-41)", ok, "%s: %d random positions, perft mismatches %d, eval mismatches %d, kiwipete perft3 %d; "
           "1 s middlegame: depth %s, %.1fM positions/s" % (os.path.basename(path), n, bad_perft, bad_eval, kiwi, r[1], nps / 1e6))


def test_brain():
    """D-46: feelings react and fade with faith, a plan is held, the opponent is read, tiers differ."""
    import jb18_brain as BR
    br = BR.Brain(random.Random(1))
    b = chess.Board("r1bq1rk1/pp2bppp/2n1pn2/3p4/3P4/2NBPN2/PP3PPP/R2Q1RK1 w - - 0 10")
    br.feel(b, chess.WHITE, 30)
    br.feel(b, chess.WHITE, -320)   # he just realised he blundered
    f1 = br.frustration
    for _ in range(4):
        br.feel(b, chess.WHITE, -320)
    f5 = br.frustration
    plans = []
    c = mk(seed=4, calc=True)
    c.set_option("Strength_Preset", "Master")
    c.set_option("Learning", "false")
    g = chess.Board()
    for _ in range(40):
        if g.is_game_over():
            break
        d = c.think(g, {"mode": "movetime", "movetime": 0.15})
        if g.turn == chess.WHITE and d.info.get("brain"):
            plans.append(d.info["brain"]["plan"])
        g.push(d.move)
    held = max((sum(1 for i in range(len(plans) - 1) if plans[i] == plans[i + 1] and plans[i]), 0))
    br2 = BR.Brain(random.Random(2))
    sharp = chess.Board()
    for san in "e4 e5 Nf3 Nc6 Bc4 Nd4 Nxe5 Qg5 Nxf7 Qxg2".split():
        sharp.push_san(san)
        if sharp.turn == chess.WHITE:
            br2.observe(sharp, chess.WHITE, {"opp_time": 50.0, "my_time": 50.0})
    br4 = BR.Brain(random.Random(2))
    quiet = chess.Board()
    for san in "d4 d6 c4 Nf6 Nc3 g6 e4 Bg7 Nf3 O-O".split():
        quiet.push_san(san)
        if quiet.turn == chess.WHITE:
            br4.observe(quiet, chess.WHITE, {"opp_time": 50.0, "my_time": 50.0})
    w = [1.0, 2.0, 3.0, 1.5, 0.5, 1.0, 2.0]
    br3 = BR.Brain(random.Random(3))
    br3.inspiration = "Morphy" if "Morphy" in br3.tilts else None
    w2 = br3.inspire_weights(w, BR.TERMS)
    ok = (f1 > 0.6 and f5 < 0.2 * f1 and held >= 8 and br2.opp["aggression"] > br4.opp["aggression"] + 0.1
          and br.amplitude(2800) < 0.4 < br.amplitude(800) and abs(sum(w2) - sum(w)) < 1e-9
          and len(br.tilts) == 7)
    report("16 Human brain (D-46)", ok, "frustration after a 350 cp shock %.2f, after 4 calm moves %.2f (faith); plan kept "
           "%d move pairs; opponent aggression read sharp %.2f vs quiet %.2f; feeling amplitude Master %.2f vs Class E %.2f; %d master "
           "inspirations" % (f1, f5, held, br2.opp["aggression"], br4.opp["aggression"], br.amplitude(2800), br.amplitude(800), len(br.tilts)))


def main():
    quick = "--quick" in sys.argv
    t0 = time.time()
    test_protocol()
    test_no_deps()
    test_budget_speed_blink()
    test_sign()
    test_bounds(300 if quick else 1000)
    test_traits()
    test_determinism()
    test_clock(quick)
    test_onnx_contract()
    test_calc()
    test_openings_learning()
    test_signature()
    test_fast_core()
    test_brain()
    print("-" * 70)
    print("%d/%d passed in %.0fs" % (sum(1 for r in RESULTS if r[1]), len(RESULTS), time.time() - t0))


if __name__ == "__main__":
    main()
