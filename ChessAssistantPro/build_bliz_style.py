#!/usr/bin/env python3
"""
Compute style fingerprint data from all Bliz PGN files.
Outputs: piece-move patterns, heatmaps, capture rate.
This data is merged into the main bliz_db.json for the fallback system.
"""
import chess
import chess.pgn
import json
import sys
import os

PLAYERS = [
    {"match": "chesterreyes", "pgn": r"C:\Users\Administrator\Downloads\chesterreyes.pgn"},
    {"match": "Jumbo", "pgn": r"C:\Users\Administrator\Downloads\jumbo.pgn"},
    {"match": "MITerryble", "pgn": r"C:\Users\Administrator\Downloads\miterryble_bullet_blitz.pgn"},
    {"match": "Alekhine", "pgn": r"C:\Users\Administrator\Downloads\bliz_pgns\Alekhine.pgn"},
    {"match": "Caruana", "pgn": r"C:\Users\Administrator\Downloads\bliz_pgns\Caruana.pgn"},
    {"match": "Fischer", "pgn": r"C:\Users\Administrator\Downloads\bliz_pgns\Fischer.pgn"},
    {"match": "Capablanca", "pgn": r"C:\Users\Administrator\Downloads\bliz_pgns\Capablanca.pgn"},
    {"match": "Karpov", "pgn": r"C:\Users\Administrator\Downloads\bliz_pgns\Karpov.pgn"},
    {"match": "Kramnik", "pgn": r"C:\Users\Administrator\Downloads\bliz_pgns\Kramnik.pgn"},
    {"match": "Polgar", "pgn": r"C:\Users\Administrator\Downloads\bliz_pgns\PolgarJ.pgn"},
    {"match": "Shirov", "pgn": r"C:\Users\Administrator\Downloads\bliz_pgns\Shirov.pgn"},
    {"match": "Tal", "pgn": r"C:\Users\Administrator\Downloads\bliz_pgns\Tal.pgn"},
    {"match": "Morphy", "pgn": r"C:\Users\Administrator\Downloads\bliz_pgns\Morphy.pgn"},
    {"match": "Kasparov", "pgn": r"C:\Users\Administrator\Downloads\bliz_pgns\Kasparov.pgn"},
    {"match": "Carlsen", "pgn": r"C:\Users\Administrator\Downloads\bliz_pgns\Carlsen.pgn"},
    {"match": "firouzja2003", "pgn": r"C:\Users\Administrator\Downloads\bliz_pgns\firouzja2003.pgn"},
    {"match": "hikaru", "pgn": r"C:\Users\Administrator\Downloads\bliz_pgns\hikaru.pgn"},
    {"match": "magnuscarlsen", "pgn": r"C:\Users\Administrator\Downloads\bliz_pgns\magnuscarlsen.pgn"},
    {"match": "denlaz", "pgn": r"C:\Users\Administrator\Downloads\bliz_pgns\denlaz.pgn"},
    {"match": "fabianocaruana", "pgn": r"C:\Users\Administrator\Downloads\bliz_pgns\fabianocaruana.pgn"},
    {"match": "micki-taryan", "pgn": r"C:\Users\Administrator\Downloads\bliz_pgns\micki-taryan.pgn"},
    {"match": "jefferyx", "pgn": r"C:\Users\Administrator\Downloads\bliz_pgns\jefferyx.pgn"},
    {"match": "polish_fighter3000", "pgn": r"C:\Users\Administrator\Downloads\bliz_pgns\polish_fighter3000.pgn"},
    {"match": "billiekimbah", "pgn": r"C:\Users\Administrator\Downloads\bliz_pgns\billiekimbah.pgn"},
    {"match": "lyonbeast", "pgn": r"C:\Users\Administrator\Downloads\bliz_pgns\lyonbeast.pgn"},
]

PIECE_CHARS = {chess.PAWN: 'P', chess.KNIGHT: 'N', chess.BISHOP: 'B',
               chess.ROOK: 'R', chess.QUEEN: 'Q', chess.KING: 'K'}

def name_matches(player_name, match_key):
    match_lower = match_key.lower()
    name_lower = player_name.lower()
    if name_lower == match_lower:
        return True
    if name_lower.startswith(match_lower):
        return True
    return False

def compute_style(pgn_path, match_key, piece_moves, heatmaps, stats):
    """Scan a PGN and accumulate style data from ALL moves (both sides)."""
    game_count = 0
    with open(pgn_path, encoding="utf-8", errors="replace") as f:
        while True:
            game = chess.pgn.read_game(f)
            if game is None:
                break

            white = game.headers.get("White", "")
            black = game.headers.get("Black", "")
            is_white = name_matches(white, match_key)
            is_black = name_matches(black, match_key)
            if not is_white and not is_black:
                continue

            game_count += 1
            if game_count % 500 == 0:
                print(f"  [style:{match_key}] {game_count} games...", file=sys.stderr)

            board = game.board()
            for move in game.mainline_moves():
                piece = board.piece_at(move.from_square)
                if piece is None:
                    board.push(move)
                    continue

                color = 'w' if piece.color == chess.WHITE else 'b'
                pchar = PIECE_CHARS.get(piece.piece_type, '?')
                piece_key = color + pchar  # e.g. "wN", "bQ"

                from_name = chess.square_name(move.from_square)
                to_name = chess.square_name(move.to_square)
                uci = move.uci()
                dest_sq = move.to_square  # 0-63

                # Piece-move pattern: (piece_key, from_square) -> {uci: count}
                if piece_key not in piece_moves:
                    piece_moves[piece_key] = {}
                if from_name not in piece_moves[piece_key]:
                    piece_moves[piece_key][from_name] = {}
                pm = piece_moves[piece_key][from_name]
                pm[uci] = pm.get(uci, 0) + 1

                # Heatmap: piece_key -> [64 dest frequencies]
                if piece_key not in heatmaps:
                    heatmaps[piece_key] = [0] * 64
                heatmaps[piece_key][dest_sq] += 1

                # Capture stats
                stats['total'] += 1
                if board.is_capture(move):
                    stats['captures'] += 1

                board.push(move)

    print(f"  [style:{match_key}] Done: {game_count} games", file=sys.stderr)

def prune_piece_moves(piece_moves, min_count=2):
    """Remove very rare moves to keep data compact."""
    pruned = {}
    for pk in piece_moves:
        pruned[pk] = {}
        for sq in piece_moves[pk]:
            moves = {m: c for m, c in piece_moves[pk][sq].items() if c >= min_count}
            if moves:
                pruned[pk][sq] = moves
    return pruned

def main():
    piece_moves = {}
    heatmaps = {}
    stats = {'total': 0, 'captures': 0}

    for player in PLAYERS:
        pgn_path = player["pgn"]
        if not os.path.exists(pgn_path):
            print(f"  [style:{player['match']}] PGN not found, skipping", file=sys.stderr)
            continue
        print(f"Computing style for {player['match']}...", file=sys.stderr)
        compute_style(pgn_path, player["match"], piece_moves, heatmaps, stats)

    capture_rate = stats['captures'] / max(stats['total'], 1)
    piece_moves = prune_piece_moves(piece_moves, min_count=2)

    # Normalize heatmaps to percentages (0-1000 scale for integer storage)
    for pk in heatmaps:
        total = sum(heatmaps[pk])
        if total > 0:
            heatmaps[pk] = [int(v * 1000 / total) for v in heatmaps[pk]]

    style_data = {
        "piece_moves": piece_moves,
        "heatmaps": heatmaps,
        "capture_rate": round(capture_rate, 4),
        "total_moves": stats['total'],
    }

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bliz_style.json")
    with open(out_path, "w") as f:
        json.dump(style_data, f, separators=(",", ":"))

    file_size = os.path.getsize(out_path)
    print(f"\nStyle data: {file_size / 1024:.1f} KB", file=sys.stderr)
    print(f"Piece-move entries: {sum(len(v) for v in piece_moves.values())}", file=sys.stderr)
    print(f"Capture rate: {capture_rate:.1%}", file=sys.stderr)
    print(f"Output: {out_path}", file=sys.stderr)

if __name__ == "__main__":
    main()
