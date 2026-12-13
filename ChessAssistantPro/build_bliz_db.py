#!/usr/bin/env python3
"""
Pre-process PGN files for the Bliz engine.
Outputs a compact JSON: { "epd": { "uci_move": count, ... }, ... }
Combines moves from all target players into one database.
Supports both Chess.com exact names and classical "Lastname, First" formats.
"""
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

OUTPUT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bliz_db.json")

def epd_key(board):
    parts = board.fen().split()
    return f"{parts[0]} {parts[1]} {parts[2]} {parts[3]}"

def name_matches(player_name, match_key):
    match_lower = match_key.lower()
    name_lower = player_name.lower()
    if name_lower == match_lower:
        return True
    if name_lower.startswith(match_lower):
        return True
    return False

def process_pgn(pgn_path, match_key, db):
    game_count = 0
    move_count = 0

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
                print(f"  [{match_key}] {game_count} games, {move_count} moves, {len(db)} positions...", file=sys.stderr)

            board = game.board()
            for move in game.mainline_moves():
                key = epd_key(board)
                uci = move.uci()
                if key not in db:
                    db[key] = {}
                db[key][uci] = db[key].get(uci, 0) + 1
                move_count += 1
                board.push(move)

    print(f"  [{match_key}] Done: {game_count} games, {move_count} moves", file=sys.stderr)
    return game_count, move_count

def main():
    db = {}
    total_games = 0
    total_moves = 0

    for player in PLAYERS:
        pgn_path = player["pgn"]
        if not os.path.exists(pgn_path):
            print(f"  [{player['match']}] PGN not found: {pgn_path}, skipping", file=sys.stderr)
            continue

        print(f"Processing {player['match']} from {pgn_path}...", file=sys.stderr)
        gc, mc = process_pgn(pgn_path, player["match"], db)
        total_games += gc
        total_moves += mc

    print(f"Combined: {total_games} games, {total_moves} moves, {len(db)} unique positions", file=sys.stderr)

    with open(OUTPUT_JSON, "w") as f:
        json.dump(db, f, separators=(",", ":"))

    file_size = os.path.getsize(OUTPUT_JSON)
    print(f"Output: {OUTPUT_JSON} ({file_size / 1024 / 1024:.1f} MB)", file=sys.stderr)

if __name__ == "__main__":
    main()
