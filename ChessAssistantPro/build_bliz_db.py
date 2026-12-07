#!/usr/bin/env python3
"""
Pre-process Chess.com PGN files for the Bliz engine.
Outputs a compact JSON: { "epd": { "uci_move": count, ... }, ... }
Combines moves from all target players into one database.
"""
import chess.pgn
import json
import sys
import os

PLAYERS = [
    {
        "name": "chesterreyes",
        "pgn": r"C:\Users\Administrator\Downloads\chesterreyes.pgn",
    },
    {
        "name": "Jumbo",
        "pgn": r"C:\Users\Administrator\Downloads\jumbo.pgn",
    },
    {
        "name": "MITerryble",
        "pgn": r"C:\Users\Administrator\Downloads\miterryble_bullet_blitz.pgn",
    },
]

OUTPUT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bliz_db.json")

def epd_key(board):
    parts = board.fen().split()
    return f"{parts[0]} {parts[1]} {parts[2]} {parts[3]}"

def process_pgn(pgn_path, target_player, db):
    game_count = 0
    move_count = 0
    target_lower = target_player.lower()

    with open(pgn_path, encoding="utf-8", errors="replace") as f:
        while True:
            game = chess.pgn.read_game(f)
            if game is None:
                break

            white = game.headers.get("White", "")
            black = game.headers.get("Black", "")

            is_white = white.lower() == target_lower
            is_black = black.lower() == target_lower

            if not is_white and not is_black:
                continue

            game_count += 1
            if game_count % 500 == 0:
                print(f"  [{target_player}] {game_count} games, {move_count} moves, {len(db)} positions...", file=sys.stderr)

            board = game.board()
            for move in game.mainline_moves():
                is_our_turn = (board.turn == chess.WHITE and is_white) or \
                              (board.turn == chess.BLACK and is_black)

                if is_our_turn:
                    key = epd_key(board)
                    uci = move.uci()
                    if key not in db:
                        db[key] = {}
                    db[key][uci] = db[key].get(uci, 0) + 1
                    move_count += 1

                board.push(move)

    print(f"  [{target_player}] Done: {game_count} games, {move_count} moves", file=sys.stderr)
    return game_count, move_count

def main():
    db = {}
    total_games = 0
    total_moves = 0

    for player in PLAYERS:
        pgn_path = player["pgn"]
        if not os.path.exists(pgn_path):
            alt = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", os.path.basename(pgn_path))
            if os.path.exists(alt):
                pgn_path = alt
            else:
                print(f"  [{player['name']}] PGN not found: {pgn_path}, skipping", file=sys.stderr)
                continue

        print(f"Processing {player['name']} from {pgn_path}...", file=sys.stderr)
        gc, mc = process_pgn(pgn_path, player["name"], db)
        total_games += gc
        total_moves += mc

    print(f"Combined: {total_games} games, {total_moves} moves, {len(db)} unique positions", file=sys.stderr)

    with open(OUTPUT_JSON, "w") as f:
        json.dump(db, f, separators=(",", ":"))

    file_size = os.path.getsize(OUTPUT_JSON)
    print(f"Output: {OUTPUT_JSON} ({file_size / 1024 / 1024:.1f} MB)", file=sys.stderr)

if __name__ == "__main__":
    main()
