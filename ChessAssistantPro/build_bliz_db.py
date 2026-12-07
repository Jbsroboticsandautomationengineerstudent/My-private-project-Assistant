#!/usr/bin/env python3
"""
Pre-process a Chess.com PGN file for the Bliz engine.
Outputs a compact JSON: { "epd": { "uci_move": count, ... }, ... }
Only records moves played by the target player.
"""
import chess.pgn
import json
import sys
import os

TARGET_PLAYER = "chesterreyes"
INPUT_PGN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "chesterreyes.pgn")
if not os.path.exists(INPUT_PGN):
    INPUT_PGN = r"C:\Users\Administrator\Downloads\chesterreyes.pgn"
OUTPUT_JSON = os.path.join(os.path.dirname(__file__), "bliz_db.json")

def epd_key(board):
    parts = board.fen().split()
    return f"{parts[0]} {parts[1]} {parts[2]} {parts[3]}"

def main():
    db = {}
    game_count = 0
    move_count = 0

    with open(INPUT_PGN, encoding="utf-8", errors="replace") as f:
        while True:
            game = chess.pgn.read_game(f)
            if game is None:
                break

            white = game.headers.get("White", "")
            black = game.headers.get("Black", "")

            is_white = white.lower() == TARGET_PLAYER.lower()
            is_black = black.lower() == TARGET_PLAYER.lower()

            if not is_white and not is_black:
                continue

            game_count += 1
            if game_count % 500 == 0:
                print(f"  Processed {game_count} games, {move_count} moves, {len(db)} positions...", file=sys.stderr)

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

    print(f"Done: {game_count} games, {move_count} moves, {len(db)} unique positions", file=sys.stderr)

    with open(OUTPUT_JSON, "w") as f:
        json.dump(db, f, separators=(",", ":"))

    file_size = os.path.getsize(OUTPUT_JSON)
    print(f"Output: {OUTPUT_JSON} ({file_size / 1024 / 1024:.1f} MB)", file=sys.stderr)

if __name__ == "__main__":
    main()
