#!/usr/bin/env python3
"""Build bullet_db.sqlite from PGN files in a zip archive.

Optimized: 6 parallel workers for parsing, pre-aggregated results,
staging table (no index, no conflict checks), single GROUP BY merge.
"""

import chess
import chess.pgn
import gc
import io
import sqlite3
import zipfile
import sys
import os
import time
from multiprocessing import Pool


def process_one_pgn(args):
    zip_path, pgn_name, file_index, total_files = args
    counts = {}
    games = 0
    errors = 0
    t0 = time.time()

    gc.disable()
    z = zipfile.ZipFile(zip_path, 'r')
    with z.open(pgn_name) as raw:
        text = io.TextIOWrapper(raw, encoding='utf-8', errors='replace')
        while True:
            try:
                game = chess.pgn.read_game(text)
            except Exception:
                errors += 1
                continue
            if game is None:
                break

            board = game.board()
            for move in game.mainline_moves():
                key = (board.epd(), move.uci())
                counts[key] = counts.get(key, 0) + 1
                board.push(move)

            games += 1
            if games % 5000 == 0:
                elapsed = time.time() - t0
                rate = games / elapsed if elapsed > 0 else 0
                print(f"  [{file_index}/{total_files}] {pgn_name}: "
                      f"{games} games, {len(counts)} positions "
                      f"({rate:.0f} games/sec)", flush=True)
    z.close()
    gc.enable()

    elapsed = time.time() - t0
    rate = games / elapsed if elapsed > 0 else 0
    print(f"  [{file_index}/{total_files}] DONE {pgn_name}: "
          f"{games} games, {len(counts)} unique (epd,uci), {errors} errors "
          f"({elapsed:.1f}s, {rate:.0f} g/s)", flush=True)
    return counts, games


def main():
    zip_path = sys.argv[1] if len(sys.argv) > 1 else \
        r'C:\Users\Administrator\Downloads\chess_bullet_players.zip'
    output_path = sys.argv[2] if len(sys.argv) > 2 else 'bullet_db.sqlite'

    if os.path.exists(output_path):
        os.remove(output_path)

    print(f"Opening {zip_path}...")
    z = zipfile.ZipFile(zip_path, 'r')
    pgn_files = sorted([n for n in z.namelist() if n.endswith('.pgn')])
    z.close()
    print(f"Found {len(pgn_files)} PGN files")

    workers = min(6, len(pgn_files))
    print(f"Using {workers} worker processes\n")

    tasks = [(zip_path, name, i + 1, len(pgn_files))
             for i, name in enumerate(pgn_files)]

    conn = sqlite3.connect(output_path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=OFF")
    conn.execute("PRAGMA cache_size=-64000")
    conn.execute("PRAGMA temp_store=MEMORY")
    conn.execute("CREATE TABLE staging (epd TEXT, uci TEXT, cnt INTEGER)")
    conn.commit()

    t_start = time.time()
    total_games = 0
    files_done = 0

    with Pool(workers) as pool:
        for counts, games in pool.imap_unordered(process_one_pgn, tasks):
            total_games += games
            files_done += 1
            batch = [(epd, uci, cnt) for (epd, uci), cnt in counts.items()]
            conn.executemany("INSERT INTO staging VALUES(?,?,?)", batch)
            conn.commit()
            print(f"  -> Inserted {len(batch)} entries from file "
                  f"({files_done}/{len(pgn_files)} files done)", flush=True)
            del counts, batch

    t_parse = time.time() - t_start
    staging_rows = conn.execute("SELECT COUNT(*) FROM staging").fetchone()[0]
    print(f"\nParsing done in {t_parse:.1f}s")
    print(f"Total: {total_games} games, {staging_rows} staging rows")

    print("\nAggregating into final table...")
    t_agg = time.time()
    conn.execute("""
        CREATE TABLE moves (
            epd TEXT NOT NULL,
            uci TEXT NOT NULL,
            cnt INTEGER NOT NULL,
            PRIMARY KEY (epd, uci)
        ) WITHOUT ROWID
    """)
    conn.execute("""
        INSERT INTO moves (epd, uci, cnt)
        SELECT epd, uci, SUM(cnt) FROM staging GROUP BY epd, uci
    """)
    conn.commit()
    total_positions = conn.execute("SELECT COUNT(DISTINCT epd) FROM moves").fetchone()[0]
    total_rows = conn.execute("SELECT COUNT(*) FROM moves").fetchone()[0]
    print(f"Aggregation done in {time.time() - t_agg:.1f}s")
    print(f"Final: {total_positions} unique positions, {total_rows} move entries")

    print("Dropping staging table...")
    conn.execute("DROP TABLE staging")
    conn.commit()

    print("Creating index on epd...")
    t_idx = time.time()
    conn.execute("CREATE INDEX idx_epd ON moves(epd)")
    conn.commit()
    print(f"Index created in {time.time() - t_idx:.1f}s")

    print("Running VACUUM...")
    conn.execute("PRAGMA journal_mode=DELETE")
    conn.execute("VACUUM")
    conn.close()

    db_size = os.path.getsize(output_path)
    print(f"\nDatabase size: {db_size / 1024 / 1024:.1f} MB")
    print(f"Total time: {time.time() - t_start:.1f}s")
    print("Done!")


if __name__ == '__main__':
    main()
