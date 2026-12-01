# JB-18 fast calculation core

`jb18core.cpp` is JerichBrylle 18's calculation (the look-ahead), compiled. His personality,
openings, the Jerich Gambit, moods, blinks, traps and clock stay in Python; the engine starts this
helper automatically and falls back to the Python calculation if it is missing or fails.

Prebuilt: `jb18core.exe` (Windows x64), `jb18core-linux` (Linux x64).

Build it yourself (or run `build_core.bat` on Windows / `./build_core.sh` on Linux and macOS):

    # Linux / macOS (save as jb18core-linux or jb18core-mac)
    g++ -O2 -std=c++17 -pthread jb18core.cpp -o jb18core-linux
    # Windows (MSYS2 / MinGW-w64)
    g++ -O2 -std=c++17 -static -pthread jb18core.cpp -o jb18core.exe

`tables.h` is generated from `jb18_calc.py` (same PeSTO values); `weights.h` holds his tuned
judgment (D-42). Self-check: `python test_jb18.py`
(test 15 compares the core's move generation and evaluation with the Python version).
