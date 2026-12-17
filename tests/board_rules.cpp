// Standalone C++20 test. No app, model, network or chess engine required.
// c++ -std=c++20 -O2 tests/board_rules.cpp -o board_rules && ./board_rules
#include "../ChessAssistantPro/CAPChessBoard.hpp"

#include <iostream>
#include <string_view>

using cap::Board;
using std::string;
using std::string_view;

namespace {
int checks = 0;
int failures = 0;

void expect(string_view label, const string& actual, const string& expected) {
    ++checks;
    if (actual == expected) return;
    ++failures;
    std::cerr << label << "\n  expected " << expected << "\n  received " << actual << '\n';
}

void play(const string& fen, const string& uci, const string& expected) {
    const Board board = Board::fromFEN(fen.c_str());
    expect(uci + " input", board.toFEN(), fen);
    int matches = 0;
    for (const auto& move : board.generateLegalMoves()) {
        if (uci != move.uci) continue;
        ++matches;
        const string result = board.makeMove(move).toFEN();
        expect(uci + " output", result, expected);
        expect(uci + " reparse", Board::fromFEN(result.c_str()).toFEN(), expected);
    }
    expect(uci + " occurrences", std::to_string(matches), "1");
}

void forbidden(const char* fen, string_view uci) {
    int matches = 0;
    for (const auto& move : Board::fromFEN(fen).generateLegalMoves())
        if (uci == move.uci) ++matches;
    expect(uci, std::to_string(matches), "0");
}

// Count all legal move sequences, without evaluating or selecting moves.
uint64_t perft(const Board& board, int depth) {
    if (depth == 0) return 1;
    uint64_t total = 0;
    for (const auto& move : board.generateLegalMoves())
        total += perft(board.makeMove(move), depth - 1);
    return total;
}
} // namespace

int main() {
    constexpr auto initial = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
    constexpr auto e4 = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1";
    play(initial, "e2e4", e4);
    play(e4, "g8f6", "rnbqkb1r/pppppppp/5n2/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 1 2");
    expect("omitted counters", Board::fromFEN("4k3/8/8/8/8/8/8/4K3 b - -").toFEN(),
           "4k3/8/8/8/8/8/8/4K3 b - - 0 1");
    play("4k3/8/8/8/8/8/8/4K3 b - - 99 123", "e8d8",
         "3k4/8/8/8/8/8/8/4K3 w - - 100 124");

    constexpr auto white = "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 7 18";
    constexpr auto black = "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 7 18";
    play(white, "e1g1", "r3k2r/8/8/8/8/8/8/R4RK1 b kq - 8 18");
    play(white, "e1c1", "r3k2r/8/8/8/8/8/8/2KR3R b kq - 8 18");
    play(black, "e8g8", "r4rk1/8/8/8/8/8/8/R3K2R w KQ - 8 19");
    play(black, "e8c8", "2kr3r/8/8/8/8/8/8/R3K2R w KQ - 8 19");
    play(white, "a1a8", "R3k2r/8/8/8/8/8/8/4K2R b Kk - 0 18");
    forbidden("4kr2/8/8/8/8/8/8/4K2R w K - 0 1", "e1g1"); // through check

    play("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 9", "e5d6",
         "4k3/8/3P4/8/8/8/8/4K3 b - - 0 9");
    play("4k3/8/8/8/3Pp3/8/8/4K3 b - d3 0 9", "e4d3",
         "4k3/8/8/8/8/3p4/8/4K3 w - - 0 10");
    forbidden("k3r3/8/8/3pP3/8/8/8/4K3 w - d6 0 9", "e5d6"); // pinned pawn

    for (char suffix : string_view("qrbn")) {
        const string upper(1, static_cast<char>(suffix - 'a' + 'A'));
        const string lower(1, suffix);
        play("1r2k3/P7/8/8/8/8/8/4K3 w - - 3 27", "a7a8" + lower,
             upper + "r2k3/8/8/8/8/8/8/4K3 b - - 0 27");
        play("1r2k3/P7/8/8/8/8/8/4K3 w - - 3 27", "a7b8" + lower,
             "1" + upper + "2k3/8/8/8/8/8/8/4K3 b - - 0 27");
        play("4k3/8/8/8/8/8/p7/1R2K3 b - - 3 27", "a2a1" + lower,
             "4k3/8/8/8/8/8/8/" + lower + "R2K3 w - - 0 28");
        play("4k3/8/8/8/8/8/p7/1R2K3 b - - 3 27", "a2b1" + lower,
             "4k3/8/8/8/8/8/8/1" + lower + "2K3 w - - 0 28");
    }

    constexpr int counts[] = {1, 20, 400, 8902, 197281};
    for (int depth = 1; depth <= 4; ++depth) {
        const auto nodes = perft(Board::fromFEN(initial), depth);
        std::cout << "Initial position depth " << depth << " = " << nodes << '\n';
        expect("perft", std::to_string(nodes), std::to_string(counts[depth]));
    }
    std::cout << checks << " checks, " << failures << " failures\n";
    return failures != 0;
}
