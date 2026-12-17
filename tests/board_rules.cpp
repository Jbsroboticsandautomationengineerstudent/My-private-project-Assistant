// Standalone C++17/20 test. No app, model, network or chess engine required.
// c++ -std=c++20 -O2 tests/board_rules.cpp -o board_rules && ./board_rules
#include "../ChessAssistantPro/CAPChessBoard.hpp"

#include <array>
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

void check(string_view label, bool ok, int index = -1) {
    ++checks;
    if (ok) return;
    ++failures;
    std::cerr << label;
    if (index >= 0) std::cerr << " at index " << index;
    std::cerr << '\n';
}

using Tokens = std::array<float, 6144>;
static_assert(Board::tokenCount == 6144 && Board::moveCount == 4352);

// Golden rows from emulating Chess.dylib (SHA-256 cd55bdb7287ced29...)
// at 0x64D8C, 0x63FE0 and 0x64124. Each character specifies a complete
// repeated 96-float row in model order. Uppercase means the side to move.
void golden(string_view name, const char* fen, string_view rows) {
    const Board board = Board::fromFEN(fen);
    constexpr string_view channels = "PNBRQKpnbrqk";
    if (rows.size() != 64 || rows.find_first_not_of(".PNBRQKpnbrqk") != string_view::npos) {
        check("invalid golden fixture", false);
        return;
    }
    Tokens expected{}, actual{};
    actual.fill(-1.0f);
    Board::encodeTokens(board, actual.data());
    for (size_t i = 0; i < expected.size(); ++i) {
        expected[i] = rows[i / 96] == channels[i % 12] ? 1.0f : 0.0f;
        check(name, std::memcmp(&actual[i], &expected[i], sizeof(float)) == 0,
              static_cast<int>(i));
    }

    Board decoded{};
    check("decode golden", Board::decodeTokens(expected.data(), board.whiteToMove, decoded));
    check("placement and mover", decoded.whiteToMove == board.whiteToMove &&
          std::equal(decoded.sq, decoded.sq + 64, board.sq));
    check("metadata unavailable", decoded.castling == 0 && decoded.epSquare == -1 &&
          decoded.halfmove == 0 && decoded.fullmove == 1);
    const Board legacy = Board::decodeBoardFromTensor(expected.data(), board.whiteToMove);
    expect("legacy decoder", legacy.toFEN(), decoded.toFEN());
    actual.fill(-1.0f);
    Board::encodeBoardToTensor(legacy, actual.data());
    check("legacy round trip", std::memcmp(actual.data(), expected.data(), 6144 * sizeof(float)) == 0);
}

void tensorValidation() {
    Tokens a{}, b{};
    Board position = Board::fromFEN("r3k2r/8/8/3pP3/8/8/8/R3K2R w KQkq d6 0 22");
    const string original = position.toFEN();
    Board::encodeTokens(position, a.data());
    Board::encodeTokens(Board::fromFEN("r3k2r/8/8/3pP3/8/8/8/R3K2R w - - 17 44"), b.data());
    check("different metadata, identical tensors", a == b);
    check("missing tensor", !Board::decodeTokens(nullptr, true, position));
    a.back() = 1.0f;
    check("last replica corrupt", !Board::decodeTokens(a.data(), true, position));
    for (const float value : {1.0f, 0.5f, -0.0f, std::numeric_limits<float>::quiet_NaN()}) {
        a = b;
        // Add a second channel to a1, identically in all eight copies.
        for (size_t i = 0; i < 96; i += 12) a[i] = value;
        check("invalid piece encoding", !Board::decodeTokens(a.data(), false, position));
    }
    expect("rejection preserves output", position.toFEN(), original);
}

void vocabulary(bool white) {
    // Independent enumeration in host string order, including unreachable
    // from/to pairs. A decoder and encoder with the same bug cannot pass.
    const string_view ranks = white ? "12345678" : "87654321";
    constexpr string_view files = "abcdefgh";
    int index = 0;
    auto verify = [&](const string& uci) {
        const auto m = Board::indexToMove(index, white);
        check(white ? "white UCI" : "black UCI", m.uci == uci, index);
        check("explicit mover", Board::moveToIndex(m, white) == index, index);
        check("stored mover", Board::moveToIndex(m) == index, index);
        ++index;
    };
    for (char r : ranks) for (char f : files)
        for (char destRank : ranks) for (char destFile : files)
            verify(string{f, r, destFile, destRank});
    for (char f : files) for (char destFile : files) for (char suffix : string_view("qrbn"))
        verify(string{f, ranks[6], destFile, ranks[7], suffix});
    check("complete vocabulary", index == 4352);
    for (int invalid : {-1, 4352, INT_MAX}) {
        const auto m = Board::indexToMove(invalid, white);
        check("invalid move index", m.uci[0] == 0 && Board::moveToIndex(m) == -1);
    }
}

void generatedIndex(const char* fen, string_view uci, int expected) {
    const Board board = Board::fromFEN(fen);
    int actual = -1;
    for (const auto& move : board.generateLegalMoves())
        if (uci == move.uci) actual = Board::moveToIndex(move);
    expect(uci, std::to_string(actual), std::to_string(expected));
}

void geometry() {
    struct Case { const char *name,*fen; int square; unsigned mask; };
    constexpr Case cases[]={
        {"fork","3q3k/6b1/4N3/8/8/8/8/6K1",44,Board::Fork},
        {"pin","4k3/4q3/8/8/8/8/8/4R1K1",4,Board::Pin},
        {"skewer","4q3/4k3/8/8/8/8/8/4R1K1",4,Board::Skewer},
        {"double check","4r1k1/6pp/7N/3Q4/8/8/8/6K1",47,Board::DoubleCheck|Board::Discovered},
        {"back rank","R5k1/5ppp/8/8/8/8/8/6K1",56,Board::BackRank},
        {"f7 pressure","4k3/5p2/8/8/2B5/8/8/6K1",26,Board::FFile},
        {"loose queen","4k3/8/8/2p5/3Q4/8/8/6K1",27,Board::Hanging|Board::Exposed},
        {"trapped knight","N2k4/p1n5/8/8/8/8/8/6K1",56,Board::Trapped}
    };
    for(auto c:cases) {
        const Board b=Board::fromFEN((string(c.fen)+" b - - 0 12").c_str());
        check(c.name,b.validPosition() && (b.motifs(c.square,true)&c.mask)==c.mask);
    }
    const auto mirrored=Board::fromFEN("6k1/8/8/2b5/8/8/5P2/4K3 w - - 0 12");
    check("f2 pressure",mirrored.motifs(34,false)&Board::FFile);
    auto apply=[](const Board& b,string_view uci) {
        for(const auto& m:b.generateLegalMoves()) if(uci==m.uci) return b.makeMove(m);
        check(uci,false);
        return b;
    };
    auto net=Board::fromFEN("4r1k1/5Npp/8/3Q4/8/8/8/6K1 w - - 2 31");
    auto doubleCheck=apply(net,"f7h6");
    check("clearance exposes queen",!net.isAttacked(62,true) && doubleCheck.attackCount(62,true)==2);
    auto offer=apply(apply(doubleCheck,"g8h8"),"d5g8");
    auto forced=apply(offer,"e8g8");
    check("attraction and deflection",offer.generateLegalMoves().size()==1 && forced.sq[62]==cap::B_ROOK &&
          apply(forced,"h6f7").terminal()==cap::Terminal::Checkmate);
    auto xray=Board::fromFEN("4k3/4q3/8/8/8/8/8/4R1K1 w - - 0 12");
    check("x-ray through queen",!xray.isAttacked(60,true) && apply(xray,"e1e7").inCheck());
    auto block=Board::fromFEN("4r1k1/8/8/8/8/8/3B4/4K3 w - - 0 12");
    check("interference",block.inCheck() && !apply(block,"d2e3").inCheck());
    auto zwischen=Board::fromFEN("4k3/5p2/8/8/2B5/8/3q4/3R3K w - - 0 12");
    check("intermezzo before recapture",apply(zwischen,"c4f7").inCheck() && zwischen.isAttacked(11,true));
    auto opposition=Board::fromFEN("4k3/8/4K3/4P3/8/8/8/8 b - - 0 50");
    check("opposition zugzwang",!opposition.inCheck() && opposition.generateLegalMoves().size()==2 &&
          !apply(opposition,"e8d8").inCheck());
    auto quiet=Board::fromFEN("8/8/6Q1/8/7K/8/8/7k w - - 0 1");
    check("quiet threat",!apply(quiet,"h4g3").inCheck() && apply(quiet,"h4g3").generateLegalMoves().size()==1);
}

void attacks() {
    // Two pawns, a knight, two bishops, rook, queen and adjacent king.
    const Board w = Board::fromFEN("3Q3k/8/1B3B2/8/2K5/2P1PN2/8/3R4 w - - 0 1");
    const Board b = Board::fromFEN("3r4/8/2p1pn2/2k5/8/1b3b2/8/3q3K b - - 0 1");
    check("eight white attackers on d4", w.attackCount(27, true) == 8);
    check("eight black attackers on d5", b.attackCount(35, false) == 8);
    check("legacy count", w.countAttacksOn(27, true) == 8);
    check("opposite color", !w.isAttacked(27, false) && b.attackCount(35, true) == 0);
    const Board blocked = Board::fromFEN("3q3k/3r4/8/8/8/8/3P4/3R3K w - - 0 1");
    check("nearest slider only", blocked.attackCount(27, false) == 1);
    check("pawn blocking rook", blocked.attackCount(27, true) == 0);
    check("no file wrap", Board::fromFEN("8/8/8/8/8/8/7N/7P w - - 0 1").attackCount(8, true) == 0);
    check("invalid squares", !w.isAttacked(-1, false) && !b.isAttacked(64, true));
    forbidden("4k3/8/8/8/8/8/8/4K3 w KQ - 0 1", "e1g1");
    forbidden("4k3/8/8/4P3/8/8/8/4K3 w - d6 0 1", "e5d6");
}

void terminalPositions() {
    using cap::Terminal;
    const Board mate = Board::fromFEN("7k/6Q1/5K2/8/8/8/8/8 b - - 100 86");
    check("mate before draw claims", mate.terminal(3) == Terminal::Checkmate);
    const Board stalemate = Board::fromFEN("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1");
    check("stalemate", stalemate.terminal() == Terminal::Stalemate);
    const Board live = Board::fromFEN("7k/8/8/8/8/8/3R4/2K5 w - - 99 86");
    const auto legal = live.generateLegalMoves();
    check("one occurrence", live.terminal(1, legal) == Terminal::None);
    check("two occurrences", live.terminal(2, legal) == Terminal::None);
    check("third occurrence", live.terminal(3, legal) == Terminal::Threefold);
    check("later repetition", live.terminal(4) == Terminal::Threefold);
    check("fifty moves on quiet move", live.makeMove(legal.front()).terminal() == Terminal::FiftyMove);
    for (const char* fen : {
        "7k/8/8/8/8/8/8/2K5 w - - 0 1",
        "7k/8/8/8/8/8/3N4/2K5 w - - 0 1",
        "7k/3b4/8/8/8/8/8/2K5 w - - 0 1",
        "7k/8/3b4/8/8/8/3B4/2K5 w - - 0 1",
        "7k/8/3b4/8/1B6/8/3B4/2K5 w - - 0 1"})
        check(fen, Board::fromFEN(fen).terminal() == Terminal::Insufficient);
    for (const char* fen : {
        "7k/8/8/8/8/8/3NN3/2K5 w - - 0 1",
        "7k/8/8/8/8/8/3BN3/2K5 w - - 0 1",
        "7k/3b4/8/8/8/8/3B4/2K5 w - - 0 1",
        "7k/8/8/8/8/8/3P4/2K5 w - - 0 1"})
        check(fen, Board::fromFEN(fen).terminal() == Terminal::None);
}

void checkedFEN() {
    Board result{};
    for (const char* fen : {
        "r3k2r/8/8/3pP3/8/8/8/R3K2R w KQkq d6 0 22",
        "4k3/8/8/8/3Pp3/8/8/4K3 b - d3 0 9",
        "4k3/8/8/8/3P4/8/8/4K3 b - d3 0 9",
        "7k/6Q1/5K2/8/8/8/8/8 b - - 100 86"}) {
        check(fen, Board::tryFromFEN(fen, result));
        expect("preserve all fields", result.toFEN(), fen);
    }
    check("four fields", Board::tryFromFEN("4k3/8/8/8/8/8/8/4K3 b - -", result));
    const string retained = "4k3/8/8/8/8/8/8/4K3 b - - 0 1";
    expect("default omitted clocks", result.toFEN(), retained);
    check("null FEN", !Board::tryFromFEN(nullptr, result));
    check("oversized FEN", !Board::tryFromFEN(string(150, 'x').c_str(), result));
    for (const char* fen : {
        "", "8/8/8/8/8/8/8/8 w - - 0 1", "4k3/8/8/8/8/8/8/4KK2 w - - 0 1",
        "4k3/8/8/8/8/8/8/4K3 x - - 0 1", "4k3/8/8/8/8/8/4K3 w - - 0 1",
        "4k3/8/8/8/8/8/8/4K4 w - - 0 1", "4k3/8/8/8/8/8/8/4K2x w - - 0 1",
        "4k3/8/8/8/8/8/8/4K3 w K - 0 1", "4k3/8/8/8/8/8/8/4K2R w KK - 0 1",
        "4k3/8/8/8/8/8/8/4K3 w - d6 0 1", "4k3/8/8/3p4/8/8/8/4K3 b - d6 0 1",
        "4k3/8/8/3p4/8/8/8/4K3 w - d6 2 1", "4k3/3n4/8/3p4/8/8/8/4K3 w - d6 0 1",
        "4k3/8/8/8/8/8/8/4K3 w - - -1 1", "4k3/8/8/8/8/8/8/4K3 w - - 0 0",
        "4k3/8/8/8/8/8/8/4K3 w - - 0", "4k3/8/8/8/8/8/8/4K3 w - - 2147483648 1",
        "4k3/8/8/8/8/8/8/4K3 w - - 0 1 extra", "4k3/8/8/8/8/8/8/P3K3 w - - 0 1",
        "4k3/8/8/8/8/8/4R3/4K3 w - - 0 1", "8/8/8/8/8/8/4k3/4K3 w - - 0 1"})
        check(fen, !Board::tryFromFEN(fen, result));
    expect("bad FEN leaves output untouched", result.toFEN(), retained);
}

void repetitionIdentity() {
    const Board b = Board::fromFEN("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 7 18");
    Board changed = b;
    changed.halfmove = 25;
    changed.fullmove = 27;
    check("clocks ignored", changed.repetitionHash() == b.repetitionHash());
    changed.whiteToMove = false;
    check("side matters", changed.repetitionHash() != b.repetitionHash());
    changed = b;
    changed.castling = 0;
    check("castling matters", changed.repetitionHash() != b.repetitionHash());
    for (const char* fen : {
        "4k3/8/8/3p4/8/8/8/4K3 w - d6 0 9",
        "k3r3/8/8/3pP3/8/8/8/4K3 w - d6 0 9"}) {
        Board ep = Board::fromFEN(fen);
        const auto original = ep.repetitionHash();
        ep.epSquare = -1;
        check("unavailable or pinned EP", ep.repetitionHash() == original);
    }
    for (const char* fen : {
        "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 9",
        "4k3/8/8/8/3Pp3/8/8/4K3 b - d3 0 9"}) {
        Board ep = Board::fromFEN(fen);
        const auto original = ep.repetitionHash();
        ep.epSquare = -1;
        check("legal EP matters", ep.repetitionHash() != original);
    }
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
    std::cout << "Original rules and Perft: " << checks << " checks\n";
    int start = checks;
    golden("initial", initial,
           "RNBQKBNR" "PPPPPPPP" "........" "........"
           "........" "........" "pppppppp" "rnbqkbnr");
    golden("white middlegame",
           "r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P4/2PBPN2/PP1N1PPP/R1BQ1RK1 w - - 2 9",
           "R.BQ.RK." "PP.N.PPP" "..PBPN.." "...P...."
           "..pp...." "..n.pn.." "pp..bppp" "r.bq.rk.");
    golden("black middlegame",
           "r3k2r/pp1n1ppp/2p1bn2/3pP3/3P4/2N2Q2/PP3PPP/R1B1KB1R b KQkq - 3 12",
           "R...K..R" "PP.N.PPP" "..P.BN.." "...Pp..."
           "...p...." "..n..q.." "pp...ppp" "r.b.kb.r");
    tensorValidation();
    std::cout << "Tensor parity and validation: " << checks - start << " checks\n";

    start = checks;
    vocabulary(true);
    vocabulary(false);
    generatedIndex(initial, "e2e4", 796);
    generatedIndex(e4, "e7e5", 796);
    int slot = 0;
    for (char suffix : string_view("qrbn")) {
        generatedIndex("1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1", string("a7b8") + suffix, 4100 + slot);
        generatedIndex("4k3/8/8/8/8/8/p7/1R2K3 b - - 0 1", string("a2b1") + suffix, 4100 + slot);
        ++slot;
    }
    check("invalid promotion piece", Board::moveToIndex(cap::Move{48,56,6}, true) == -1);
    check("invalid promotion ranks", Board::moveToIndex(cap::Move{48,56,5}, false) == -1);
    std::cout << "Move vocabulary and generated moves: " << checks - start << " checks\n";
    start = checks;
    attacks();
    geometry();
    std::cout << "Attack counts and rule guards: " << checks - start << " checks\n";
    start = checks;
    terminalPositions();
    checkedFEN();
    repetitionIdentity();
    std::cout << "Terminal, FEN and repetition: " << checks - start << " checks\n";
    std::cout << checks << " checks, " << failures << " failures\n";
    return failures != 0;
}
