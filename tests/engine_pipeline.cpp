// Standalone C++17/20 regression tests. No Apple runtime required.
#include "../ChessAssistantPro/CAPMaiaEngine.hpp"
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {
using namespace cap;
using namespace std::chrono_literals;
int checks = 0, failures = 0;
void check(bool condition, const char* what) {
    ++checks;
    if (!condition) {
        ++failures;
        std::cerr << "FAILED " << what << '\n';
    }
}
bool close(double x, double y) { return std::abs(x - y) < 1e-6; }
const Board start = Board::fromFEN("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");

Move move(const Board& b, std::string_view name) {
    for (const auto& m : b.generateLegalMoves()) if (name == m.uci) return m;
    throw std::logic_error("bad fixture move");
}
Board play(const Board& b, std::string_view s) { return b.makeMove(move(b, s)); }
Tokens encode(const Board& b) {
    Tokens tokens{};
    Board::encodeTokens(b, tokens.data());
    return tokens;
}
using Pick = std::pair<const char*, float>;
std::unique_ptr<Prediction> mock(const Board& b, float winLogit = 0,
                                 std::initializer_list<Pick> picks = {}) {
    auto p = std::make_unique<Prediction>();
    p->valueLogits = {0, 0, winLogit};
    p->moveLogits.fill(-8);
    p->moveLogits[0] = 1000; // a1a1 must never affect legal normalization.
    for (const auto& item : picks)
        p->moveLogits[Board::moveToIndex(move(b, item.first))] = item.second;
    return p;
}
Settings settings(int k, int deep) {
    Settings cfg;
    cfg.candidates = k;
    cfg.deepCandidates = deep;
    cfg.budget = 30s;
    return cfg;
}

void wdlAndPolicy() {
    check(*expectedScore({1000,0,-1000}) == 0, "loss");
    check(*expectedScore({0,1000,0}) == 0.5, "draw");
    check(*expectedScore({-1000,0,1000}) == 1, "win");
    check(!expectedScore({0,0,NAN}), "NaN WDL rejected");
    // Step 1 MIL replay of 7k/8/8/8/8/8/3Q4/2K5, equal Elo 2000.
    check(close(*expectedScore({-4.9335938f,0.1656494f,3.1699219f}),0.9761021),
          "winning side MIL fixture");
    check(close(*expectedScore({1.1044922f,0.1329346f,-4.734375f}),0.13910375),
          "losing side MIL fixture");
    MaiaEngine engine(settings(2, 0));
    const auto e4 = play(start, "e2e4"), d4 = play(start, "d2d4");
    const auto eval = [&](const Tokens& t, int a, int b) {
        if (t == encode(start)) {
            check(b == 1800 && (a == 1800 || a == 1885), "root rating pair");
            return mock(start, 0, {{"e2e4", a == 1800 ? 1.0f : 2.0f}, {"d2d4",0.9f}});
        }
        check(a == 1800 && b == 1800, "reply ratings reversed");
        if (t == encode(e4)) return mock(e4, 10);
        check(t == encode(d4), "second candidate");
        return mock(d4, 0);
    };
    auto r = engine.analyze(start,1800,1650,eval);
    check(r.output && r.calls == std::array<int,4>{2,2,0,0}, "two real roots and both children");
    if (!r.output) return;
    const auto& out = *r.output;
    check(out.lines[0].one.value() < 0.001 && close(*out.lines[1].one,0.5), "opponent win is our loss");
    check(out.lines[0].opponent.size() == 20 && close(out.lines[0].entropy,std::log(20.0)), "legal entropy");
    check(std::string_view(out.ranked.front().move.uci) == "d2d4", "reject one-ply blunder");
    check(out.ranked.front().probability < 0.99, "no fixed confidence");
    const double adjusted = (1.4 - 0.9 + out.lines[0].bonus - out.lines[1].bonus -
        out.mind.lambda*(out.lines[0].loss-out.mind.delta))/out.mind.temperature;
    check(close(out.prediction.moveLogits[796], adjusted), "blended log odds adjusted by evaluated value");
    std::array<bool,4352> legal{};
    double sum = 0;
    for (const auto& m : start.generateLegalMoves()) legal[Board::moveToIndex(m)] = true;
    for (size_t i = 0; i < legal.size(); ++i) {
        const auto z = out.prediction.moveLogits[i];
        check(legal[i] ? std::isfinite(z) : z == -INFINITY, "illegal softmax mass is zero");
    }
    for (const auto& m : out.ranked) sum += m.probability;
    check(close(sum,1), "normalized legal policy");
}

void depth() {
    const auto one = play(start,"e2e4");
    const auto a = play(one,"c7c5"), b = play(one,"e7e5");
    const auto a3 = play(a,"g1f3"), b3 = play(b,"f1c4");
    int leaves = 0;
    MaiaEngine engine(settings(1,1));
    auto result = engine.analyze(start,2000,1400,[&](const Tokens& t, int self, int opp) {
        if (t == encode(start)) return mock(start,0,{{"e2e4",3.0f},{"d2d4",2.8f}});
        if (t == encode(one)) return mock(one,0,{{"c7c5",2.0f},{"e7e5",2.0f}});
        if (t == encode(a) || t == encode(b)) {
            check(self == 2000 && opp == 2000, "second ply mover");
            if (t == encode(a)) return mock(a,std::log(4.f),{{"g1f3",3.0f}});
            return mock(b,0,{{"f1c4",3.0f}});
        }
        check(t == encode(a3) || t == encode(b3), "third move actually applied");
        check(self == 2000 && opp == 2000, "third ply mover");
        ++leaves;
        return mock(a3,std::log(4.f));
    });
    check(result.output && result.calls == std::array<int,4>{2,1,2,2} && leaves == 2,"three full plies");
    if (result.output) {
        const auto& c = result.output->lines.front();
        check(close(*c.one,0.5) && close(*c.two,0.625) && close(*c.three,0.25),"WDL alternates each ply");
        check(engine.plyCount() == 0 && engine.occurrences(one.repetitionHash()) == 0,"branches are hypothetical");
    }
    const auto root = Board::fromFEN("8/8/6Q1/8/7K/8/8/7k w - - 0 1");
    const auto first = play(root,"h4g3"), second = play(first,"h1g1");
    check(first.generateLegalMoves().size() == 1 && play(second,"g6b1").terminal() == Terminal::Checkmate,
          "fixture is a forcing line");
    auto mate = engine.analyze(root,2000,2000,[&](const Tokens& t,int,int) {
        if (t == encode(root)) return mock(root,0,{{"h4g3",2.0f},{"g6e4",1.9f}});
        if (t == encode(first)) return mock(first,0,{{"h1g1",2.0f}});
        check(t == encode(second),"order of forced line");
        return mock(second,0,{{"g6b1",2.0f}});
    });
    check(mate.output && mate.output->lines.front().forcedWin &&
          mate.output->lines.front().three == 1.0 && mate.calls[3] == 0,"mate on third ply skips inference");
    const auto fools = play(play(start,"f2f3"),"e7e5");
    MaiaEngine defense(settings(2,0));
    auto loss = defense.analyze(fools,2000,2000,[&](const Tokens& t,int,int) {
        if (t == encode(fools)) return mock(fools,0,{{"g2g4",4.0f},{"e2e4",2.0f}});
        return mock(fools,0);
    });
    check(loss.output && loss.output->lines[0].two == 0.0 &&
          std::string_view(loss.output->ranked.front().move.uci) != "g2g4","avoid mate despite policy");
}

void terminalAndHistory() {
    MaiaEngine engine(settings(1,0));
    int calls = 0;
    const auto eval = [&](const Tokens&,int,int) { ++calls; return mock(start); };
    auto ended = [&](const char* fen, Terminal kind, double value) {
        const auto r = engine.analyze(Board::fromFEN(fen),1500,1500,eval);
        check(r.output && r.output->terminal == kind && r.output->expected == value &&
              r.output->ranked.empty() && calls == 0,"terminal root skips model");
    };
    ended("7k/6Q1/5K2/8/8/8/8/8 b - - 0 1",Terminal::Checkmate,0);
    ended("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1",Terminal::Stalemate,0.5);
    ended("7k/8/8/8/8/8/8/2K5 w - - 0 1",Terminal::Insufficient,0.5);
    ended("7k/8/8/8/8/8/3Q4/2K5 w - - 100 51",Terminal::FiftyMove,0.5);
    const auto mate = Board::fromFEN("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1");
    auto outside = engine.analyze(mate,1500,1500,eval);
    check(outside.output && !outside.output->lines[0].forcedWin, "outside mate never injected");
    engine.reset();
    auto r = engine.analyze(mate,1500,1500,[&](const Tokens&,int,int){
        return mock(mate,0,{{"f7g7",2.f}});
    });
    check(r.output && r.output->lines[0].one == 1 && r.calls[1] == 0 &&
          mate.makeMove(r.output->ranked.front().move).terminal() == Terminal::Checkmate,
          "mate in one inside shortlist");
    engine.reset();
    Board b = start;
    for (int turn = 0; turn <= 8; ++turn) {
        const int before = calls;
        auto first = engine.analyze(b,1500,1500,eval);
        check(first.output && !first.hit, "new move invalidates old history");
        const int after = calls;
        for (int poll = 0; poll < 5; ++poll) {
            auto repeat = engine.analyze(b,1500,1500,eval);
            check(repeat.hit && repeat.output == first.output && calls == after &&
                  repeat.calls == std::array<int,4>{}, "poll reuses identical output");
        }
        check(engine.plyCount() == static_cast<size_t>(turn), "exact observed ply");
        check(engine.occurrences(start.repetitionHash()) == 1 + turn/4,"threefold count");
        if (turn == 8) {
            check(first.output->terminal == Terminal::Threefold && before == after,"third occurrence skips model");
            break;
        }
        constexpr const char* loop[] = {"g1f3","g8f6","f3g1","f6g8"};
        b = play(b,loop[turn%4]);
    }
    engine.reset();
    engine.analyze(start,1500,1500,eval);
    check(!engine.analyze(start,1600,1500,eval).hit && !engine.analyze(start,1600,1700,eval).hit &&
          engine.plyCount()==0 && engine.occurrences(start.repetitionHash())==1, "ratings isolated from history");
    auto changed = start;
    changed.castling = 0;
    check(!engine.analyze(changed,1600,1700,eval).hit,"rights change invalidates cache");
    changed.whiteToMove = false;
    check(!engine.analyze(changed,1600,1700,eval).hit,"side invalidates cache");
    const auto ep = Board::fromFEN("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 9");
    auto noEP = ep;
    noEP.epSquare = -1;
    engine.analyze(ep,1600,1700,eval);
    check(!engine.analyze(noEP,1600,1700,eval).hit, "en passant invalidates cache");
}

void deadlines() {
    for (int limit = 0; limit <= 7; ++limit) {
        Clock::time_point now{};
        auto cfg = settings(1,1);
        cfg.budget = std::chrono::milliseconds(limit * 10);
        MaiaEngine engine(cfg,[&] { return now; });
        int count = 0;
        auto r = engine.analyze(start,2000,2000,[&](const Tokens&,int,int) {
            check(now.time_since_epoch() < cfg.budget,"no dispatch at deadline");
            ++count;
            now += 10ms;
            return mock(start);
        });
        check(r.expired && !r.failed && count == limit,"exact deadline gate");
        if (!limit) { check(!r.output,"no fabricated root"); continue; }
        check(r.output && r.output->ranked.size() == 20 && r.milliseconds == limit * 10,
              "last completed policy preserved");
        if (!r.output) continue;
        for (const auto& m : r.output->ranked) check(move(start,m.move.uci).to == m.move.to,"legal timeout result");
        if (limit >= 3) check(r.output->lines[0].one.has_value(),"one ply retained");
        if (limit >= 4) check(r.output->lines[0].two.has_value(),"two ply retained");
        if (limit >= 6) check(r.output->lines[0].three.has_value(),"three ply retained");
    }
    Clock::time_point now{};
    MaiaEngine slow({},[&] { return now; });
    auto r = slow.analyze(start,1500,1500,[&](const Tokens&,int,int) {
        now += 130ms;
        return mock(start);
    });
    check(r.expired && r.output && r.calls[0] == 1 && r.milliseconds == 130, "overrun stops additional calls");

    MaiaEngine prepared;
    int attempts = 0;
    auto cutoff = prepared.analyze(start,1500,1500,[&](const Tokens&,int,int) {
        if (++attempts == 2) throw BudgetReached{};
        return mock(start,0,{{"e2e4",std::log(3.f)},{"d2d4",0.0f}});
    });
    check(cutoff.expired && cutoff.output && cutoff.calls == std::array<int,4>{1,0,0,0},
          "provider preparation overrun counts only dispatched calls");
    if (cutoff.output) {
        const auto& moves = cutoff.output->ranked;
        check(close(moves[0].probability / moves[1].probability, 3.0), "retain measured root odds");
    }
}

void reconciliationAndErrors() {
    MaiaEngine engine(settings(1,0));
    auto tokens = encode(start);
    check(!engine.reconcile(tokens,nullptr),"no guessed side");
    check(engine.reconcile(tokens,&start)->toFEN() == start.toFEN(),"verified snapshot");
    const auto e4 = play(start,"e2e4"), e5 = play(e4,"e7e5");
    check(!engine.reconcile(tokens,&e4),"stale FEN rejected");
    tokens[89] = 0.25f;
    check(!engine.reconcile(tokens,&start),"corrupt replica");
    check(!engine.analyze(start,1500,1500,{}).output,"missing evaluator");
    const auto nullEval = [](const Tokens&,int,int) { return std::unique_ptr<Prediction>{}; };
    check(engine.analyze(start,1500,1500,nullEval).failed,"null output");
    check(engine.reconcile(encode(start),nullptr)->toFEN() == start.toFEN(),"poll reconciliation");
    check(engine.reconcile(encode(e4),nullptr)->toFEN() == e4.toFEN(),"unique legal successor preserves EP");
    check(!engine.reconcile(encode(e5),nullptr),"missed multiple plies fails closed");
    const auto nf3 = play(start,"g1f3");
    Board shortFen = nf3;
    shortFen.halfmove = 0;
    check(engine.reconcile(encode(nf3),&shortFen,false)->toFEN() == nf3.toFEN(),
          "four-field FEN recovers observed clocks");
    check(engine.reconcile(encode(nf3),&shortFen,true)->halfmove == 0,
          "explicit clock remains authoritative");
    auto invalid = start;
    invalid.sq[4] = EMPTY;
    check(!engine.reconcile(encode(invalid),&invalid),"invalid position");
    for (int fault : {1,2,3}) {
        int n = 0;
        auto result = engine.analyze(start,1500,1500,[&](const Tokens&,int,int) {
            auto p = mock(start);
            if (++n == fault) {
                if (fault == 1) p->valueLogits[0] = NAN;
                if (fault == 2) p->moveLogits.back() = INFINITY;
                if (fault == 3) throw std::runtime_error("prediction error");
            }
            return p;
        });
        check(result.failed && !result.output && !result.hit, "invalid inference never cached");
    }
    check(engine.plyCount()==0 && engine.occurrences(start.repetitionHash())==1,"failed retries do not advance");
    auto rejected = engine.analyze(start,1500,1500,[](const Tokens&,int,int) -> std::unique_ptr<Prediction> {
        throw InputRejected{};
    });
    check(rejected.failed && !rejected.output && rejected.calls[0] == 0, "failed preparation is not a model call");
}

void openings() {
    struct Case { const char *name,*band,*fen; };
    constexpr Case cases[]={
        {"Reti","A00-09","rnbqkbnr/ppp1pppp/8/3p4/8/5N2/PPPPPPPP/RNBQKB1R w KQkq - 0 2"},
        {"Bird","A00-09","rnbqkbnr/ppp1pppp/8/3p4/5P2/8/PPPPP1PP/RNBQKBNR w KQkq - 0 2"},
        {"Symmetrical","A10-39","rnbqkbnr/pp1ppppp/8/2p5/2P5/8/PP1PPPPP/RNBQKBNR w KQkq - 0 2"},
        {"KingsEnglish","A10-39","rnbqkbnr/pppp1ppp/8/4p3/2P5/8/PP1PPPPP/RNBQKBNR w KQkq - 0 2"},
        {"Trompowsky","A40-49","rnbqkb1r/pppppppp/5n2/6B1/3P4/8/PPP1PPPP/RN1QKBNR b KQkq - 2 2"},
        {"Benoni","A50-79","rnbqkb1r/pp3ppp/3p1n2/2pP4/8/2N5/PP2PPPP/R1BQKBNR w KQkq - 0 6"},
        {"Benko","A50-79","rnbqkb1r/p2ppppp/5n2/1ppP4/2P5/8/PP2PPPP/RNBQKBNR w KQkq - 0 4"},
        {"Stonewall","A80-99","rnbqkb1r/pp4pp/2p1pn2/3p1p2/2PP4/5NP1/PP2PPBP/RNBQK2R w KQkq - 0 6"},
        {"Leningrad","A80-99","rnbqk2r/ppppp1bp/5np1/5p2/2PP4/6P1/PP2PPBP/RNBQK1NR w KQkq - 2 5"},
        {"Scandinavian","B00-09","rnb1kbnr/ppp1pppp/8/3q4/8/8/PPPP1PPP/RNBQKBNR w KQkq - 0 3"},
        {"Alekhine","B00-09","rnbqkb1r/pppppppp/8/3nP3/8/8/PPPP1PPP/RNBQKBNR w KQkq - 1 3"},
        {"Pirc","B00-09","rnbqkb1r/ppp1pp1p/3p1np1/8/3PP3/2N5/PPP2PPP/R1BQKBNR w KQkq - 0 4"},
        {"Modern","B00-09","rnbqk1nr/ppppppbp/6p1/8/3PP3/8/PPP2PPP/RNBQKBNR w KQkq - 1 3"},
        {"Caro","B10-19","rnbqkbnr/pp2pppp/2p5/8/3PN3/8/PPP2PPP/R1BQKBNR b KQkq - 0 4"},
        {"ExchangeCaro","B10-19","rnbqkbnr/pp2pppp/8/3p4/3P4/8/PPP2PPP/RNBQKBNR w KQkq - 0 4"},
        {"Najdorf","B20-99","rnbqkb1r/1p2pppp/p2p1n2/8/3NP3/2N5/PPP2PPP/R1BQKB1R w KQkq - 0 6"},
        {"Dragon","B20-99","rnbqkb1r/pp2pp1p/3p1np1/8/3NP3/2N5/PPP2PPP/R1BQKB1R w KQkq - 0 6"},
        {"Sveshnikov","B20-99","r1bqkb1r/pp1p1ppp/2n2n2/4p3/3NP3/2N5/PPP2PPP/R1BQKB1R w KQkq - 0 6"},
        {"Alapin","B20-99","rnbqkbnr/pp1ppppp/8/2p5/4P3/2P5/PP1P1PPP/RNBQKBNR b KQkq - 0 2"},
        {"Hedgehog","B20-99","rnbqkbnr/5ppp/pp1pp3/8/3NP3/3B4/PPP2PPP/RNBQ1RK1 w kq - 0 7"},
        {"Maroczy","B20-99","r1bqkbnr/pp1ppp1p/2n3p1/8/2PNP3/8/PP3PPP/RNBQKB1R b KQkq - 0 5"},
        {"Advance","C00-19","rnbqkbnr/ppp2ppp/4p3/3pP3/3P4/8/PPP2PPP/RNBQKBNR b KQkq - 0 3"},
        {"Winawer","C00-19","rnbqk1nr/ppp2ppp/4p3/3p4/1b1PP3/2N5/PPP2PPP/R1BQKBNR w KQkq - 2 4"},
        {"Italian","C20-59","r1bqk1nr/pppp1ppp/2n5/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"},
        {"TwoKnights","C20-59","r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"},
        {"Scotch","C20-59","r1bqkbnr/pppp1ppp/2n5/8/3NP3/8/PPP2PPP/RNBQKB1R b KQkq - 0 4"},
        {"Petrov","C20-59","rnbqkb1r/pppp1ppp/5n2/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"},
        {"KingsGambit","C20-59","rnbqkbnr/pppp1ppp/8/4p3/4PP2/8/PPPP2PP/RNBQKBNR b KQkq - 0 2"},
        {"Damiano","C20-59","rnbqkbnr/pppp2pp/5p2/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 3"},
        {"Berlin","C60-99","r1bqkb1r/pppp1ppp/2n2n2/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"},
        {"Marshall","C60-99","r1bq1rk1/2p1bppp/p1n2n2/1p1pp3/4P3/1BP2N2/PP1P1PPP/RNBQR1K1 w - - 0 9"},
        {"London","D00-05","rnbqkbnr/ppp1pppp/8/3p4/3P1B2/8/PPP1PPPP/RN1QKBNR b KQkq - 1 2"},
        {"Jobava","D00-05","rnbqkb1r/ppp1pppp/5n2/3p4/3P1B2/2N5/PPP1PPPP/R2QKBNR b KQkq - 3 3"},
        {"Colle","D00-05","rnbqkb1r/ppp2ppp/4pn2/3p4/3P4/3BPN2/PPP2PPP/RNBQK2R b KQkq - 1 4"},
        {"Slav","D06-29","rnbqkbnr/pp2pppp/2p5/3p4/2PP4/8/PP2PPPP/RNBQKBNR w KQkq - 0 3"},
        {"QGA","D06-29","rnbqkbnr/ppp1pppp/8/8/2pP4/8/PP2PPPP/RNBQKBNR w KQkq - 0 3"},
        {"ExchangeQGD","D30-69","rnbqkb1r/ppp2ppp/5n2/3p4/3P4/2N5/PP2PPPP/R1BQKBNR w KQkq - 0 5"},
        {"Orthodox","D30-69","rnbqk2r/ppp1bppp/4pn2/3p2B1/2PP4/2N5/PP2PPPP/R2QKBNR w KQkq - 4 5"},
        {"Tarrasch","D30-69","rnbqkbnr/pp3ppp/4p3/2pp4/2PP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 0 4"},
        {"SemiSlav","D30-69","rnbqkb1r/pp3ppp/2p1pn2/3p4/2PP4/2N2N2/PP2PPPP/R1BQKB1R w KQkq - 0 5"},
        {"Grunfeld","D70-99","rnbqkb1r/ppp1pp1p/5np1/3p4/2PP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 0 4"},
        {"QID","E00-19","rnbqkb1r/p1pp1ppp/1p2pn2/8/2PP4/5N2/PP2PPPP/RNBQKB1R w KQkq - 0 4"},
        {"Catalan","E00-19","rnbqkb1r/ppp2ppp/4pn2/3p4/2PP4/6P1/PP2PP1P/RNBQKBNR w KQkq - 0 4"},
        {"Nimzo","E20-59","rnbqk2r/pppp1ppp/4pn2/8/1bPP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 2 4"},
        {"KID","E60-99","rnbqk2r/ppp1ppbp/3p1np1/8/2PPP3/2N5/PP3PPP/R1BQKBNR w KQkq - 0 5"},
        {"Locked","E60-99","rnbq1rk1/ppp2pbp/3p1np1/3Pp3/2P1P3/2N2N2/PP2BPPP/R1BQK2R b KQ - 0 7"},
        {"QGD","D30-69","rnbqk2r/ppp1bppp/4pn2/3p4/2PP4/2N2N2/PP2PPPP/R1BQKB1R w KQkq - 4 5"},
        {"Transposed","D30-69","rnbqk2r/ppp1bppp/4pn2/3p4/2PP4/2N2N2/PP2PPPP/R1BQKB1R w KQkq - 3 5"},
    };
    Map prior;
    for(const auto& test:cases) {
        const auto board=Board::fromFEN(test.fen);
        auto x=classify(board);
        if(std::string_view(test.band)!=x.band) std::cerr<<test.name<<" got "<<x.band<<'\n';
        check(board.validPosition() && std::string_view(x.band)==test.band,test.name);
        if(std::string_view(test.name)=="Transposed")
            check(x.zobrist==prior.zobrist && x.pawns==prior.pawns && x.plan==prior.plan,"L24 transposition");
        prior=x;
    }
    constexpr const char* structures[]={
        "4k3/8/8/8/3P4/8/8/4K3",
        "4k3/2p5/8/3p4/3P4/8/4P3/4K3",
        "4k3/8/pp1pp3/8/8/8/8/4K3",
        "4k3/8/3p4/4p3/4P3/8/8/4K3",
        "4k3/8/8/8/2P1P3/8/8/4K3",
        "4k3/8/8/8/3P1P2/2P1P3/8/4K3",
        "4k3/8/8/8/2PP4/8/8/4K3",
        "4k3/8/4p3/3pP3/3P4/8/8/4K3",
        "4k3/8/3p4/3Pp3/4P3/8/8/4K3",
        "4k3/8/3p4/2pP4/8/8/8/4K3",
        "4k3/8/8/8/1P6/8/8/4K3",
        "4k3/8/6p1/8/8/8/8/4K3"
    };
    int i=0;
    for(const auto* pieces:structures) {
        auto b=Board::fromFEN((std::string(pieces)+" w - - 0 15").c_str());
        ++i;
        check(int(classify(b).structure)==i,"L24 pawn skeleton");
    }
    const auto qgd=classify(Board::fromFEN(cases[36].fen));
    const auto caro=classify(Board::fromFEN(cases[14].fen));
    check(qgd.structure==Skeleton::Carlsbad && caro.structure==qgd.structure &&
          qgd.reversed!=caro.reversed,"L24 mirrored Carlsbad");
    check(classify(Board::fromFEN(cases[21].fen)).plan==Plan::Wing,"locked center");
    check(classify(play(play(start,"g1f3"),"d7d5")).plan==Plan::Open,"development lead");
    check(classify(Board::fromFEN("4k3/2p5/8/8/8/8/8/4K3 w - - 0 10")).plan==Plan::Weakness,
          "permanent weakness");
    auto m=move(start,"e2e4");
    check(planNudge(start,classify(start),m,1400,1,3)==0 &&
          planNudge(start,classify(start),m,1600,1,3)>0 &&
          planNudge(start,classify(start),m,1600,11,3)==0,"L24 repertoire window");
    auto kid=Board::fromFEN(cases[44].fen);
    auto h4=move(kid,"h2h4");
    check(planNudge(kid,classify(kid),h4,2600,9,0)>planNudge(kid,classify(kid),h4,2200,9,0),
          "L24 GM counterplan");
}

void mating() {
    struct Case { const char *name,*fen,*uci; int depth; };
    constexpr Case cases[]={
        {"Back-rank","6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 30","a1a8",1},
        {"Smothered","6rk/6pp/8/4N3/8/8/8/6K1 w - - 0 30","e5f7",1},
        {"Arabian","7k/8/5N2/8/8/8/6R1/6K1 w - - 0 30","g2g8",1},
        {"Anastasia","8/4N1pk/8/8/8/8/1K6/R7 w - - 0 30","a1h1",1},
        {"Boden","2kr4/3n4/8/8/2B2B2/8/8/6K1 w - - 0 30","c4a6",1},
        {"Opera","4k3/5p2/8/6B1/8/8/8/3R2K1 w - - 0 30","d1d8",1},
        {"Epaulette","3rkr2/Q7/4K3/8/8/8/8/8 w - - 0 30","a7e7",1},
        {"Hook","R7/6pk/6N1/5P2/8/8/8/6K1 w - - 0 30","a8h8",1},
        {"Morphy","7k/7p/8/8/8/8/5B2/4K1R1 w - - 0 30","f2d4",1},
        {"Dovetail","8/6p1/6kp/8/4K3/8/8/5Q2 w - - 0 30","f1f5",1},
        {"Swallow","8/5p1p/6k1/8/6K1/8/8/2Q5 w - - 0 30","c1g5",1},
        {"Smothered-2","4r2k/6pp/7N/3Q4/8/8/8/6K1 w - - 4 32","d5g8",2},
        {"Smothered-3","4r1k1/5Npp/8/3Q4/8/8/8/6K1 w - - 2 31","f7h6",3},
        {"Smothered-4","4r2k/6pp/8/3Q2N1/8/8/8/6K1 w - - 0 30","g5f7",4}
    };
    for(const auto& test:cases) {
        const auto b=Board::fromFEN(test.fen);
        check(b.validPosition() && b.makeMove(move(b,test.uci)).inCheck(),test.name);
        for(int elo:{600,1200,1800,2200}) {
            MaiaEngine e(settings(1,0));
            auto r=e.analyze(b,elo,elo,[&](const Tokens& t,int,int){
                return t==encode(b)?mock(b,0,{{test.uci,2.f}}):mock(b);
            });
            const int limit=elo<1200?1:elo<1800?2:elo<2200?3:4;
            if(!r.output || r.output->lines.front().forcedWin!=(limit>=test.depth)) std::cerr<<elo<<" ";
            check(r.output && r.output->lines.front().forcedWin==(limit>=test.depth),test.name);
        }
    }
}

void layers() {
    check(!routePrediction(0x642cc,false) && !routePrediction(0x642c8,true) &&
          routePrediction(0x642cc,true),"OFF / foreign caller pass-through");
    Candidate bounds;
    for(double v:{-1.,1.}) {
        bounds.nudges.fill(.06*v);
        bounds.clampBonus();
        check(close(bounds.bonus,.32*v),"shared clamp, both signs");
    }
    auto mid=start;
    mid.fullmove=13;
    auto mind=[&](int e,double v,Side s={},double dt=5,SessionStats stats={}){
        return context(mid,s,stats,dt,1,e,v,2,.31);
    };
    double previous=2;
    for(int e:{400,600,800,1000,1200,1400,1600,1800,2000,2200,2400,2600,2800,3200,3500}) {
        auto x=mind(e,.5);
        check(x.temperature<=previous && x.cutoff>=.88 && x.cutoff<=.96,"L6 L7 Elo response");
        previous=x.temperature;
        check(x.depth==(e<1200?1:e<1800?2:3) && stage(e)==(e<1500?1:e<2000?2:e<2500?3:4),"L3 L24 ceilings");
        MaiaEngine engine(settings(5,2));
        auto eval=[](const Tokens&,int,int){return mock(start);};
        auto result=engine.analyze(start,e,e,eval);
        check(result.output && result.output->lines.size()==4 &&
            (result.calls[3]?3:result.calls[2]?2:1)==x.depth,"L2 L3 actual depth");
        const auto& out=*result.output;
        check(std::any_of(out.lines.begin(),out.lines.end(),[&](const auto& c){
            return c.prior>=.015 && Board::moveToIndex(c.move)==Board::moveToIndex(out.ranked[0].move);
        }),"L2 gated pick");
        for(auto& c:out.lines)
            check(std::abs(c.bonus)<=.32 && !c.brilliant && !c.trick && !c.miss &&
                  std::abs(c.nudges[24])<=.06 && std::abs(c.nudges[18])<=.04 &&
                  std::abs(c.nudges[21])<=.05,"L1-24 quiet vetoes and clamps");
        check(out.ranked.front().probability<.1 && engine.analyze(start,e,e,eval).output==result.output,
              "L7 posterior and deterministic poll");
    }
    check(uniform64(1)==uniform64(1) && uniform64(2)!=uniform64(1),"L7 SplitMix seed");
    auto ref=MaiaEngine(settings(5,2)).analyze(start,2200,2200,[](const Tokens&,int,int){
        return mock(start,0,{{"e2e4",2.f},{"d2d4",0.f},{"c2c4",-3.f}});
    });
    check(ref.output && ref.output->mind.reflex && ref.calls[1]==1 && !ref.calls[2] &&
          ref.output->lines.size()==2 && std::string_view(ref.output->ranked[0].move.uci)=="e2e4",
          "L2 L11 reflex + prior floor");
    const auto base=mind(2200,.51);
    Side s;
    s.previous=.56;
    check(mind(2200,.51,s).focus==3 && mind(2200,.48).focus==3 &&
          mind(2200,.51,s).lambda>base.lambda,"L8 lock-in");
    s.previous.reset();
    s.predicted=.5;
    s.surprise=true;
    check(close(mind(2200,.51,s).temperature-base.temperature,.11) &&
          close(mind(2200,.51,{},1).temperature-base.temperature,.07),"L6 shock and fast cadence");
    check(mind(2200,.63,s).refute && !mind(600,.63,s).refute && !mind(2200,.63,s).shock,
          "L14 threshold and surprise exclusion");
    auto sharp=Board::fromFEN("4r1k1/5Npp/8/3Q4/8/8/8/6K1 w - - 2 31");
    s.predicted=.3;
    sharp=play(play(start,"e2e4"),"d7d5");
    auto checked=Board::fromFEN("4k3/8/8/8/8/8/4r3/4K3 w - - 0 30");
    check(context(checked,s,{},5,1,2200,.55,2,.8).limit==5 &&
          context(checked,s,{},5,1,1600,.55,2,.8).limit==4,"L14 sharp fifth slot");
    check(base.canMiss(.51,0) && !base.canMiss(.51,1) && !mind(1200,.51).canMiss(.51,0) &&
          !mind(2200,.44).canMiss(.44,0) && !mind(2200,.55,s).canMiss(.55,0),"L9 miss window");
    auto won=mind(2200,.72);
    check(won.convert && won.delta==.032 && won.lambda==12.5 && won.temperature<base.temperature,"L10 conversion");
    SessionStats stats;
    stats.complete(.14);
    stats.complete(.02);
    check(stats.games==2 && stats.meanLoss<.14 && stats.form>0 &&
          mind(2200,.51,{},5,stats).temperature<base.temperature,"L20 rolling WPL");
    for(int mode=0;mode<4;++mode) {
        Side reader;
        const auto a=move(start,"e2e4"), d=move(start,"d2d4");
        reader.forecast={{a,.6,0},{d,.012,0}};
        reader.read(mode==3?d:a,mode==0,mode==2);
        check(int(reader.profile())==mode && reader.forecast.empty(),"L19 four profiles");
    }
    MaiaEngine game(settings(2,0));
    auto e4=play(start,"e2e4"), d5=play(e4,"d7d5");
    auto eval=[&](const Tokens& t,int,int){
        if(t==encode(start)) return mock(start,0,{{"e2e4",2.f},{"d2d4",1.8f}});
        if(t==encode(e4)) return mock(e4,0,{{"e7e5",3.f},{"d7d5",-1.f}});
        return mock(start);
    };
    game.restore(stats);
    game.analyze(start,1600,1600,eval);
    game.analyze(e4,1600,1600,eval);
    check(std::string_view(game.observedQuality())=="Book" && !game.side(true).forecast.empty(),"L4 L22 observed move");
    auto d=game.analyze(d5,1600,1600,eval);
    check(d.output && d.output->mind.shock==2 && game.side(true).accuracy<.5 &&
          d.output->mind.effective==opponentElo(1600,game.side(true).accuracy),"L1 L6 reconciled opponent");
    check(game.analyze(d5,1600,1600,eval).hit && game.side(true).samples==1 &&
          game.session().games==2,"L19 L20 no poll pollution");
    game.analyze(start,1600,1600,eval);
    check(game.session().games==3 && !game.side(true).samples,"L20 game boundary");

    // A checking bishop offer with a natural recapture. Independently
    // vary the search evidence and sharpness to exercise both vetoes.
    const Board offer=play(play(play(e4,"e7e5"),"f1c4"),"b8c6");
    Analysis out;
    out.expected=.50;
    out.best=.60;
    out.mind=base;
    Side opponent;
    opponent.samples=4;
    opponent.pressure=.6;
    out.mind.opponent=opponent.profile();
    auto assess=[&](bool active,bool verified,int elo) {
        Candidate c;
        c.move=move(offer,"c4f7");
        c.prior=.12;
        c.entropy=2;
        c.one=.37;
        c.two=.63;
        c.three=.60;
        c.worst=.59;
        c.naturalReply=.67;
        c.verified=verified;
        c.opponent={{move(offer.makeMove(c.move),"e8f7"),1,0}};
        out.mind.sharp=active;
        out.mind.elo=elo;
        shape(offer,out,c,0,opponent,0,1);
        return c;
    };
    const auto yes=assess(true,true,2200), no=assess(false,true,2200), low=assess(true,false,600);
    check(yes.nudges[4]==.08 && yes.nudges[19]>0,"L4 L19 pressure/profile");
    check(yes.brilliant && yes.nudges[12]<=.1 && !no.brilliant && !low.brilliant &&
          !assess(true,false,2200).brilliant,"L12 genuine depth required");
    check(yes.trick && yes.nudges[13]<=.09 && !no.trick,"L13 quiet veto");
    check(!yes.nudges[17] && low.nudges[17]<0 && no.nudges[17]<low.nudges[17],"L17 counter threat");
    check(no.nudges[21]<0 && std::abs(no.nudges[21])<=.05,"L21 unsupported piece");
    Candidate c;
    c.move=move(sharp,"e4d5");
    out.mind=won;
    out.mind.style=Style::Grinder;
    out.mind.map=classify(sharp);
    out.expected=.75;
    shape(sharp,out,c,0,{},2,1);
    check(c.nudges[16]==-.14,"L16 avoid repetition");
    out.expected=.2;
    shape(sharp,out,c,0,{},2,1);
    check(c.nudges[16]==.14,"L16 draw save");
    out.mind=context(start,{},stats,5,1,2200,.72,2,.3);
    out.expected=.72;
    c=Candidate{};
    c.move=move(start,"g1f3");
    c.one=.73;
    Side reversing;
    reversing.last=Move{21,6,0};
    shape(start,out,c,1,reversing,0,1);
    check(c.nudges[5]>0 && c.nudges[10]>0 && c.nudges[15]>0 && c.nudges[16]==-.08,
          "L5 L10 L15 L16 style, safe development, shuffle");
}

void endings() {
    constexpr const char* positions[]={
        "7k/8/8/P7/8/8/8/4K3",
        "7k/8/8/P7/8/8/8/1N2K3",
        "7k/8/8/P7/8/8/8/2B1K3",
        "7k/8/8/P7/8/8/8/1R2K3",
        "7k/8/8/P7/8/8/8/3QK3",
        "7k/8/8/P7/8/8/8/1R1QK3"
    };
    int i=0;
    for(auto fen:positions) {
        auto b=Board::fromFEN((std::string(fen)+" w - - 1 51").c_str());
        auto map=classify(b);
        ++i;
        check(b.validPosition() && int(map.ending)==i,"L23 six endgame classes");
        auto push=move(b,"a5a6");
        auto child=b.makeMove(push);
        const auto score=[&](int elo){return technique(b,child,push,map.ending,elo,.71);};
        check(score(2200)>score(600) && score(2600)<=.06 && positional(b,child,push,.71)>0,
              "L18 L23 passed pawn tempo and Elo");
        if(i==4 || i==6) {
            auto rook=move(b,"b1a1");
            check(technique(b,b.makeMove(rook),rook,map.ending,2600,.71)>=.026*strength(2600),"L23 rook behind passer");
        }
    }
    auto test=start;
    test.fullmove=12;
    bool triggered=false;
    for(unsigned seed=1;seed<=32 && !triggered;++seed) {
        Settings cfg=settings(2,0);
        cfg.seed=seed;
        MaiaEngine engine(cfg);
        const auto e4=play(test,"e2e4");
        const auto eval=[&](const Tokens& t,int,int){
            if(t==encode(test)) return mock(test,0,{{"d2d4",.01f},{"e2e4",0.f}});
            return mock(start,t==encode(e4)?.23f:0.f);
        };
        const auto r=engine.analyze(test,2200,2200,eval);
        if(!r.output || !r.output->lines[1].miss || std::string_view(r.output->ranked[0].move.uci)!="e2e4")
            continue;
        triggered=r.output->lines[1].nudges[9]>0 && engine.side(true).misses==0;
        engine.analyze(e4,2200,2200,eval);
        check(engine.side(true).misses==1 && engine.side(true).focus==3,"L9 actual miss recovery");
    }
    check(triggered,"L9 seeded recoverable inaccuracy");
}

void pollCost() {
    MaiaEngine engine;
    int inferences = 0;
    const EvalFn eval = [&](const Tokens&,int,int) { ++inferences; return mock(start); };
    const auto initial = engine.analyze(start,1500,1500,eval);
    const int before = inferences;
    const auto began = Clock::now();
    int hits = 0;
    constexpr int polls = 10000;
    for (int i = 0; i < polls; ++i) {
        const auto r = engine.analyze(start,1500,1500,eval);
        if (r.hit && r.output == initial.output) ++hits;
    }
    const double elapsed = std::chrono::duration<double, std::milli>(Clock::now() - began).count();
    check(hits == polls && before == inferences && engine.plyCount() == 0, "cache microbenchmark");
    std::cout << "Engine cache: " << hits << " hits, " << inferences-before
              << " additional model calls, mean " << elapsed / polls << " ms\n";
}
} // namespace

int main() {
    const auto run = [](const char* label, void (*suite)()) {
        const int before = checks;
        suite();
        std::cout << label << " " << checks-before << " checks\n";
    };
    run("WDL and policy", wdlAndPolicy);
    run("Search depth", depth);
    run("Terminal and history", terminalAndHistory);
    run("Deadlines", deadlines);
    run("Reconciliation and failures", reconciliationAndErrors);
    run("Opening families and DNA", openings);
    run("Gated mating patterns", mating);
    run("Cognition", layers);
    run("Endgames and recovery", endings);
    run("Poll benchmark", pollCost);
    std::cout << checks << " checks, " << failures << " failures\n";
    return failures != 0;
}
