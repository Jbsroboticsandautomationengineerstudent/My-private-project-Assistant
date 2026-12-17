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
            check(b == 1650 && (a == 1800 || a == 1900), "root rating pair");
            return mock(start, 0, {{"e2e4", a == 1800 ? 1.0f : 2.0f}, {"d2d4",0.9f}});
        }
        check(a == 1650 && b == 1800, "reply ratings reversed");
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
    check(out.ranked.front().probability < 0.86, "no fixed confidence");
    const double adjusted = 1.4 - 0.9 + 4 * (*out.lines[0].one - 0.5);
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
    auto result = engine.analyze(start,1600,1400,[&](const Tokens& t, int self, int opp) {
        if (t == encode(start)) return mock(start,0,{{"e2e4",3.0f}});
        if (t == encode(one)) return mock(one,0,{{"c7c5",2.0f},{"e7e5",2.0f}});
        if (t == encode(a) || t == encode(b)) {
            check(self == 1600 && opp == 1400, "second ply mover");
            if (t == encode(a)) return mock(a,std::log(4.f),{{"g1f3",3.0f}});
            return mock(b,0,{{"f1c4",3.0f}});
        }
        check(t == encode(a3) || t == encode(b3), "third move actually applied");
        check(self == 1400 && opp == 1600, "third ply mover");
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
        if (t == encode(root)) return mock(root,0,{{"h4g3",2.0f}});
        if (t == encode(first)) return mock(first,0,{{"h1g1",2.0f}});
        check(t == encode(second),"order of forced line");
        return mock(second,0,{{"g6b1",2.0f}});
    });
    check(mate.output && mate.output->lines.front().forcedWin &&
          mate.output->lines.front().three == 1.0 && mate.calls[3] == 0,"mate on third ply skips inference");
    const auto fools = play(play(start,"f2f3"),"e7e5");
    auto loss = engine.analyze(fools,2000,2000,[&](const Tokens& t,int,int) {
        if (t == encode(fools)) return mock(fools,0,{{"g2g4",20.0f}});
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
    auto r = engine.analyze(mate,1500,1500,eval);
    check(r.output && r.output->lines[0].one == 1 && r.calls[1] == 0 &&
          mate.makeMove(r.output->ranked.front().move).terminal() == Terminal::Checkmate,
          "mate in one outside shortlist");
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
    run("Poll benchmark", pollCost);
    std::cout << checks << " checks, " << failures << " failures\n";
    return failures != 0;
}
