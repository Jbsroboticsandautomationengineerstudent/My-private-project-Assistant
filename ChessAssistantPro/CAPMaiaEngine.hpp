#pragma once
#include "CAPChessBoard.hpp"
#include <array>
#include <chrono>
#include <functional>
#include <memory>
#include <optional>
#include <unordered_map>

namespace cap {
using Tokens = std::array<float, Board::tokenCount>;
using Policy = std::array<float, Board::moveCount>;
using WDL = std::array<float, 3>;  // Loss, draw, win for the side to move.
using Clock = std::chrono::steady_clock;

struct Prediction {
    Policy moveLogits{};
    WDL valueLogits{};
};
using EvalFn = std::function<std::unique_ptr<Prediction>(const Tokens&, int, int)>;
using NowFn = std::function<Clock::time_point()>;
// A bridge may cross the deadline while preparing an input provider.
// Signal this before dispatch so the partial search and counts stay valid.
struct BudgetReached {};
struct InputRejected {};

struct Settings {
    std::chrono::milliseconds budget{125};
    int candidates = 5;
    int deepCandidates = 2;
    int eloLift = 100;
    double blend = 0.4;
    double valueWeight = 4.0;
};

inline std::optional<double> expectedScore(const WDL& logits) {
    for (float x : logits) if (!std::isfinite(x)) return std::nullopt;
    const double peak = *std::max_element(logits.begin(), logits.end());
    const double l = std::exp(logits[0] - peak);
    const double d = std::exp(logits[1] - peak);
    const double w = std::exp(logits[2] - peak);
    return (w + 0.5 * d) / (l + d + w);
}

// The host repeats the same 12 channels eight times. Hash the full bit
// representation, then verify equality to guard against collisions.
inline uint64_t placementHash(const Tokens& tokens) {
    uint64_t h = 14695981039346656037ULL;
    for (const float& x : tokens) {
        uint32_t bits;
        std::memcpy(&bits, &x, sizeof(bits));
        h = (h ^ bits) * 1099511628211ULL;
    }
    return h;
}

struct RankedMove {
    Move move{};
    double probability = 0;
    double logit = 0;
};

struct Candidate {
    Move move{};
    std::optional<double> one, two, three; // All values in root perspective.
    double entropy = 0;
    std::vector<RankedMove> opponent;
    Terminal terminal = Terminal::None;
    bool forcedLoss = false;
    bool forcedWin = false;
    std::optional<double> score() const {
        return three ? three : two ? two : one;
    }
};

struct Analysis {
    Terminal terminal = Terminal::None;
    double expected = 0;
    Prediction prediction;
    std::vector<RankedMove> ranked;
    std::vector<Candidate> lines;
};
struct Result {
    std::shared_ptr<const Analysis> output;
    std::array<int, 4> calls{};  // Root passes, then depths 1, 2 and 3.
    bool hit = false;
    bool expired = false;
    bool failed = false;
    double milliseconds = 0;
};

// One engine per stream of observed positions. The owner serializes access.
// Polls and hypothetical moves never add occurrences to the played history.
class MaiaEngine {
    Settings cfg;
    NowFn now;
    std::optional<Board> current;
    std::unordered_map<uint64_t, int> visits;
    size_t plies = 0;
    struct Entry {
        uint64_t hash;
        int self, opponent;
        std::shared_ptr<const Analysis> output;
    };
    std::vector<Entry> cache; // Bounded to the current observed history.

    static bool same(const Board& a, const Board& b) {
        return a.whiteToMove == b.whiteToMove && a.castling == b.castling &&
            a.epSquare == b.epSquare && a.halfmove == b.halfmove &&
            a.fullmove == b.fullmove && std::equal(a.sq, a.sq + 64, b.sq);
    }

    void observe(const Board& board) {
        if (current && same(*current, board)) return;
        bool successor = false;
        if (current) {
            for (const auto& move : current->generateLegalMoves()) {
                const Board after = current->makeMove(move);
                // Some FEN writers omit a non-capturable double-push target.
                if (same(after, board) ||
                    (board.epSquare < 0 && after.epSquare >= 0 &&
                     after.fullmove == board.fullmove && after.halfmove == board.halfmove &&
                     after.repetitionHash() == board.repetitionHash())) {
                    successor = true;
                    break;
                }
            }
        }
        if (!successor) reset(); // New game, takeback or missing sequence.
        else ++plies;
        current = board;
        ++visits[board.repetitionHash()];
        cache.clear();
    }

    static std::vector<RankedMove> rank(const std::vector<Move>& legal, const Policy& p) {
        std::vector<RankedMove> moves;
        moves.reserve(legal.size());
        for (const auto& m : legal) moves.push_back({m, 0, p[Board::moveToIndex(m)]});
        normalize(moves);
        return moves;
    }
    static void normalize(std::vector<RankedMove>& moves) {
        if (moves.empty()) return;
        std::sort(moves.begin(), moves.end(), [](const auto& a, const auto& b) {
            if (a.logit != b.logit) return a.logit > b.logit;
            return Board::moveToIndex(a.move) < Board::moveToIndex(b.move);
        });
        const double peak = moves.front().logit;
        double total = 0;
        for (auto& m : moves) {
            m.probability = std::exp(m.logit - peak);
            total += m.probability;
        }
        for (auto& m : moves) m.probability /= total;
    }

    struct Search {
        const MaiaEngine& engine;
        const EvalFn& evaluate;
        const Clock::time_point deadline;
        const int self, opponent;
        Result& result;
        std::unique_ptr<Tokens> buffer = std::make_unique<Tokens>();

        bool stop() {
            if (engine.now() >= deadline) result.expired = true;
            return result.failed || result.expired;
        }
        std::unique_ptr<Prediction> predict(const Board& board, int depth, int a, int b) {
            Board::encodeTokens(board, buffer->data());
            if (stop()) return nullptr;
            if (!evaluate) {
                result.failed = true;
                return nullptr;
            }
            ++result.calls[depth];
            std::unique_ptr<Prediction> p;
            try {
                p = evaluate(*buffer, a, b);
            } catch (const BudgetReached&) {
                --result.calls[depth];
                result.expired = true;
                return nullptr;
            } catch (const InputRejected&) {
                --result.calls[depth];
                result.failed = true;
                return nullptr;
            }
            if (!p || !expectedScore(p->valueLogits) ||
                !std::all_of(p->moveLogits.begin(), p->moveLogits.end(),
                             [](float v) { return std::isfinite(v); })) {
                result.failed = true;
                return nullptr;
            }
            return p;
        }
        // Only ancestors along this branch can contribute hypothetical repeats.
        Terminal terminal(const Board& b, const std::vector<Move>& legal,
                          std::initializer_list<const Board*> ancestors) const {
            const auto hash = b.repetitionHash();
            int n = engine.occurrences(hash) + 1;
            for (const auto* a : ancestors) if (a->repetitionHash() == hash) ++n;
            return b.terminal(n, legal);
        }
        static double outcome(Terminal t) {
            return t == Terminal::Checkmate ? 0.0 : 0.5;
        }

        void first(const Board& root, Analysis& out) {
            // Check all immediate mates, even outside the policy shortlist.
            for (const auto& ranked : out.ranked) {
                if (stop()) break;
                const Board child = root.makeMove(ranked.move);
                const auto legal = child.generateLegalMoves();
                const auto t = terminal(child, legal, {});
                if (t == Terminal::Checkmate) {
                    Candidate win;
                    win.move = ranked.move;
                    win.terminal = t;
                    win.one = 1.0;
                    win.forcedWin = true;
                    out.lines = {win};
                    return;
                }
                if (static_cast<int>(out.lines.size()) < engine.cfg.candidates) {
                    Candidate c;
                    c.move = ranked.move;
                    c.terminal = t;
                    if (t != Terminal::None) c.one = 1.0 - outcome(t);
                    out.lines.push_back(std::move(c));
                }
            }
            for (auto& c : out.lines) {
                if (stop()) break;
                if (c.one) continue;
                const Board child = root.makeMove(c.move);
                const auto p = predict(child, 1, opponent, self);
                if (!p) break;
                c.one = 1.0 - *expectedScore(p->valueLogits);
                c.opponent = rank(child.generateLegalMoves(), p->moveLogits);
                for (const auto& r : c.opponent)
                    if (r.probability > 0) c.entropy -= r.probability * std::log(r.probability);
            }
        }

        struct Reply {
            Board board;
            double weight, value;
            std::optional<Move> continuation;
        };
        void deepen(const Board& root, Candidate& c) {
            if (c.opponent.empty()) return;
            const Board child = root.makeMove(c.move);
            std::vector<Reply> replies;
            // A known mate against us overrides policy, including a rare reply.
            for (const auto& r : c.opponent) {
                if (stop()) return;
                const Board second = child.makeMove(r.move);
                if (second.inCheck() && second.generateLegalMoves().empty()) {
                    c.two = 0.0;
                    c.forcedLoss = true;
                    return;
                }
            }
            const size_t limit = std::min<size_t>(2, c.opponent.size());
            double sum = 0, weight = 0;
            for (size_t i = 0; i < limit; ++i) {
                if (stop()) break;
                const auto& r = c.opponent[i];
                const Board second = child.makeMove(r.move);
                const auto legal = second.generateLegalMoves();
                const auto t = terminal(second, legal, {&child});
                Reply reply{second, r.probability, outcome(t), std::nullopt};
                if (t == Terminal::None) {
                    const auto p = predict(second, 2, self, opponent);
                    if (!p) break;
                    reply.value = *expectedScore(p->valueLogits);
                    reply.continuation = rank(legal, p->moveLogits).front().move;
                }
                replies.push_back(reply);
                sum += reply.weight * reply.value;
                weight += reply.weight;
            }
            if (weight == 0) return;
            c.two = sum / weight;
            if (replies.size() != limit) return;
            bool allMate = replies.size() == c.opponent.size();
            for (const auto& reply : replies) {
                if (!reply.continuation) { allMate = false; continue; }
                if (stop()) return;
                const Board third = reply.board.makeMove(*reply.continuation);
                const auto legal = third.generateLegalMoves();
                const auto t = terminal(third, legal, {&child, &reply.board});
                double v = 1.0 - outcome(t);
                if (t != Terminal::Checkmate) allMate = false;
                if (t == Terminal::None) {
                    const auto p = predict(third, 3, opponent, self);
                    if (!p) return;
                    v = 1.0 - *expectedScore(p->valueLogits);
                }
                // A partial third ply retains completed second-ply values
                // for replies that could not be extended before the deadline.
                sum += reply.weight * (v - reply.value);
                c.three = std::clamp(sum / weight, 0.0, 1.0);
            }
            c.forcedWin = allMate;
        }

        void finish(Analysis& out) const {
            // Shift only moves with measured values. Unsearched moves retain
            // their relative policy. Forced results dominate the heuristic.
            bool hasWin = false;
            for (const auto& c : out.lines) hasWin |= c.forcedWin;
            double low = out.ranked.back().logit;
            const bool canAvoidLoss = std::any_of(out.ranked.begin(), out.ranked.end(),
                [&](const RankedMove& r) {
                    return std::none_of(out.lines.begin(), out.lines.end(), [&](const Candidate& c) {
                        return c.forcedLoss && Board::moveToIndex(c.move) == Board::moveToIndex(r.move);
                    });
                });
            for (auto& m : out.ranked) {
                const auto it = std::find_if(out.lines.begin(), out.lines.end(), [&](const Candidate& c) {
                    return Board::moveToIndex(c.move) == Board::moveToIndex(m.move);
                });
                if ((hasWin && (it == out.lines.end() || !it->forcedWin)) ||
                    (canAvoidLoss && it != out.lines.end() && it->forcedLoss)) {
                    m.logit = low - engine.cfg.valueWeight - 32.0;
                } else if (it != out.lines.end() && it->score()) {
                    m.logit += engine.cfg.valueWeight * (*it->score() - out.expected);
                }
            }
            normalize(out.ranked);
            auto& logits = out.prediction.moveLogits;
            logits.fill(-std::numeric_limits<float>::infinity());
            const double peak = out.ranked.front().logit;
            for (auto& m : out.ranked) {
                // Finite legal scores even at FP16 precision. Illegal entries
                // have exactly zero probability under softmax.
                const float z = static_cast<float>(std::max(-65504.0, m.logit - peak));
                logits[Board::moveToIndex(m.move)] = z;
                m.logit = z;
            }
            normalize(out.ranked);
        }

        std::shared_ptr<Analysis> run(const Board& b) {
            auto out = std::make_shared<Analysis>();
            const auto legal = b.generateLegalMoves();
            out->terminal = b.terminal(engine.occurrences(b.repetitionHash()), legal);
            if (out->terminal != Terminal::None) {
                out->expected = outcome(out->terminal);
                return out;
            }
            auto base = predict(b, 0, self, opponent);
            if (!base) return {};
            out->expected = *expectedScore(base->valueLogits);
            out->prediction.valueLogits = base->valueLogits;
            const int lifted = std::min(5000, self + engine.cfg.eloLift);
            if (lifted != self && engine.cfg.blend > 0) {
                const auto high = predict(b, 0, lifted, opponent);
                if (result.failed) return {};
                if (high) {
                    for (const auto& move : legal) {
                        const int i = Board::moveToIndex(move);
                        const double a = engine.cfg.blend;
                        base->moveLogits[i] = static_cast<float>(
                            (1 - a) * base->moveLogits[i] + a * high->moveLogits[i]);
                    }
                }
            }
            out->ranked = rank(legal, base->moveLogits);
            first(b, *out);
            for (size_t i = 0; i < out->lines.size() &&
                 i < static_cast<size_t>(engine.cfg.deepCandidates); ++i) {
                if (stop()) break;
                deepen(b, out->lines[i]);
                if (out->lines[i].forcedWin) break;
            }
            if (result.failed) return {};
            finish(*out);
            return out;
        }
    };

public:
    explicit MaiaEngine(Settings settings = {}, NowFn clock = Clock::now)
        : cfg(settings), now(std::move(clock)) {
        cfg.candidates = std::clamp(cfg.candidates, 1, 64);
        cfg.deepCandidates = std::clamp(cfg.deepCandidates, 0, cfg.candidates);
        cfg.eloLift = std::clamp(cfg.eloLift, 0, 5000);
        cfg.blend = std::isfinite(cfg.blend) ? std::clamp(cfg.blend, 0.0, 1.0) : 0.4;
        cfg.valueWeight = std::isfinite(cfg.valueWeight) ?
            std::clamp(cfg.valueWeight, 0.0, 32.0) : 4.0;
        cfg.budget = std::clamp(cfg.budget, std::chrono::milliseconds(0),
                                std::chrono::milliseconds(60000));
    }
    void reset() {
        current.reset();
        plies = 0;
        visits.clear();
        cache.clear();
    }
    size_t plyCount() const { return plies; }
    int occurrences(uint64_t hash) const {
        const auto it = visits.find(hash);
        return it == visits.end() ? 0 : it->second;
    }
    std::chrono::milliseconds budget() const { return cfg.budget; }

    // A captured FEN must match this request exactly. With no capture, only a
    // unique match among current and its legal successors is admissible.
    std::optional<Board> reconcile(const Tokens& tokens, const Board* snapshot,
                                   bool clocksProvided = true) const {
        const auto requested = placementHash(tokens);
        auto encoded = std::make_unique<Tokens>();
        auto matches = [&](const Board& b) {
            Board::encodeTokens(b, encoded->data());
            return placementHash(*encoded) == requested &&
                std::memcmp(encoded->data(), tokens.data(), sizeof(float) * tokens.size()) == 0;
        };
        if (snapshot) {
            if (!snapshot->validPosition() || !matches(*snapshot)) return std::nullopt;
            if (clocksProvided || !current) return *snapshot;
            // Four-field FEN has no clocks. Only carry forward counters from
            // an observed poll or a proven one-move continuation.
            auto withClocks = [&](const Board& known) -> std::optional<Board> {
                Board restored = *snapshot;
                restored.fullmove = known.fullmove;
                restored.halfmove = known.halfmove;
                Board comparable = known;
                if (restored.epSquare < 0 && known.epSquare >= 0 &&
                    known.repetitionHash() == restored.repetitionHash()) comparable.epSquare = -1;
                if (same(restored, comparable)) return restored;
                return std::nullopt;
            };
            if (auto poll = withClocks(*current)) return poll;
            for (const auto& m : current->generateLegalMoves())
                if (auto next = withClocks(current->makeMove(m))) return next;
            return *snapshot;
        }
        if (!current) return std::nullopt;
        std::optional<Board> match;
        if (matches(*current)) match = current;
        for (const auto& m : current->generateLegalMoves()) {
            const auto next = current->makeMove(m);
            if (matches(next)) {
                if (match) return std::nullopt;
                match = next;
            }
        }
        return match;
    }

    Result analyze(const Board& board, int self, int opponent, const EvalFn& evaluate,
                   std::optional<Clock::time_point> start = std::nullopt) {
        Result result;
        const auto began = start ? *start : now();
        const auto deadline = began + cfg.budget;
        if (!board.validPosition() || self < 0 || self > 5000 || opponent < 0 || opponent > 5000) {
            result.failed = true;
            return result;
        }
        observe(board);
        for (const auto& cached : cache) {
            if (cached.hash == board.hash() && cached.self == self && cached.opponent == opponent) {
                result.hit = true;
                result.output = cached.output;
                break;
            }
        }
        if (!result.hit) {
            try {
                Search search{*this, evaluate, deadline, self, opponent, result};
                result.output = search.run(board);
            } catch (...) {
                result.failed = true;
                result.output.reset();
            }
            if (result.output) {
                if (cache.size() == 8) cache.erase(cache.begin());
                cache.push_back({board.hash(), self, opponent, result.output});
            }
        }
        const auto end = now();
        result.expired |= end >= deadline;
        result.milliseconds = std::chrono::duration<double, std::milli>(end - began).count();
        return result;
    }
};
} // namespace cap
