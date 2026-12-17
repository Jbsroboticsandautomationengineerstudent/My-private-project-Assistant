#pragma once
#include "CAPPosition.hpp"
#include <array>
#include <chrono>
#include <functional>
#include <memory>
#include <optional>
#include <unordered_map>

namespace cap {
constexpr bool routePrediction(uintptr_t offset,bool enabled) {
    return offset==0x642cc && enabled;
}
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
    uint64_t seed = 1;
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

enum class Style { Attacker, Solid, Gambit, Chameleon, Grinder };
enum class Profile { Aggressive, Solid, Sharp, Erratic };
struct SessionStats {
    double meanLoss=0, form=0;
    unsigned games=0;
    void complete(double loss) {
        form=std::clamp(.75*form+.25*(meanLoss-loss),-.2,.2);
        meanLoss=games?.85*meanLoss+.15*loss:loss;
        ++games;
    }
};
struct Side {
    double accuracy=.5, pressure=0, checks=0, unusual=0;
    int samples=0, shock=0, focus=0, misses=0;
    std::optional<double> previous, predicted;
    bool surprise=false;
    Move last{64,64,0};
    std::vector<RankedMove> forecast;
    Profile profile() const {
        return unusual>.32 ? Profile::Erratic : checks>.2 && accuracy>.48 ? Profile::Sharp :
               pressure>.38 ? Profile::Aggressive : Profile::Solid;
    }
    void read(Move played,bool capture,bool check) {
        surprise=false;
        ++samples;
        const double a=1.0/std::min(8,samples);
        pressure+=a*(double(capture||check)-pressure);
        checks+=a*(double(check)-checks);
        for(const auto& m:forecast) if(Board::moveToIndex(m.move)==Board::moveToIndex(played)) {
            surprise=m.probability<.04;
            const double relative=m.probability/std::max(1e-12,forecast.front().probability);
            accuracy+=.15*(relative-accuracy);
            unusual+=a*(double(surprise)-unusual);
            break;
        }
        forecast.clear();
    }
};
struct Mind {
    Map map;
    Style style{};
    Profile opponent{};
    int elo=0, effective=0, depth=0, limit=0, focus=0, shock=0, ply=0;
    double entropy=0, temperature=1, delta=0, lambda=0, cutoff=0, divergence=0;
    bool refute=false, reflex=false, convert=false, sharp=false, opening=false, defending=false, squeezing=false;
    bool canMiss(double v,int misses) const {
        return elo>=1800 && ply>=14 && map.ending==Ending::None && v>=.46 && v<=.64 &&
               !refute && !focus && !reflex && misses<(elo>=2200?1:2);
    }
    const char* phase() const {
        return map.ending!=Ending::None ? "END" : opening ? "OPN" : defending ? "DEF" :
               map.opposite || map.exposed ? "ATK" : squeezing ? "SQUEEZE" : "MID";
    }
    const char* state() const {
        return refute?"REFUTE":reflex?"REFLEX":convert?"CONVERT":focus?"FOCUS":shock?"SHOCK":"NORMAL";
    }
};
inline int opponentElo(int elo,double accuracy) {
    return std::clamp(static_cast<int>(std::lround(elo+(accuracy-.5)*320)),600,2600);
}
inline Mind context(const Board& b,const Side& s,const SessionStats& stats,double interval,
                    uint64_t salt,int elo,double value,double entropy,double top) {
    Mind x;
    x.map=classify(b);
    x.elo=elo;
    x.ply=2*(std::min(1000,b.fullmove)-1)+!b.whiteToMove;
    x.style=static_cast<Style>(salt%5);
    x.opponent=s.profile();
    x.effective=opponentElo(elo,s.accuracy);
    const double scale=strength(elo);
    x.entropy=entropy;
    x.depth=elo<1200?1:elo<1800?2:3;
    x.refute=s.predicted && value-*s.predicted>=.09+.09*(1-scale);
    x.reflex=top>=.72 && !x.refute;
    x.sharp=x.map.tension>=5 || b.inCheck() || (x.map.opposite && x.map.exposed);
    x.limit=elo>=2000 && x.refute && x.sharp?5:4;
    x.opening=x.ply<=14 && x.map.ending==Ending::None &&
        !(x.refute && (x.map.plan!=Plan::Develop || x.map.tension>=3));
    x.focus=((s.previous && *s.previous-value>=.04) || (value>=.38 && value<=.49))?3:s.focus;
    x.shock=(s.surprise && s.predicted && std::abs(value-*s.predicted)<.09)?2:s.shock;
    x.convert=value>=.68;
    x.defending=value<.44;
    x.squeezing=value>=.5 && value<=.67;
    x.delta=x.convert?.032:std::max(.025,.145-.09*scale-.015*(x.focus>0)-.022*x.refute);
    x.lambda=x.convert?12.5:3+6*scale+(x.focus>0?1:0)+(x.refute?2:0);
    x.temperature=std::clamp(1.08-.24*scale+.035*(entropy-2)+.11*(x.shock>0)+
        .07*(interval<2.2)-.06*(x.focus>0)-.06*x.convert+std::clamp(-stats.form*.2,-.04,.04),.7,1.35);
    x.cutoff=.96-.08*scale;
    return x;
}


struct Candidate {
    double prior=0, lift=1, worst=1, loss=0, bonus=0;
    int times=0;
    std::optional<double> naturalReply;
    bool verified=false, brilliant=false, trick=false, miss=false;
    std::array<double,25> nudges{};
    void clampBonus() {
        double sum=0;
        for(double n:nudges) sum+=n;
        bonus=std::clamp(sum,-.32,.32);
    }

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
    Mind mind{};
    Move raw{};
    double best=0;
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

inline void shape(const Board& b,const Analysis& out,Candidate& c,double meanH,
          const Side& s,int visits,uint64_t salt) {
    auto& n=c.nudges;
    const auto& x=out.mind;
    const int self=x.elo;
    const auto m=c.move;
    const Board child=b.makeMove(m);
    const bool us=b.whiteToMove, capture=b.sq[m.to]!=EMPTY, check=child.inCheck();
    const int t=pieceType(b.sq[m.from]), to=Board::relativeSquare(m.to,us);
    const double v=out.expected, scale=strength(self);
    if(!c.opponent.empty()) {
        const double pressure=std::clamp((c.entropy-meanH)*.10,-.06,.08);
        n[4]=pressure;
        const bool volatilePlayer=x.opponent==Profile::Erratic || x.opponent==Profile::Aggressive;
        if(s.samples) n[19]=pressure*(volatilePlayer?.12:-.08);
        const auto& r=c.opponent.front();
        const Board response=child.makeMove(r.move);
        const bool forcing=response.inCheck() || child.sq[r.move.to] ||
            (response.motifs(r.move.to,!us)&Board::Fork);
        const bool sac=child.isAttacked(m.to,!us) && r.move.to==m.to && t>=2 &&
            pieceType(b.sq[m.to])<t && (!child.isAttacked(m.to,us) || pieceType(child.sq[r.move.from])<t);
        if(self>=1600 && x.sharp && v>.35 && v<.68 && c.verified && c.three &&
           c.prior>=(self>=2000?.025:.04) && c.loss<=.012 && forcing &&
           ((sac && check) || (c.lift>=1.65 && (check || capture)))) {
            n[12]=.10*scale;
            c.brilliant=true;
        }
        if(!x.convert && (x.sharp || v<=.35) && c.prior>=.06 && c.naturalReply && c.two &&
            c.worst>=out.best-.03 && r.probability>=.30 && *c.naturalReply-v>=.12) {
            n[13]=std::min(.09,(v<=.35?.085:.06)*scale*(volatilePlayer?1.06:1));
            c.trick=true;
        }
        if(!c.brilliant && r.probability>=.35 && forcing && c.one && *c.one<v-.08)
            n[17]=-.06*scale;
    }
    const bool safe=!child.isAttacked(m.to,!us) || child.isAttacked(m.to,us);
    if(x.map.tension>=2 && capture && safe)
        n[5]=(v>=.62 || x.map.ending!=Ending::None)?.02:v<=.42?-.015:0;
    if(x.style==Style::Gambit && x.sharp && !capture && safe && c.entropy>meanH) n[5]+=.006;
    if(x.style==Style::Grinder && capture && safe) n[5]+=.009;
    if(x.style==Style::Solid && safe && !check) n[5]+=.008;
    if((x.style==Style::Attacker || x.style==Style::Gambit) && x.sharp && check && safe)
        n[5]+=.009;
    if(x.convert && safe && (capture || (c.entropy<meanH && c.one))) n[10]=.024;
    if(x.opening) {
        if((t==2 || t==3) && Board::relativeSquare(m.from,us)<8) n[15]=.02;
        if(us && (to==27 || to==28) && t==1) n[15]+=.012;
    } else if(x.map.ending==Ending::None) {
        if(v<.44 && child.kingShelter(us)>b.kingShelter(us)) n[15]=.026;
        else if((x.map.opposite || x.map.exposed) && safe && range(m.to,b.findKing(!us))<=2)
            n[15]=.018;
        else if(v>=.50 && v<=.67 && safe && child.attackCount(Board::relativeSquare(35,us),us)>b.attackCount(Board::relativeSquare(35,us),us))
            n[15]=.015;
    }
    if(x.style==Style::Chameleon) n[15]*=1.12;
    c.times=visits;
    if(c.times>=2) n[16]=v>=.6?-.14:v<=.25?.14:0;
    else if(v>=.48 && s.last.to==m.from && s.last.from==m.to) n[16]=-.08;
    n[18]=positional(b,child,m,v);
    const unsigned flags=child.motifs(m.to,us);
    if(!c.brilliant && (flags & (Board::Hanging|Board::Trapped))) n[21]=-.05*scale;
    else if(x.sharp && safe && (flags&(Board::Fork|Board::Pin|Board::Skewer|Board::Discovered|
               Board::DoubleCheck|Board::BackRank|Board::FFile|Board::Exposed))) n[21]=.025*scale;
    n[23]=technique(b,child,m,x.map.ending,self,v);
    n[24]=planNudge(b,x.map,m,self,x.opening?x.ply:15,static_cast<int>((salt>>8)%4));
}



// One engine per stream of observed positions. The owner serializes access.
// Polls and hypothetical moves never add occurrences to the played history.
class MaiaEngine {
    Settings cfg;
    NowFn now;
    std::optional<Board> current;
    std::unordered_map<uint64_t, int> visits;
    size_t plies = 0;
    SessionStats stats;
    Side sides[2];
    uint64_t salt=0;
    std::optional<Clock::time_point> lastMove;
    double interval=5, gameLoss=0;
    unsigned samples=0;
    bool completed=false;
    std::shared_ptr<const Analysis> observation;
    const char* observed="-";

    void complete() {
        if (!completed && samples) stats.complete(gameLoss/samples);
        completed=true;
    }
    void played(const Board& before,Move move,const Board& after,Clock::time_point time) {
        auto& us=sides[before.whiteToMove];
        auto& them=sides[after.whiteToMove];
        const bool capture=before.sq[move.to]!=EMPTY ||
            (pieceType(before.sq[move.from])==1 && move.to==before.epSquare);
        them.read(move,capture,after.inCheck());
        if(lastMove && time>*lastMove)
            interval+=.3*(std::chrono::duration<double>(time-*lastMove).count()-interval);
        lastMove=time;
        observed="-";
        us.last=move;
        us.predicted.reset();
        us.forecast.clear();
        if(observation && observation->terminal==Terminal::None) {
            const auto& out=*observation;
            us.previous=out.expected;
            us.focus=std::max(0,out.mind.focus-1);
            us.shock=std::max(0,out.mind.shock-1);
            for(const auto& c:out.lines) if(Board::moveToIndex(c.move)==Board::moveToIndex(move)) {
                us.forecast=c.opponent;
                us.predicted=c.one;
                if(c.score()) {
                    observed=c.brilliant?"Brilliant":c.loss>.20?"Blunder":c.loss>.07?"Miss":
                        out.mind.opening?"Book":c.loss<.001?"Best":c.loss<.025?"Excellent":"Good";
                    gameLoss+=c.loss;
                    ++samples;
                }
                if(c.miss && !out.ranked.empty() &&
                    Board::moveToIndex(out.ranked.front().move)==Board::moveToIndex(move)) {
                    ++us.misses;
                    us.focus=3;
                }
                break;
            }
        }
        observation.reset();
        ++plies;
        ++visits[after.repetitionHash()];
    }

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

    void observe(const Board& board,Clock::time_point time) {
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
                    played(*current,move,board,time);
                    successor = true;
                    break;
                }
            }
        }
        if (!successor) {
            // Only a return to the initial setup or observed terminal is
            // evidence of a completed game. Never score arbitrary FEN jumps.
            if(current && board.fullmove==1 && board.whiteToMove && board.castling==15) complete();
            reset();
            ++visits[board.repetitionHash()];
        }
        current = board;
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

        // Verify only gated moves. Deeper board-only branches are proof of
        // forcing checks, never a source of new root candidates.
        unsigned nodes=0;
        bool net(const Board& child,int remaining) {
            if(stop() || ++nodes>500 || !child.inCheck()) return false;
            const auto replies=child.generateLegalMoves();
            if(replies.empty()) return true;
            if(remaining<2 || child.halfmove>=100 || child.insufficientMaterial() ||
               engine.occurrences(child.repetitionHash())>=2) return false;
            for(auto r:replies) {
                if(stop() || nodes>500) return false;
                const auto next=child.makeMove(r);
                if(next.halfmove>=100 || engine.occurrences(next.repetitionHash())>=2) return false;
                bool found=false;
                for(auto m:next.generateLegalMoves()) {
                    if(stop() || nodes>500) return false;
                    const Board c=next.makeMove(m);
                    if(c.inCheck() && net(c,remaining-1)) {found=true;break;}
                }
                if(!found) return false;
            }
            return true;
        }
        void first(const Board& root, Analysis& out) {
            const auto& x=out.mind;
            for(auto& c:out.lines) {
                if(stop()) break;
                const Board child=root.makeMove(c.move);
                const auto legal=child.generateLegalMoves();
                c.terminal=terminal(child,legal,{});
                if(c.terminal!=Terminal::None) {
                    c.one=1-outcome(c.terminal);
                    c.forcedWin=c.terminal==Terminal::Checkmate;
                    c.worst=*c.one;
                    continue;
                }
                // Visible immediate mate threat is also checked for reflex moves.
                if(x.reflex || self>=1200) for(const auto& r:legal) {
                    if(stop()) break;
                    const auto reply=child.makeMove(r);
                    if(reply.inCheck() && reply.generateLegalMoves().empty()) {
                        c.forcedLoss=true;
                        c.two=0;
                        c.worst=0;
                        break;
                    }
                }
                if(c.forcedLoss) continue;
                const auto p=predict(child,1,opponent,self);
                if(!p) break;
                c.one=1-*expectedScore(p->valueLogits);
                c.worst=*c.one;
                c.opponent=rank(legal,p->moveLogits);
                for(const auto& r:c.opponent)
                    if(r.probability>0) c.entropy-=r.probability*std::log(r.probability);
                if(x.reflex && &c==&out.lines.front() && *c.one>=out.expected-.12) return;
            }
        }

        struct Reply {
            Board board;
            double weight, value;
            std::optional<Move> continuation;
        };
        void deepen(const Board& root, Candidate& c,int depth) {
            if (c.opponent.empty()) return;
            const Board child = root.makeMove(c.move);
            std::vector<Reply> replies;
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
                if(i==0) c.naturalReply=c.worst=reply.value;
                c.worst=std::min(c.worst,reply.value);
                replies.push_back(reply);
                sum += reply.weight * reply.value;
                weight += reply.weight;
            }
            if (weight == 0) return;
            c.two = sum / weight;
            if (depth<3 || replies.size() != limit) return;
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
                c.worst=std::min(c.worst,v);
                sum += reply.weight * (v - reply.value);
                c.three = std::clamp(sum / weight, 0.0, 1.0);
            }
            c.verified = std::all_of(replies.begin(),replies.end(),[](const Reply& r) {
                return r.continuation.has_value();
            });
            c.forcedWin = allMate;
        }

        void finish(const Board& b,Analysis& out,const std::vector<RankedMove>& raw) const {
            auto& x=out.mind;
            double mean=0;
            int count=0;
            bool win=false, safe=false;
            for(const auto& c:out.lines) {
                if(c.score()) out.best=std::max(out.best,*c.score());
                if(!c.opponent.empty()) { mean+=c.entropy; ++count; }
                win|=c.forcedWin;
                safe|=!c.forcedLoss;
            }
            if(count) mean/=count;
            const auto& side=engine.sides[b.whiteToMove];
            const uint64_t key=x.map.zobrist^engine.salt;
            const double wave=std::sin(.37*x.ply+6.28*uniform64(engine.salt));
            const bool relax=!win && std::none_of(out.lines.begin(),out.lines.end(),[](const Candidate& c){return c.forcedLoss;}) && x.canMiss(out.expected,side.misses) && wave>.66;
            std::vector<RankedMove> pool;
            for(size_t i=0;i<out.lines.size();++i) {
                Candidate& c=out.lines[i];
                auto& r=out.ranked[i];
                if(c.score()) c.loss=std::max(0.,out.best-*c.score());
                if(!result.expired && !x.reflex && engine.now()<deadline) {
                    shape(b,out,c,mean,side,engine.occurrences(b.makeMove(c.move).repetitionHash()),engine.salt);
                    if(relax && c.loss>=.025 && c.loss<=.070 && !c.forcedLoss && !c.brilliant) {
                        c.miss=true;
                        c.nudges[9]=.06*wave;
                    }
                    c.clampBonus();
                }
                r.logit+=c.bonus-x.lambda*std::max(0.,c.loss-x.delta);
                if((!win || c.forcedWin) && (!safe || !c.forcedLoss)) pool.push_back(r);
            }
            if(x.reflex || result.expired) x.temperature=1;
            const double temp=x.temperature;
            for(auto& r:pool) r.logit/=temp;
            normalize(pool);
            double mass=0;
            size_t n=0;
            while(n<pool.size() && (n<2 || mass<x.cutoff)) mass+=pool[n++].probability;
            double draw=uniform64(key)*mass;
            size_t pick=0;
            if(!x.reflex && !result.expired && !win)
                while(pick+1<n && (draw-=pool[pick].probability)>0) ++pick;
            // The UI reads argmax. If we sampled a lower-ranked move, pool
            // only the leading probabilities that would outrank it. Keep
            // their combined mass and every other probability unchanged.
            auto& moves=out.ranked;
            const int index=Board::moveToIndex(pool[pick].move);
            normalize(moves);
            size_t chosen=0;
            while(Board::moveToIndex(moves[chosen].move)!=index) ++chosen;
            const double peak=moves.front().logit;
            double combined=std::exp((moves[chosen].logit-peak)/temp);
            size_t above=0;
            while(above<chosen) {
                const double p=std::exp((moves[above].logit-peak)/temp);
                if(p<=combined/(above+1)) break;
                combined+=p;
                ++above;
            }
            const double level=temp*std::log(combined/(above+1));
            auto& logits=out.prediction.moveLogits;
            logits.fill(-std::numeric_limits<float>::infinity());
            for(size_t i=0;i<moves.size();++i) {
                auto& m=moves[i];
                const double relative=i<above?0:(m.logit-peak-level)/temp;
                const float z=i==chosen?0.f:static_cast<float>(std::clamp(relative,-65504.,-.0001));
                logits[Board::moveToIndex(m.move)]=z;
                m.logit=z;
            }
            normalize(moves);
            for(const auto& r:raw) for(const auto& m:moves)
                if(Board::moveToIndex(r.move)==Board::moveToIndex(m.move))
                    x.divergence+=.5*std::abs(m.probability-r.probability);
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
            const auto raw=rank(legal,base->moveLogits);
            out->raw=raw.front().move;
            const int lift=static_cast<int>(40+100*strength(self));
            const int lifted=std::min(5000,self+lift);
            auto high=lifted==self?nullptr:predict(b,0,lifted,opponent);
            if(result.failed) return {};
            if(high) for(const auto& m:legal) {
                const int i=Board::moveToIndex(m);
                base->moveLogits[i]=static_cast<float>(.6*base->moveLogits[i]+.4*high->moveLogits[i]);
            }
            const auto stronger=high?rank(legal,high->moveLogits):raw;
            out->ranked=rank(legal,base->moveLogits);
            double h=0;
            for(const auto& r:out->ranked) if(r.probability>0) h-=r.probability*std::log(r.probability);
            auto& x=out->mind;
            x=context(b,engine.sides[b.whiteToMove],engine.stats,engine.interval,engine.salt,
                      self,out->expected,h,out->ranked.front().probability);
            for(const auto& m:out->ranked) {
                if(m.probability<.015 || int(out->lines.size())>=std::min(engine.cfg.candidates,x.limit)) break;
                Candidate c;
                c.move=m.move;
                c.prior=m.probability;
                auto prob=[&](const auto& sorted) {
                    for(const auto& r:sorted)
                        if(Board::moveToIndex(m.move)==Board::moveToIndex(r.move)) return r.probability;
                    return 0.;
                };
                c.lift=prob(stronger)/std::max(.01,prob(raw));
                out->lines.push_back(std::move(c));
            }
            if(out->lines.empty()) return {};
            first(b,*out);
            auto& top=out->lines.front();
            if(top.forcedLoss || (top.one && *top.one<out->expected-.12)) x.reflex=false;
            if(x.depth>=2 && (!x.reflex || (top.one && b.makeMove(top.move).inCheck() && !top.forcedWin))) {
                for(auto& c:out->lines) {
                    if(x.reflex && &c!=&top) break;
                    if(stop()) break;
                    if(c.terminal!=Terminal::None || c.forcedLoss) continue;
                    if(net(b.makeMove(c.move),self>=2200?4:self>=1800?3:2)) {
                        c.forcedWin=true;
                        c.one=c.worst=1;
                        break;
                    }
                }
                for(size_t i=0;i<out->lines.size() && i<size_t(engine.cfg.deepCandidates);++i) {
                    if(x.reflex || stop() || out->lines[i].forcedWin) break;
                    deepen(b,out->lines[i],x.depth);
                }
            }
            if(result.failed) return {};
            finish(b,*out,raw);
            return out;
        }
    };

public:
    explicit MaiaEngine(Settings settings = {}, NowFn clock = Clock::now)
        : cfg(settings), now(std::move(clock)) {
        cfg.candidates = std::clamp(cfg.candidates, 1, 64);
        cfg.deepCandidates = std::clamp(cfg.deepCandidates, 0, cfg.candidates);
        cfg.budget = std::clamp(cfg.budget, std::chrono::milliseconds(0),
                                std::chrono::milliseconds(60000));
    }
    void reset() {
        sides[0]=sides[1]=Side{};
        lastMove.reset();
        interval=5;
        gameLoss=0;
        samples=0;
        completed=false;
        observation.reset();
        observed="-";
        salt=mix64(cfg.seed ^ stats.games);
        current.reset();
        plies = 0;
        visits.clear();
        cache.clear();
    }
    const Side& side(bool white) const { return sides[white]; }
    SessionStats session() const { return stats; }
    void restore(SessionStats s) { stats=s; reset(); }
    const char* observedQuality() const { return observed; }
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
        observe(board,began);
        for (const auto& cached : cache) {
            if (cached.hash == board.hash() && cached.self == self && cached.opponent == opponent) {
                result.hit = true;
                result.output = cached.output;
                break;
            }
        }
        if (!result.hit) {
            try {
                Search search{*this, evaluate, deadline, self, opponentElo(self,sides[board.whiteToMove].accuracy), result};
                result.output = search.run(board);
            } catch (...) {
                result.failed = true;
                result.output.reset();
            }
            if (result.output) {
                if (cache.size() == 14) cache.erase(cache.begin());
                cache.push_back({board.hash(), self, opponent, result.output});
            }
        }
        observation=result.output;
        if(observation && observation->terminal!=Terminal::None) complete();
        const auto end = now();
        result.expired |= end >= deadline;
        result.milliseconds = std::chrono::duration<double, std::milli>(end - began).count();
        return result;
    }
};
} // namespace cap
