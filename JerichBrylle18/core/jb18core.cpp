// JerichBrylle 18 - calculation core (D-41)
// ------------------------------------------------------------------
// The same calculation he does in jb18_calc.py, written in C++ so he can see much further in the
// same thinking time. Nothing here chooses his move: it only answers the question his personality
// asks - "how good is each of my moves, looked at deeply?" - and returns a score per move. His
// tolerance window, the Jerich Gambit, his openings, moods, blinks, traps and clock stay in Python.
//
// Same evaluation (PeSTO tables + his endgame knowledge), same search ideas (iterative deepening,
// principal-variation search, null move, late-move reductions, futility, killers/history,
// aspiration, check extension, SEE-filtered quiescence, a transposition table kept for the game).
//
// Protocol (one command per line on stdin, answers on stdout):
//   newgame
//   score <window_cp> <max_depth> <ms> fen <6 FEN fields> [moves <uci> ...]
//       -> result <depth> <nodes> <seldepth> <uci> <score> <uci> <score> ...
//   stop                (asynchronous: ends the current calculation, last finished depth is kept)
//   perft <depth> fen <6 FEN fields>   -> perft <nodes>
//   quit
// Build: g++ -O2 -std=c++17 -pthread jb18core.cpp -o jb18core
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#include <algorithm>
#include <cctype>
#include <cstdlib>

#include "tables.h"

typedef uint64_t U64;
enum { WHITE = 0, BLACK = 1 };
enum { EMPTY = 0, PAWN = 1, KNIGHT = 2, BISHOP = 3, ROOK = 4, QUEEN = 5, KING = 6 };
static const int MATE = 30000;
static const int INF = 1000000;
static const int SEE_VAL[7] = {0, 100, 320, 330, 500, 900, 20000};

#if defined(_MSC_VER)
#include <intrin.h>
static inline int lsb(U64 b) { unsigned long i; _BitScanForward64(&i, b); return (int)i; }
static inline int msb(U64 b) { unsigned long i; _BitScanReverse64(&i, b); return (int)i; }
static inline int popc(U64 b) { return (int)__popcnt64(b); }
#else
static inline int lsb(U64 b) { return __builtin_ctzll(b); }
static inline int msb(U64 b) { return 63 - __builtin_clzll(b); }
static inline int popc(U64 b) { return __builtin_popcountll(b); }
#endif
static inline int pop_lsb(U64 &b) { int s = lsb(b); b &= b - 1; return s; }

// ------------------------------------------------------------------ tables
static U64 KNIGHT_ATT[64], KING_ATT[64], PAWN_ATT[2][64], RAY[8][64];
static int PST_MG[2][7][64], PST_EG[2][7][64];
static U64 ZPIECE[2][7][64], ZSIDE, ZCASTLE[16], ZEP[8];
static U64 PASSED[2][64], FILE_BB[8];
static int CASTLE_MASK[64];
static const int DIRS[8] = {8, -8, 1, -1, 9, 7, -7, -9};  // N S E W NE NW SE SW
static const bool POSITIVE[8] = {true, false, true, false, true, true, false, false};

static U64 rng_state = 0x9E3779B97F4A7C15ULL;
static U64 rnd64() {  // splitmix64
    U64 z = (rng_state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static void init_tables() {
    for (int s = 0; s < 64; s++) {
        int f = s & 7, r = s >> 3;
        U64 k = 0, n = 0;
        for (int df = -1; df <= 1; df++)
            for (int dr = -1; dr <= 1; dr++) {
                if (!df && !dr) continue;
                int ff = f + df, rr = r + dr;
                if (ff >= 0 && ff < 8 && rr >= 0 && rr < 8) k |= 1ULL << (rr * 8 + ff);
            }
        const int kn[8][2] = {{1, 2}, {2, 1}, {2, -1}, {1, -2}, {-1, -2}, {-2, -1}, {-2, 1}, {-1, 2}};
        for (auto &d : kn) {
            int ff = f + d[0], rr = r + d[1];
            if (ff >= 0 && ff < 8 && rr >= 0 && rr < 8) n |= 1ULL << (rr * 8 + ff);
        }
        KING_ATT[s] = k;
        KNIGHT_ATT[s] = n;
        PAWN_ATT[WHITE][s] = 0;
        PAWN_ATT[BLACK][s] = 0;
        if (r < 7) {
            if (f > 0) PAWN_ATT[WHITE][s] |= 1ULL << (s + 7);
            if (f < 7) PAWN_ATT[WHITE][s] |= 1ULL << (s + 9);
        }
        if (r > 0) {
            if (f > 0) PAWN_ATT[BLACK][s] |= 1ULL << (s - 9);
            if (f < 7) PAWN_ATT[BLACK][s] |= 1ULL << (s - 7);
        }
        const int df8[8] = {0, 0, 1, -1, 1, -1, 1, -1}, dr8[8] = {1, -1, 0, 0, 1, 1, -1, -1};
        for (int d = 0; d < 8; d++) {
            U64 ray = 0;
            int ff = f + df8[d], rr = r + dr8[d];
            while (ff >= 0 && ff < 8 && rr >= 0 && rr < 8) {
                ray |= 1ULL << (rr * 8 + ff);
                ff += df8[d];
                rr += dr8[d];
            }
            RAY[d][s] = ray;
        }
    }
    for (int f = 0; f < 8; f++) FILE_BB[f] = 0x0101010101010101ULL << f;
    for (int s = 0; s < 64; s++) {
        int f = s & 7, r = s >> 3;
        U64 span = FILE_BB[f] | (f > 0 ? FILE_BB[f - 1] : 0) | (f < 7 ? FILE_BB[f + 1] : 0);
        U64 aw = 0, ab = 0;
        for (int rr = r + 1; rr < 8; rr++) aw |= 0xFFULL << (8 * rr);
        for (int rr = 0; rr < r; rr++) ab |= 0xFFULL << (8 * rr);
        PASSED[WHITE][s] = span & aw;
        PASSED[BLACK][s] = span & ab;
    }
    for (int pt = 1; pt <= 6; pt++)
        for (int s = 0; s < 64; s++) {
            PST_MG[WHITE][pt][s] = MG_VAL[pt] + MG_T[pt][s ^ 56];
            PST_EG[WHITE][pt][s] = EG_VAL[pt] + EG_T[pt][s ^ 56];
            PST_MG[BLACK][pt][s] = MG_VAL[pt] + MG_T[pt][s];
            PST_EG[BLACK][pt][s] = EG_VAL[pt] + EG_T[pt][s];
        }
    for (int c = 0; c < 2; c++)
        for (int pt = 0; pt < 7; pt++)
            for (int s = 0; s < 64; s++) ZPIECE[c][pt][s] = rnd64();
    ZSIDE = rnd64();
    for (int i = 0; i < 16; i++) ZCASTLE[i] = rnd64();
    for (int i = 0; i < 8; i++) ZEP[i] = rnd64();
    for (int s = 0; s < 64; s++) CASTLE_MASK[s] = 15;
    CASTLE_MASK[0] = 15 & ~2;   // a1: white queenside
    CASTLE_MASK[7] = 15 & ~1;   // h1: white kingside
    CASTLE_MASK[4] = 15 & ~3;   // e1
    CASTLE_MASK[56] = 15 & ~8;  // a8
    CASTLE_MASK[63] = 15 & ~4;  // h8
    CASTLE_MASK[60] = 15 & ~12; // e8
}

static inline U64 slide(int d, int s, U64 occ) {
    U64 a = RAY[d][s];
    U64 bl = a & occ;
    if (bl) {
        int b = POSITIVE[d] ? lsb(bl) : msb(bl);
        a ^= RAY[d][b];
    }
    return a;
}
static inline U64 rook_att(int s, U64 occ) { return slide(0, s, occ) | slide(1, s, occ) | slide(2, s, occ) | slide(3, s, occ); }
static inline U64 bishop_att(int s, U64 occ) { return slide(4, s, occ) | slide(5, s, occ) | slide(6, s, occ) | slide(7, s, occ); }

// ------------------------------------------------------------------ moves
// move = from | to<<6 | promo<<12 | flags<<15  (flags: 1 castle, 2 en passant, 4 double push)
typedef uint32_t Move;
static inline int mfrom(Move m) { return m & 63; }
static inline int mto(Move m) { return (m >> 6) & 63; }
static inline int mpromo(Move m) { return (m >> 12) & 7; }
static inline int mflags(Move m) { return (m >> 15) & 7; }
static inline Move mk(int f, int t, int p = 0, int fl = 0) { return f | (t << 6) | (p << 12) | (fl << 15); }

static std::string sq_name(int s) { std::string r; r += char('a' + (s & 7)); r += char('1' + (s >> 3)); return r; }
static std::string move_uci(Move m) {
    std::string r = sq_name(mfrom(m)) + sq_name(mto(m));
    if (mpromo(m)) r += " pnbrqk"[mpromo(m)];
    return r;
}

struct Undo {
    U64 key;
    int captured, castling, ep, halfmove, mg, eg, ph;
};

struct Board {
    U64 pcs[2][7];
    U64 occ[2], all;
    int sq[64];  // 0 empty, else color*8 + type
    int side, castling, ep, halfmove;
    U64 key;
    int mg, eg, ph;  // White's view, incremental
    std::vector<U64> hist;  // keys of earlier positions (game + search path)

    void clear() {
        memset(pcs, 0, sizeof(pcs));
        occ[0] = occ[1] = all = 0;
        for (int i = 0; i < 64; i++) sq[i] = 0;
        side = WHITE; castling = 0; ep = -1; halfmove = 0; key = 0; mg = eg = ph = 0;
        hist.clear();
    }
    inline int color_at(int s) const { return sq[s] >> 3; }
    inline int type_at(int s) const { return sq[s] & 7; }
    void put(int c, int pt, int s) {
        pcs[c][pt] |= 1ULL << s; occ[c] |= 1ULL << s; all |= 1ULL << s;
        sq[s] = c * 8 + pt; key ^= ZPIECE[c][pt][s];
        int sg = c == WHITE ? 1 : -1;
        mg += sg * PST_MG[c][pt][s]; eg += sg * PST_EG[c][pt][s]; ph += PHASE_INC[pt];
    }
    void remove(int s) {
        int c = color_at(s), pt = type_at(s);
        pcs[c][pt] &= ~(1ULL << s); occ[c] &= ~(1ULL << s); all &= ~(1ULL << s);
        sq[s] = 0; key ^= ZPIECE[c][pt][s];
        int sg = c == WHITE ? 1 : -1;
        mg -= sg * PST_MG[c][pt][s]; eg -= sg * PST_EG[c][pt][s]; ph -= PHASE_INC[pt];
    }
    U64 full_key() const {
        U64 k = key ^ ZCASTLE[castling];
        if (ep >= 0) k ^= ZEP[ep & 7];
        if (side == BLACK) k ^= ZSIDE;
        return k;
    }
    bool set_fen(const std::vector<std::string> &f) {
        clear();
        if (f.size() < 4) return false;
        int r = 7, c = 0;
        for (char ch : f[0]) {
            if (ch == '/') { r--; c = 0; continue; }
            if (ch >= '1' && ch <= '8') { c += ch - '0'; continue; }
            int col = isupper(ch) ? WHITE : BLACK;
            const char *pcs_s = "pnbrqk";
            const char *p = strchr(pcs_s, tolower(ch));
            if (!p) return false;
            put(col, int(p - pcs_s) + 1, r * 8 + c);
            c++;
        }
        side = f[1] == "w" ? WHITE : BLACK;
        castling = 0;
        for (char ch : f[2]) {
            if (ch == 'K') castling |= 1;
            if (ch == 'Q') castling |= 2;
            if (ch == 'k') castling |= 4;
            if (ch == 'q') castling |= 8;
        }
        ep = (f[3] == "-") ? -1 : (f[3][0] - 'a') + 8 * (f[3][1] - '1');
        halfmove = f.size() > 4 ? atoi(f[4].c_str()) : 0;
        return true;
    }
    bool attacked(int s, int by) const {
        if (PAWN_ATT[by ^ 1][s] & pcs[by][PAWN]) return true;
        if (KNIGHT_ATT[s] & pcs[by][KNIGHT]) return true;
        if (KING_ATT[s] & pcs[by][KING]) return true;
        if (bishop_att(s, all) & (pcs[by][BISHOP] | pcs[by][QUEEN])) return true;
        if (rook_att(s, all) & (pcs[by][ROOK] | pcs[by][QUEEN])) return true;
        return false;
    }
    inline int king_sq(int c) const { return pcs[c][KING] ? lsb(pcs[c][KING]) : -1; }
    inline bool in_check() const { int k = king_sq(side); return k >= 0 && attacked(k, side ^ 1); }

    void gen(std::vector<Move> &mv, bool caps_only) const {
        int us = side, them = side ^ 1;
        U64 own = occ[us], enemy = occ[them];
        // pawns
        U64 pw = pcs[us][PAWN];
        int fwd = us == WHITE ? 8 : -8;
        int start_rank = us == WHITE ? 1 : 6, promo_rank = us == WHITE ? 6 : 1;
        while (pw) {
            int s = pop_lsb(pw);
            int r = s >> 3;
            int t = s + fwd;
            bool promo = r == promo_rank;
            if (t >= 0 && t < 64 && !(all & (1ULL << t))) {
                if (promo) {
                    mv.push_back(mk(s, t, QUEEN));
                    if (!caps_only) { mv.push_back(mk(s, t, KNIGHT)); mv.push_back(mk(s, t, ROOK)); mv.push_back(mk(s, t, BISHOP)); }
                } else if (!caps_only) {
                    mv.push_back(mk(s, t));
                    int t2 = t + fwd;
                    if (r == start_rank && !(all & (1ULL << t2))) mv.push_back(mk(s, t2, 0, 4));
                }
            }
            U64 at = PAWN_ATT[us][s] & enemy;
            while (at) {
                int t3 = pop_lsb(at);
                if (promo) {
                    mv.push_back(mk(s, t3, QUEEN));
                    if (!caps_only) { mv.push_back(mk(s, t3, KNIGHT)); mv.push_back(mk(s, t3, ROOK)); mv.push_back(mk(s, t3, BISHOP)); }
                } else mv.push_back(mk(s, t3));
            }
            if (ep >= 0 && (PAWN_ATT[us][s] & (1ULL << ep))) mv.push_back(mk(s, ep, 0, 2));
        }
        U64 target = caps_only ? enemy : ~own;
        for (int pt = KNIGHT; pt <= KING; pt++) {
            U64 b = pcs[us][pt];
            while (b) {
                int s = pop_lsb(b);
                U64 a;
                switch (pt) {
                    case KNIGHT: a = KNIGHT_ATT[s]; break;
                    case BISHOP: a = bishop_att(s, all); break;
                    case ROOK: a = rook_att(s, all); break;
                    case QUEEN: a = bishop_att(s, all) | rook_att(s, all); break;
                    default: a = KING_ATT[s];
                }
                a &= target;
                while (a) mv.push_back(mk(s, pop_lsb(a)));
            }
        }
        if (!caps_only) {  // castling (standard chess)
            if (us == WHITE) {
                if ((castling & 1) && !(all & 0x60ULL) && type_at(7) == ROOK && !attacked(4, BLACK) && !attacked(5, BLACK) && !attacked(6, BLACK))
                    mv.push_back(mk(4, 6, 0, 1));
                if ((castling & 2) && !(all & 0x0EULL) && type_at(0) == ROOK && !attacked(4, BLACK) && !attacked(3, BLACK) && !attacked(2, BLACK))
                    mv.push_back(mk(4, 2, 0, 1));
            } else {
                if ((castling & 4) && !(all & 0x6000000000000000ULL) && type_at(63) == ROOK && !attacked(60, WHITE) && !attacked(61, WHITE) && !attacked(62, WHITE))
                    mv.push_back(mk(60, 62, 0, 1));
                if ((castling & 8) && !(all & 0x0E00000000000000ULL) && type_at(56) == ROOK && !attacked(60, WHITE) && !attacked(59, WHITE) && !attacked(58, WHITE))
                    mv.push_back(mk(60, 58, 0, 1));
            }
        }
    }

    // returns false (and undoes) if the move leaves the mover's king in check
    bool make(Move m, Undo &u) {
        u.key = key; u.castling = castling; u.ep = ep; u.halfmove = halfmove; u.mg = mg; u.eg = eg; u.ph = ph;
        u.captured = 0;
        hist.push_back(full_key());
        int f = mfrom(m), t = mto(m), fl = mflags(m), pr = mpromo(m);
        int us = side, pt = type_at(f);
        halfmove++;
        if (fl & 2) {  // en passant
            int cs = us == WHITE ? t - 8 : t + 8;
            u.captured = PAWN;
            remove(cs);
            halfmove = 0;
        } else if (sq[t]) {
            u.captured = type_at(t);
            remove(t);
            halfmove = 0;
        }
        remove(f);
        put(us, pr ? pr : pt, t);
        if (pt == PAWN) halfmove = 0;
        if (fl & 1) {  // castling: move the rook
            if (t == 6) { remove(7); put(us, ROOK, 5); }
            else if (t == 2) { remove(0); put(us, ROOK, 3); }
            else if (t == 62) { remove(63); put(us, ROOK, 61); }
            else if (t == 58) { remove(56); put(us, ROOK, 59); }
        }
        castling &= CASTLE_MASK[f] & CASTLE_MASK[t];
        ep = (fl & 4) ? (f + t) / 2 : -1;
        side ^= 1;
        int k = king_sq(us);
        if (k >= 0 && attacked(k, side)) { unmake(m, u); return false; }
        return true;
    }
    void unmake(Move m, const Undo &u) {
        side ^= 1;
        int f = mfrom(m), t = mto(m), fl = mflags(m), pr = mpromo(m);
        int us = side;
        int pt = pr ? PAWN : type_at(t);
        if (fl & 1) {
            if (t == 6) { remove(5); put(us, ROOK, 7); }
            else if (t == 2) { remove(3); put(us, ROOK, 0); }
            else if (t == 62) { remove(61); put(us, ROOK, 63); }
            else if (t == 58) { remove(59); put(us, ROOK, 56); }
        }
        remove(t);
        put(us, pt, f);
        if (fl & 2) put(us ^ 1, PAWN, us == WHITE ? t - 8 : t + 8);
        else if (u.captured) put(us ^ 1, u.captured, t);
        key = u.key; castling = u.castling; ep = u.ep; halfmove = u.halfmove; mg = u.mg; eg = u.eg; ph = u.ph;
        hist.pop_back();
    }
    void make_null(Undo &u) {
        u.key = key; u.castling = castling; u.ep = ep; u.halfmove = halfmove; u.mg = mg; u.eg = eg; u.ph = ph;
        hist.push_back(full_key());
        ep = -1; side ^= 1; halfmove++;
    }
    void unmake_null(const Undo &u) {
        side ^= 1; ep = u.ep; halfmove = u.halfmove; key = u.key; castling = u.castling;
        hist.pop_back();
    }
    bool repetition() const {  // the current position occurred before (two-fold) since the last irreversible move
        U64 k = full_key();
        int n = (int)hist.size();
        int lim = std::max(0, n - halfmove);
        for (int i = n - 2; i >= lim; i -= 2)
            if (hist[i] == k) return true;
        return false;
    }
    bool insufficient() const {
        if (pcs[0][PAWN] | pcs[1][PAWN] | pcs[0][ROOK] | pcs[1][ROOK] | pcs[0][QUEEN] | pcs[1][QUEEN]) return false;
        int minors = popc(pcs[0][KNIGHT] | pcs[1][KNIGHT] | pcs[0][BISHOP] | pcs[1][BISHOP]);
        if (minors <= 1) return true;
        if (!(pcs[0][KNIGHT] | pcs[1][KNIGHT])) {
            U64 b = pcs[0][BISHOP] | pcs[1][BISHOP];
            const U64 LIGHT = 0x55AA55AA55AA55AAULL;
            if (!(b & LIGHT) || !(b & ~LIGHT)) return true;
        }
        return false;
    }
};

// ------------------------------------------------------------------ evaluation (same as jb18_calc.evaluate)
static inline int kdist(int a, int b) { return std::max(abs((a & 7) - (b & 7)), abs((a >> 3) - (b >> 3))); }
static inline int center_dist(int s) {
    int f = s & 7, r = s >> 3;
    return std::max(3 - f, f - 4) + std::max(3 - r, r - 4);
}
static inline int taper_white(const Board &b) {
    int ph = std::min(24, std::max(0, b.ph));
    int s = b.mg * ph + b.eg * (24 - ph);
    // floor division like Python's //
    return s >= 0 ? s / 24 : -((-s + 23) / 24);
}
static inline int pfloor(int a, int d) { return a >= 0 ? a / d : -((-a + d - 1) / d); }

// ---- his deeper judgment (D-42): king safety, piece activity, pawn structure, loose pieces -------
// Weights were fitted to how real games actually ended (positions from 20k rated human games),
// not copied from any engine. With all weights zero the evaluation is exactly the old one.
enum {
    F_DOUBLED, F_ISOLATED, F_PROTECTED, F_PASSED1, F_PASSED2, F_PASSED3, F_PASSED4, F_PASSED5, F_PASSED6,
    F_BPAIR, F_ROOK_OPEN, F_ROOK_SEMI, F_MOB_N, F_MOB_B, F_MOB_R, F_MOB_Q,
    F_KATT_N, F_KATT_B, F_KATT_R, F_KATT_Q, F_KATT_UNITS2, F_SHELTER_HOLE, F_KING_OPEN,
    F_OUTPOST, F_PAWN_THREAT, F_HANGING, NF
};
static int W_MG[NF], W_EG[NF];
#include "weights.h"

static inline U64 pawn_attacks_bb(U64 p, int c) {
    const U64 NOT_A = 0xFEFEFEFEFEFEFEFEULL, NOT_H = 0x7F7F7F7F7F7F7F7FULL;
    if (c == WHITE) return ((p << 7) & NOT_H) | ((p << 9) & NOT_A);
    return ((p >> 9) & NOT_H) | ((p >> 7) & NOT_A);
}

// feature counts for one colour (positive = good for that colour unless the weight says otherwise)
static void side_features(const Board &b, int c, int f[NF]) {
    for (int i = 0; i < NF; i++) f[i] = 0;
    int en = c ^ 1;
    U64 my_p = b.pcs[c][PAWN], en_p = b.pcs[en][PAWN];
    U64 my_patt = pawn_attacks_bb(my_p, c), en_patt = pawn_attacks_bb(en_p, en);
    U64 own = b.occ[c];
    for (int fl = 0; fl < 8; fl++) {
        int n = popc(my_p & FILE_BB[fl]);
        if (!n) continue;
        if (n > 1) f[F_DOUBLED] += n - 1;
        U64 adj = (fl > 0 ? FILE_BB[fl - 1] : 0) | (fl < 7 ? FILE_BB[fl + 1] : 0);
        if (!(my_p & adj)) f[F_ISOLATED] += n;
    }
    f[F_PROTECTED] = popc(my_p & my_patt);
    U64 pw = my_p;
    while (pw) {
        int sq = pop_lsb(pw);
        if (PASSED[c][sq] & en_p) continue;
        int rr = c == WHITE ? (sq >> 3) : 7 - (sq >> 3);
        if (rr >= 1 && rr <= 6) f[F_PASSED1 + rr - 1]++;
    }
    if (popc(b.pcs[c][BISHOP]) >= 2) f[F_BPAIR] = 1;
    int ek = b.king_sq(en);
    U64 ezone = ek >= 0 ? (KING_ATT[ek] | (1ULL << ek)) : 0;
    U64 safe = ~own & ~en_patt;
    int units = 0, attackers = 0;
    for (int pt = KNIGHT; pt <= QUEEN; pt++) {
        U64 bb = b.pcs[c][pt];
        while (bb) {
            int sq = pop_lsb(bb);
            U64 a;
            switch (pt) {
                case KNIGHT: a = KNIGHT_ATT[sq]; break;
                case BISHOP: a = bishop_att(sq, b.all); break;
                case ROOK: a = rook_att(sq, b.all); break;
                default: a = bishop_att(sq, b.all) | rook_att(sq, b.all);
            }
            f[F_MOB_N + pt - KNIGHT] += popc(a & safe);
            int z = popc(a & ezone);
            if (z) {
                f[F_KATT_N + pt - KNIGHT] += z;
                attackers++;
                units += z * (pt == KNIGHT ? 2 : pt == BISHOP ? 2 : pt == ROOK ? 3 : 5);
            }
            if (pt == ROOK) {
                U64 fm = FILE_BB[sq & 7];
                if (!(fm & my_p)) { if (!(fm & en_p)) f[F_ROOK_OPEN]++; else f[F_ROOK_SEMI]++; }
            }
            if ((pt == KNIGHT || pt == BISHOP)) {
                int rr = c == WHITE ? (sq >> 3) : 7 - (sq >> 3);
                U64 adjfront = PASSED[c][sq] & ~FILE_BB[sq & 7];
                if (rr >= 3 && rr <= 5 && (my_patt & (1ULL << sq)) && !(adjfront & en_p)) f[F_OUTPOST]++;
            }
        }
    }
    if (attackers >= 2 && b.pcs[c][QUEEN]) f[F_KATT_UNITS2] = units * units / 8;
    int k = b.king_sq(c);
    if (k >= 0) {
        int kf = k & 7, kr = k >> 3;
        for (int ff = std::max(0, kf - 1); ff <= std::min(7, kf + 1); ff++) {
            U64 front = FILE_BB[ff] & (c == WHITE ? (~0ULL << (8 * (kr + 1 > 7 ? 7 : kr + 1))) : (kr > 0 ? (~0ULL >> (8 * (8 - kr))) : 0));
            if (!(my_p & front)) f[F_SHELTER_HOLE]++;
        }
        if (!(FILE_BB[kf] & my_p)) f[F_KING_OPEN] = 1;
    }
    U64 mine = own & ~my_p & ~b.pcs[c][KING];
    f[F_PAWN_THREAT] = popc(mine & en_patt);
    U64 m2 = mine;
    while (m2) {
        int sq = pop_lsb(m2);
        if (b.attacked(sq, en) && !b.attacked(sq, c)) f[F_HANGING]++;
    }
}

static int extra_white(const Board &b) {  // tuned terms, White's view, tapered
    int fw[NF], fb[NF];
    side_features(b, WHITE, fw);
    side_features(b, BLACK, fb);
    int ph = std::min(24, std::max(0, b.ph));
    long mg = 0, eg = 0;
    for (int i = 0; i < NF; i++) { int d = fw[i] - fb[i]; mg += (long)W_MG[i] * d; eg += (long)W_EG[i] * d; }
    long s = mg * ph + eg * (24 - ph);
    return (int)(s >= 0 ? s / 24 : -((-s + 23) / 24));
}
static bool g_use_extra = true;

static int evaluate(const Board &b) {
    int s = taper_white(b);
    if (g_use_extra) s += extra_white(b);
    if (b.ph > 7) return (b.side == WHITE ? s : -s) + 10;
    int npm[2];
    for (int c = 0; c < 2; c++)
        npm[c] = 320 * popc(b.pcs[c][KNIGHT]) + 330 * popc(b.pcs[c][BISHOP]) + 500 * popc(b.pcs[c][ROOK]) + 900 * popc(b.pcs[c][QUEEN]);
    for (int c = 0; c < 2; c++) {
        int en = c ^ 1;
        int ek = b.king_sq(en);
        if (npm[en] || ek < 0) continue;
        int best_run = 0;
        U64 pw = b.pcs[c][PAWN];
        while (pw) {
            int sq = pop_lsb(pw);
            if (PASSED[c][sq] & b.pcs[en][PAWN]) continue;
            int rr = c == WHITE ? (sq >> 3) : 7 - (sq >> 3);
            int prom = (sq & 7) + (c == WHITE ? 56 : 0);
            int dist = 7 - rr - (rr == 1 ? 1 : 0);
            int tempo = b.side == c ? 0 : 1;
            if (dist < kdist(ek, prom) - tempo) best_run = std::max(best_run, 500 + 20 * rr);
        }
        s += (c == WHITE ? 1 : -1) * best_run;
    }
    int strong = s > 0 ? WHITE : BLACK, weak = strong ^ 1;
    if (!b.pcs[strong][PAWN] && npm[strong] - npm[weak] < 400) {
        s = pfloor(s, 8);
    } else if (npm[0] == 330 && npm[1] == 330 && popc(b.pcs[0][BISHOP] | b.pcs[1][BISHOP]) == 2 &&
               popc(b.all & ~(b.pcs[0][PAWN] | b.pcs[1][PAWN] | b.pcs[0][KING] | b.pcs[1][KING])) == 2) {
        const U64 LIGHT = 0x55AA55AA55AA55AAULL;
        if (bool(b.pcs[0][BISHOP] & LIGHT) != bool(b.pcs[1][BISHOP] & LIGHT)) s = pfloor(s, 2);
    }
    int kw = b.king_sq(weak), ks = b.king_sq(strong);
    if (npm[weak] == 0 && !b.pcs[weak][PAWN] && npm[strong] >= 500 && kw >= 0 && ks >= 0) {
        int bonus = 10 * center_dist(kw) + 4 * (7 - kdist(kw, ks));
        s += strong == WHITE ? bonus : -bonus;
    }
    return (b.side == WHITE ? s : -s) + 10;
}

// ------------------------------------------------------------------ static exchange
static U64 attackers_to(const Board &b, int s, U64 occ) {
    return (PAWN_ATT[BLACK][s] & b.pcs[WHITE][PAWN]) | (PAWN_ATT[WHITE][s] & b.pcs[BLACK][PAWN]) |
           (KNIGHT_ATT[s] & (b.pcs[0][KNIGHT] | b.pcs[1][KNIGHT])) | (KING_ATT[s] & (b.pcs[0][KING] | b.pcs[1][KING])) |
           (bishop_att(s, occ) & (b.pcs[0][BISHOP] | b.pcs[1][BISHOP] | b.pcs[0][QUEEN] | b.pcs[1][QUEEN])) |
           (rook_att(s, occ) & (b.pcs[0][ROOK] | b.pcs[1][ROOK] | b.pcs[0][QUEEN] | b.pcs[1][QUEEN]));
}
static int see(const Board &b, Move m) {
    int f = mfrom(m), t = mto(m);
    int gain[32], d = 0;
    U64 occ = b.all;
    int victim = (mflags(m) & 2) ? PAWN : b.type_at(t);
    gain[0] = SEE_VAL[victim];
    int attacker = b.type_at(f);
    int side = b.color_at(f);
    occ &= ~(1ULL << f);
    if (mflags(m) & 2) occ &= ~(1ULL << (side == WHITE ? t - 8 : t + 8));
    U64 att = attackers_to(b, t, occ) & occ;
    side ^= 1;
    while (true) {
        d++;
        gain[d] = SEE_VAL[attacker] - gain[d - 1];
        U64 mine = att & b.occ[side];
        if (!mine) break;
        int pt;
        U64 bb = 0;
        for (pt = PAWN; pt <= KING; pt++) { bb = mine & b.pcs[side][pt]; if (bb) break; }
        if (pt == KING && (att & b.occ[side ^ 1])) break;  // king cannot capture into a defended square
        int s2 = lsb(bb);
        occ &= ~(1ULL << s2);
        att = attackers_to(b, t, occ) & occ;
        attacker = pt;
        side ^= 1;
        if (d >= 30) break;
    }
    while (--d) gain[d - 1] = -std::max(-gain[d - 1], gain[d]);
    return gain[0];
}

// ------------------------------------------------------------------ search
struct TTEntry { U64 key; int16_t val; int8_t depth; int8_t flag; Move move; };
static std::vector<TTEntry> TT;
static U64 TT_MASK;
static void tt_init(int mb) {
    size_t n = 1;
    while (n * 2 * sizeof(TTEntry) <= (size_t)mb * 1024 * 1024) n *= 2;
    TT.assign(n, TTEntry{0, 0, -1, 0, 0});
    TT_MASK = n - 1;
}

static std::atomic<bool> g_stop(false);

struct Searcher {
    Board b;
    long long nodes = 0;
    int seldepth = 0;
    bool armed = false;
    std::chrono::steady_clock::time_point deadline;
    Move killers[128][2];
    int history[2][64][64];
    struct Timeout {};

    Searcher() { reset_heur(); }
    void reset_heur() { memset(killers, 0, sizeof(killers)); memset(history, 0, sizeof(history)); }
    long long node_limit = 0;  // >0: stop after this many positions (study games)
    inline void tick() {
        nodes++;
        if (armed && (nodes & 1023) == 0) {
            if (node_limit > 0) { if (nodes > node_limit) throw Timeout(); }
            else if (g_stop.load() || std::chrono::steady_clock::now() > deadline) throw Timeout();
        }
    }
    inline bool is_capture(Move m) const { return (mflags(m) & 2) || b.sq[mto(m)]; }

    void order(std::vector<Move> &mv, Move tt_move, int ply) {
        std::vector<std::pair<int, Move>> sc;
        sc.reserve(mv.size());
        Move k0 = ply < 128 ? killers[ply][0] : 0, k1 = ply < 128 ? killers[ply][1] : 0;
        for (Move m : mv) {
            int s;
            if (m == tt_move) s = 10000000;
            else if (is_capture(m)) {
                int victim = (mflags(m) & 2) ? PAWN : b.type_at(mto(m));
                s = 1000000 + 10 * SEE_VAL[victim] - SEE_VAL[b.type_at(mfrom(m))] / 10;
            } else if (mpromo(m)) s = 900000 + mpromo(m);
            else if (m == k0) s = 800000;
            else if (m == k1) s = 700000;
            else s = history[b.side][mfrom(m)][mto(m)];
            sc.push_back({s, m});
        }
        std::stable_sort(sc.begin(), sc.end(), [](const std::pair<int, Move> &a, const std::pair<int, Move> &c) { return a.first > c.first; });
        for (size_t i = 0; i < mv.size(); i++) mv[i] = sc[i].second;
    }

    int qsearch(int alpha, int beta, int ply) {
        tick();
        if (ply > seldepth) seldepth = ply;
        if (b.in_check()) {
            std::vector<Move> mv;
            b.gen(mv, false);
            if (ply >= 40) return evaluate(b);
            order(mv, 0, ply);
            int best = -INF, legal = 0;
            for (Move m : mv) {
                Undo u;
                if (!b.make(m, u)) continue;
                legal++;
                int s = -qsearch(-beta, -alpha, ply + 1);
                b.unmake(m, u);
                if (s > best) {
                    best = s;
                    if (s > alpha) { alpha = s; if (s >= beta) break; }
                }
            }
            if (!legal) return -MATE + ply;
            return best;
        }
        int stand = evaluate(b);
        if (stand >= beta || ply >= 40) return stand;
        if (stand > alpha) alpha = stand;
        int best = stand;
        std::vector<Move> mv;
        b.gen(mv, true);
        std::vector<std::pair<int, Move>> caps;
        for (Move m : mv) {
            int victim = (mflags(m) & 2) ? PAWN : b.type_at(mto(m));
            bool cap = victim != 0 || (mflags(m) & 2);
            if (!cap) {  // quiet queen promotion
                if (mpromo(m) == QUEEN) caps.push_back({8000, m});
                continue;
            }
            if (stand + SEE_VAL[victim] + 200 < alpha && !mpromo(m)) continue;  // delta pruning
            int attacker = b.type_at(mfrom(m));
            if (SEE_VAL[attacker] > SEE_VAL[victim] && see(b, m) < 0) continue;
            caps.push_back({10 * SEE_VAL[victim] - SEE_VAL[attacker] / 10, m});
        }
        std::stable_sort(caps.begin(), caps.end(), [](const std::pair<int, Move> &a, const std::pair<int, Move> &c) { return a.first > c.first; });
        for (auto &pm : caps) {
            Undo u;
            if (!b.make(pm.second, u)) continue;
            int s = -qsearch(-beta, -alpha, ply + 1);
            b.unmake(pm.second, u);
            if (s > best) {
                best = s;
                if (s > alpha) { alpha = s; if (s >= beta) break; }
            }
        }
        return best;
    }

    int search(int depth, int alpha, int beta, int ply, bool null_ok = true) {
        tick();
        if (b.halfmove >= 100) return 0;
        if (b.halfmove >= 4 && b.repetition()) return 0;
        if (b.insufficient()) return 0;
        bool in_check = b.in_check();
        if (in_check && ply < 40) depth++;
        if (depth <= 0) return qsearch(alpha, beta, ply);
        U64 k = b.full_key();
        TTEntry &e = TT[k & TT_MASK];
        Move tt_move = 0;
        if (e.key == k) {
            tt_move = e.move;
            if (e.depth >= depth) {
                int v = e.val;
                if (v > MATE - 500) v -= ply;
                else if (v < -MATE + 500) v += ply;
                if (e.flag == 0) return v;
                if (e.flag == 1 && v >= beta) return v;
                if (e.flag == -1 && v <= alpha) return v;
            }
        }
        bool pv_node = beta - alpha > 1;
        int stat = -INF;
        if (null_ok && !pv_node && depth >= 3 && !in_check && abs(beta) < MATE - 500) {
            U64 own = b.occ[b.side] & ~(b.pcs[b.side][PAWN] | b.pcs[b.side][KING]);
            if (own) {
                stat = evaluate(b);
                if (stat >= beta) {
                    int r = depth >= 6 ? 3 : 2;
                    Undo u;
                    b.make_null(u);
                    int s = -search(depth - 1 - r, -beta, -beta + 1, ply + 1, false);
                    b.unmake_null(u);
                    if (s >= beta) return beta;
                }
            }
        }
        std::vector<Move> mv;
        b.gen(mv, false);
        bool futile = false;
        if (depth <= 2 && !in_check && !pv_node && abs(alpha) < MATE - 500) {
            if (stat == -INF) stat = evaluate(b);
            if (stat + (depth == 1 ? 120 : 300) <= alpha) futile = true;
        }
        order(mv, tt_move, ply);
        int a0 = alpha, best = -INF, searched = 0, legal = 0;
        Move best_move = 0;
        Move k0 = ply < 128 ? killers[ply][0] : 0, k1 = ply < 128 ? killers[ply][1] : 0;
        for (size_t i = 0; i < mv.size(); i++) {
            Move m = mv[i];
            bool quiet = !is_capture(m) && !mpromo(m);
            Undo u;
            if (!b.make(m, u)) continue;
            legal++;
            bool gives = b.in_check();
            if (futile && quiet && searched > 0 && !gives) { b.unmake(m, u); continue; }
            int s;
            if (searched == 0) s = -search(depth - 1, -beta, -alpha, ply + 1);
            else {
                int r = 0;
                if (depth >= 3 && quiet && !in_check && !gives && legal - 1 >= 3 && m != k0 && m != k1) {
                    r = (legal - 1) < 8 ? 1 : 2;
                    if (r > depth - 2) r = depth - 2;
                }
                s = -search(depth - 1 - r, -alpha - 1, -alpha, ply + 1);
                if (r && s > alpha) s = -search(depth - 1, -alpha - 1, -alpha, ply + 1);
                if (alpha < s && s < beta) s = -search(depth - 1, -beta, -alpha, ply + 1);
            }
            b.unmake(m, u);
            searched++;
            if (s > best) {
                best = s; best_move = m;
                if (s > alpha) {
                    alpha = s;
                    if (s >= beta) {
                        if (quiet && ply < 128) {
                            if (killers[ply][0] != m) { killers[ply][1] = killers[ply][0]; killers[ply][0] = m; }
                            history[b.side][mfrom(m)][mto(m)] += depth * depth;
                        }
                        break;
                    }
                }
            }
        }
        if (!legal) return in_check ? -MATE + ply : 0;
        if (!best_move) return in_check ? -MATE + ply : evaluate(b);
        int flag = best >= beta ? 1 : (best > a0 ? 0 : -1);
        int sv = best;
        if (sv > MATE - 500) sv += ply;
        else if (sv < -MATE + 500) sv -= ply;
        if (e.key != k || depth >= e.depth || flag == 0) {
            e.key = k; e.val = (int16_t)std::max(-32000, std::min(32000, sv)); e.depth = (int8_t)std::min(depth, 120);
            e.flag = (int8_t)flag; e.move = best_move;
        }
        return best;
    }

    // Score every root move down to (best - window): the values his personality chooses among.
    bool best_mode = false;  // set by "score" with a negative window (bot: pure best move)
    int root(std::vector<Move> &order_mv, int max_depth, int window, std::vector<int> &out_scores) {
        int done = 0;
        int prev_best = -INF;
        bool have_prev = false;
        std::vector<int> scores(order_mv.size(), -INF);
        for (int d = 1; d <= max_depth; d++) {
            std::vector<int> cur(order_mv.size(), -INF);
            std::vector<bool> got(order_mv.size(), false);
            int best = -INF;
            bool timed_out = false;
            try {
                for (size_t i = 0; i < order_mv.size(); i++) {
                    Move m = order_mv[i];
                    int floor = best > -INF ? best - window : -INF;
                    Undo u;
                    b.make(m, u);
                    int s;
                    std::vector<Move> reply;
                    b.gen(reply, false);
                    bool any = false;
                    for (Move r : reply) { Undo u2; if (b.make(r, u2)) { b.unmake(r, u2); any = true; break; } }
                    if (!any && b.in_check()) s = MATE - 1;
                    else if (i == 0) {
                        if (have_prev && d >= 4 && abs(prev_best) < MATE - 500) {
                            int lo = prev_best - 40, hi = prev_best + 40;
                            s = -search(d - 1, -hi, -lo, 1);
                            if (s <= lo || s >= hi) s = -search(d - 1, -INF, INF, 1);
                        } else s = -search(d - 1, -INF, INF, 1);
                    } else s = -search(d - 1, -INF, -floor, 1);
                    b.unmake(m, u);
                    cur[i] = s; got[i] = true;
                    if (s > best) best = s;
                }
            } catch (Timeout &) {
                timed_out = true;
                b = root_board;  // the stack unwound through the exception without unmake: restore the root
                if (done && got[0]) {
                    if (best_mode) {
                        // best-move mode: only moves verified at the new depth can be chosen. The previous
                        // best is searched first, so this never loses it; unverified moves drop below.
                        for (size_t i = 0; i < order_mv.size(); i++)
                            scores[i] = got[i] ? cur[i] : std::min(scores[i], best - 1);
                    } else {
                        for (size_t i = 0; i < order_mv.size(); i++) if (got[i]) scores[i] = cur[i];
                    }
                }
            }
            if (timed_out) break;
            scores = cur; done = d; prev_best = best; have_prev = true;
            armed = true;
            // re-order: best first
            std::vector<size_t> idx(order_mv.size());
            for (size_t i = 0; i < idx.size(); i++) idx[i] = i;
            std::stable_sort(idx.begin(), idx.end(), [&](size_t a, size_t c) { return scores[a] > scores[c]; });
            std::vector<Move> om; std::vector<int> os;
            for (size_t i : idx) { om.push_back(order_mv[i]); os.push_back(scores[i]); }
            order_mv = om; scores = os;
            if (abs(best) >= MATE - 100) break;
            if (std::chrono::steady_clock::now() > deadline || g_stop.load()) break;
        }
        out_scores = scores;
        return done;
    }
    Board root_board;
    int root_hist = 0;
};

// ------------------------------------------------------------------ perft (move-generator check)
static long long perft(Board &b, int depth) {
    if (depth == 0) return 1;
    std::vector<Move> mv;
    b.gen(mv, false);
    long long n = 0;
    for (Move m : mv) {
        Undo u;
        if (!b.make(m, u)) continue;
        n += perft(b, depth - 1);
        b.unmake(m, u);
    }
    return n;
}

static Move parse_uci(Board &b, const std::string &s) {
    std::vector<Move> mv;
    b.gen(mv, false);
    for (Move m : mv)
        if (move_uci(m) == s) return m;
    return 0;
}

static bool load_position(Board &b, std::istringstream &is) {
    std::string tok;
    std::vector<std::string> fen;
    is >> tok;  // "fen"
    for (int i = 0; i < 6 && is >> tok; i++) {
        if (tok == "moves") break;
        fen.push_back(tok);
    }
    if (!b.set_fen(fen)) return false;
    if (tok != "moves") is >> tok;
    if (tok == "moves") {
        while (is >> tok) {
            Move m = parse_uci(b, tok);
            if (!m) return false;
            Undo u;
            if (!b.make(m, u)) return false;
        }
    }
    return true;
}

// ------------------------------------------------------------------ main loop with an input thread
int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);  // the input thread must never flush the output the main thread is writing (data race)
    init_tables();
    tt_init(64);
    Searcher S;
    std::mutex mtx;
    std::condition_variable cv;
    std::deque<std::string> q;
    bool eof = false;
    std::thread reader([&]() {
        std::string line;
        while (std::getline(std::cin, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line == "stop") { g_stop.store(true); continue; }
            std::lock_guard<std::mutex> lk(mtx);
            q.push_back(line);
            cv.notify_one();
        }
        std::lock_guard<std::mutex> lk(mtx);
        eof = true;
        cv.notify_one();
    });
    reader.detach();
    while (true) {
        std::string line;
        {
            std::unique_lock<std::mutex> lk(mtx);
            cv.wait(lk, [&] { return !q.empty() || eof; });
            if (q.empty() && eof) break;
            line = q.front();
            q.pop_front();
        }
        std::istringstream is(line);
        std::string cmd;
        is >> cmd;
        if (cmd == "quit") break;
        if (cmd == "newgame") {
            tt_init(64);
            S.reset_heur();
            std::cout << "ok" << std::endl;
        } else if (cmd == "isready") {
            std::cout << "readyok" << std::endl;
        } else if (cmd == "feat") {  // base (White view), phase, then feature differences White-Black
            Board b;
            if (!load_position(b, is)) { std::cout << "error bad position" << std::endl; continue; }
            int fw[NF], fb[NF];
            side_features(b, WHITE, fw);
            side_features(b, BLACK, fb);
            std::ostringstream os;
            S.b = b; S.armed = false; S.nodes = 0;
            bool keep = g_use_extra; g_use_extra = false;
            int st = evaluate(b), qs = S.qsearch(-INF, INF, 0);
            g_use_extra = keep;
            os << "feat " << taper_white(b) << " " << b.ph << " " << (qs - st);
            for (int i = 0; i < NF; i++) os << " " << fw[i] - fb[i];
            std::cout << os.str() << std::endl;
        } else if (cmd == "playout") {  // playout <nodes> fen ...: he plays the position out against himself
            long long nl;
            is >> nl;
            Board b;
            if (!load_position(b, is)) { std::cout << "error bad position" << std::endl; continue; }
            std::ostringstream os;
            double res = 0.5;
            int streak = 0, last_sign = 0;
            std::vector<std::string> fens;
            for (int ply = 0; ply < 200; ply++) {
                std::vector<Move> mv, legal;
                b.gen(mv, false);
                for (Move m : mv) { Undo u; if (b.make(m, u)) { b.unmake(m, u); legal.push_back(m); } }
                if (legal.empty()) { res = b.in_check() ? (b.side == WHITE ? 0.0 : 1.0) : 0.5; break; }
                if (b.halfmove >= 100 || b.insufficient() || (b.halfmove >= 4 && b.repetition())) { res = 0.5; break; }
                S.b = b; S.root_board = b; S.root_hist = (int)b.hist.size();
                S.nodes = 0; S.armed = false; S.node_limit = nl;
                S.deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
                S.order(legal, 0, 0);
                std::vector<int> sc;
                int d = S.root(legal, 64, 0, sc);
                S.node_limit = 0;
                (void)d;
                Move best = legal[0];
                int bs = sc.empty() ? 0 : sc[0];
                int white_view = b.side == WHITE ? bs : -bs;
                int sign = white_view > 700 ? 1 : (white_view < -700 ? -1 : 0);
                if (sign != 0 && sign == last_sign) streak++; else streak = sign != 0 ? 1 : 0;
                last_sign = sign;
                if (streak >= 4) { res = sign > 0 ? 1.0 : 0.0; break; }
                if (!b.in_check() && !(b.sq[mto(best)] || (mflags(best) & 2))) {
                    // remember quiet positions on the way, with their fen
                    std::ostringstream f;
                    for (int r = 7; r >= 0; r--) {
                        int e = 0;
                        for (int c2 = 0; c2 < 8; c2++) {
                            int x = b.sq[r * 8 + c2];
                            if (!x) { e++; continue; }
                            if (e) { f << e; e = 0; }
                            char ch = "?pnbrqk"[x & 7];
                            f << (char)((x >> 3) == WHITE ? toupper(ch) : ch);
                        }
                        if (e) f << e;
                        if (r) f << '/';
                    }
                    f << (b.side == WHITE ? " w " : " b ");
                    std::string cs;
                    if (b.castling & 1) cs += 'K';
                    if (b.castling & 2) cs += 'Q';
                    if (b.castling & 4) cs += 'k';
                    if (b.castling & 8) cs += 'q';
                    f << (cs.empty() ? "-" : cs) << " - 0 1";
                    fens.push_back(f.str());
                }
                Undo u;
                b.make(best, u);
            }
            os << "playout " << res;
            for (auto &f : fens) os << "|" << f;
            std::cout << os.str() << std::endl;
        } else if (cmd == "setw") {  // setw mg0..mg(NF-1) eg0..eg(NF-1)
            for (int i = 0; i < NF; i++) is >> W_MG[i];
            for (int i = 0; i < NF; i++) is >> W_EG[i];
            tt_init(64);
            std::cout << "ok" << std::endl;
        } else if (cmd == "extra") {  // extra on|off (off = the plain PeSTO judgment)
            std::string v; is >> v; g_use_extra = (v != "off");
            tt_init(64);
            std::cout << "ok" << std::endl;
        } else if (cmd == "eval") {
            Board b;
            if (!load_position(b, is)) { std::cout << "error bad position" << std::endl; continue; }
            std::cout << "eval " << evaluate(b) << std::endl;
        } else if (cmd == "perft") {
            int d;
            is >> d;
            Board b;
            if (!load_position(b, is)) { std::cout << "error bad position" << std::endl; continue; }
            std::cout << "perft " << perft(b, d) << std::endl;
        } else if (cmd == "score") {
            int window, maxd, ms;
            is >> window >> maxd >> ms;
            S.best_mode = window < 0;
            if (window < 0) window = -window;
            Board b;
            if (!load_position(b, is)) { std::cout << "error bad position" << std::endl; continue; }
            g_stop.store(false);
            S.b = b;
            S.root_board = b;
            S.root_hist = (int)b.hist.size();
            S.nodes = 0; S.seldepth = 0; S.armed = false;
            S.deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(1, ms));
            std::vector<Move> mv, legal;
            b.gen(mv, false);
            for (Move m : mv) { Undo u; if (S.b.make(m, u)) { S.b.unmake(m, u); legal.push_back(m); } }
            S.order(legal, 0, 0);
            std::vector<int> scores;
            int done = legal.empty() ? 0 : S.root(legal, std::max(1, maxd), window, scores);
            std::ostringstream os;
            os << "result " << done << " " << S.nodes << " " << S.seldepth;
            for (size_t i = 0; i < legal.size(); i++) os << " " << move_uci(legal[i]) << " " << (i < scores.size() ? scores[i] : -INF);
            std::cout << os.str() << std::endl;
        } else if (!cmd.empty()) {
            std::cout << "error unknown command" << std::endl;
        }
    }
    return 0;
}
