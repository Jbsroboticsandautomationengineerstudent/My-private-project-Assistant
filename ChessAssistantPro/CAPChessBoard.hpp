#pragma once
#include <cstdint>
#include <climits>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>

namespace cap {

enum Piece : uint8_t {
    EMPTY = 0,
    W_PAWN = 1, W_KNIGHT = 2, W_BISHOP = 3, W_ROOK = 4, W_QUEEN = 5, W_KING = 6,
    B_PAWN = 9, B_KNIGHT = 10, B_BISHOP = 11, B_ROOK = 12, B_QUEEN = 13, B_KING = 14
};

static inline bool isWhite(Piece p) { return p >= W_PAWN && p <= W_KING; }
static inline bool isBlack(Piece p) { return p >= B_PAWN && p <= B_KING; }
static inline int pieceType(Piece p) { return p & 7; }
static inline bool isColor(Piece p, bool white) { return white ? isWhite(p) : isBlack(p); }

struct Move {
    uint8_t from, to;
    uint8_t promo; // 0=none, 2=N, 3=B, 4=R, 5=Q
    char uci[6];

    void toUCI() {
        uci[0] = 'a' + (from & 7);
        uci[1] = '1' + (from >> 3);
        uci[2] = 'a' + (to & 7);
        uci[3] = '1' + (to >> 3);
        if (promo) { const char p[] = "..nbrq"; uci[4] = p[promo]; uci[5] = 0; }
        else { uci[4] = 0; }
    }
};

struct Board {
    Piece sq[64];           // a1=0, b1=1, ..., h8=63
    bool whiteToMove;
    uint8_t castling;       // bit0=K, bit1=Q, bit2=k, bit3=q
    int8_t epSquare;        // -1 if none, else 0..63
    int halfmove;
    int fullmove = 1;

    // Material counts
    int whiteMaterial() const {
        int m = 0;
        for (int i = 0; i < 64; i++) {
            switch(sq[i]) {
                case W_KNIGHT: case W_BISHOP: m += 3; break;
                case W_ROOK: m += 5; break;
                case W_QUEEN: m += 9; break;
                default: break;
            }
        }
        return m;
    }
    int blackMaterial() const {
        int m = 0;
        for (int i = 0; i < 64; i++) {
            switch(sq[i]) {
                case B_KNIGHT: case B_BISHOP: m += 3; break;
                case B_ROOK: m += 5; break;
                case B_QUEEN: m += 9; break;
                default: break;
            }
        }
        return m;
    }
    bool queensOff() const {
        for (int i = 0; i < 64; i++)
            if (sq[i] == W_QUEEN || sq[i] == B_QUEEN) return false;
        return true;
    }

    int findKing(bool white) const {
        Piece k = white ? W_KING : B_KING;
        for (int i = 0; i < 64; i++) if (sq[i] == k) return i;
        return -1;
    }

    bool isAttacked(int square, bool byWhite) const {
        int f = square & 7, r = square >> 3;
        // Pawn attacks
        if (byWhite) {
            if (r > 0) {
                if (f > 0 && sq[square - 9] == W_PAWN) return true;
                if (f < 7 && sq[square - 7] == W_PAWN) return true;
            }
        } else {
            if (r < 7) {
                if (f > 0 && sq[square + 7] == B_PAWN) return true;
                if (f < 7 && sq[square + 9] == B_PAWN) return true;
            }
        }
        // Knight
        static const int knightD[] = {-17,-15,-10,-6,6,10,15,17};
        Piece kn = byWhite ? W_KNIGHT : B_KNIGHT;
        for (int d : knightD) {
            int t = square + d;
            if (t < 0 || t > 63) continue;
            int tf = t & 7, tr = t >> 3;
            if (abs(tf - f) + abs(tr - r) != 3) continue;
            if (sq[t] == kn) return true;
        }
        // King
        Piece ki = byWhite ? W_KING : B_KING;
        for (int dr = -1; dr <= 1; dr++) for (int df = -1; df <= 1; df++) {
            if (!dr && !df) continue;
            int tr = r + dr, tf = f + df;
            if (tr < 0 || tr > 7 || tf < 0 || tf > 7) continue;
            if (sq[tr * 8 + tf] == ki) return true;
        }
        // Sliding: bishop/queen diagonals
        static const int diagD[] = {-9,-7,7,9};
        static const int diagDF[] = {-1,1,-1,1};
        Piece bi = byWhite ? W_BISHOP : B_BISHOP;
        Piece qu = byWhite ? W_QUEEN : B_QUEEN;
        for (int d = 0; d < 4; d++) {
            int cf = f, cr = r;
            while (true) {
                cf += diagDF[d]; cr += (diagD[d] > 0 ? 1 : -1) * (abs(diagD[d]) > 1 ? 1 : 1);
                // simpler: use direction vectors
                break; // placeholder
            }
        }
        // Let me redo sliding attacks properly
        // Diagonal directions: NE(+9), NW(+7), SE(-7), SW(-9)
        {
            static const int drs[] = {1,1,-1,-1};
            static const int dfs[] = {1,-1,1,-1};
            for (int d = 0; d < 4; d++) {
                int cr = r + drs[d], cf = f + dfs[d];
                while (cr >= 0 && cr <= 7 && cf >= 0 && cf <= 7) {
                    Piece p = sq[cr * 8 + cf];
                    if (p != EMPTY) {
                        if (p == bi || p == qu) return true;
                        break;
                    }
                    cr += drs[d]; cf += dfs[d];
                }
            }
        }
        // Rook/queen: rank/file
        {
            Piece ro = byWhite ? W_ROOK : B_ROOK;
            static const int drs[] = {1,-1,0,0};
            static const int dfs[] = {0,0,1,-1};
            for (int d = 0; d < 4; d++) {
                int cr = r + drs[d], cf = f + dfs[d];
                while (cr >= 0 && cr <= 7 && cf >= 0 && cf <= 7) {
                    Piece p = sq[cr * 8 + cf];
                    if (p != EMPTY) {
                        if (p == ro || p == qu) return true;
                        break;
                    }
                    cr += drs[d]; cf += dfs[d];
                }
            }
        }
        return false;
    }

    bool inCheck() const {
        int k = findKing(whiteToMove);
        if (k < 0) return false;
        return isAttacked(k, !whiteToMove);
    }

    Board makeMove(Move m) const {
        Board b = *this;
        Piece moved = b.sq[m.from];
        Piece captured = b.sq[m.to];
        b.sq[m.to] = moved;
        b.sq[m.from] = EMPTY;
        b.epSquare = -1;
        if (b.halfmove < INT_MAX) ++b.halfmove;
        if (!whiteToMove && b.fullmove < INT_MAX) ++b.fullmove;

        int pt = pieceType(moved);
        // Pawn
        if (pt == 1) {
            b.halfmove = 0;
            // Double push
            if (abs((m.to >> 3) - (m.from >> 3)) == 2)
                b.epSquare = (m.from + m.to) / 2;
            // En passant capture
            if ((m.to & 7) != (m.from & 7) && captured == EMPTY)
                b.sq[m.to + (whiteToMove ? -8 : 8)] = EMPTY;
            // Promotion
            if (m.promo) {
                uint8_t color = whiteToMove ? 0 : 8;
                b.sq[m.to] = (Piece)(color | m.promo);
            }
        }
        if (captured != EMPTY) b.halfmove = 0;

        // Castling
        if (pt == 6) {
            if (whiteToMove) b.castling &= ~3;
            else b.castling &= ~12;
            // King-side castle
            if (m.to - m.from == 2) {
                b.sq[m.from + 1] = b.sq[m.from + 3];
                b.sq[m.from + 3] = EMPTY;
            }
            // Queen-side castle
            if (m.from - m.to == 2) {
                b.sq[m.from - 1] = b.sq[m.from - 4];
                b.sq[m.from - 4] = EMPTY;
            }
        }
        // Rook moves / captures remove castling rights
        if (m.from == 0 || m.to == 0) b.castling &= ~2;
        if (m.from == 7 || m.to == 7) b.castling &= ~1;
        if (m.from == 56 || m.to == 56) b.castling &= ~8;
        if (m.from == 63 || m.to == 63) b.castling &= ~4;

        b.whiteToMove = !whiteToMove;
        return b;
    }

    bool isLegalAfterMove(Move m) const {
        Board after = makeMove(m);
        int k = after.findKing(whiteToMove); // our king (before flip)
        if (k < 0) return false;
        return !after.isAttacked(k, !whiteToMove); // attacked by opponent
    }

    std::vector<Move> generateLegalMoves() const {
        std::vector<Move> moves;
        moves.reserve(80);
        bool us = whiteToMove;
        for (int from = 0; from < 64; from++) {
            Piece p = sq[from];
            if (!isColor(p, us)) continue;
            int pt = pieceType(p);
            int fr = from >> 3, ff = from & 7;

            if (pt == 1) { // Pawn
                int dir = us ? 1 : -1;
                int startR = us ? 1 : 6;
                int promoR = us ? 7 : 0;
                // Forward
                int fwd = from + dir * 8;
                if (fwd >= 0 && fwd < 64 && sq[fwd] == EMPTY) {
                    if ((fwd >> 3) == promoR) {
                        for (int pr : {5,4,3,2}) {
                            Move m{(uint8_t)from,(uint8_t)fwd,(uint8_t)pr}; m.toUCI();
                            if (isLegalAfterMove(m)) moves.push_back(m);
                        }
                    } else {
                        Move m{(uint8_t)from,(uint8_t)fwd,0}; m.toUCI();
                        if (isLegalAfterMove(m)) moves.push_back(m);
                        // Double push
                        if (fr == startR) {
                            int fwd2 = fwd + dir * 8;
                            if (sq[fwd2] == EMPTY) {
                                Move m2{(uint8_t)from,(uint8_t)fwd2,0}; m2.toUCI();
                                if (isLegalAfterMove(m2)) moves.push_back(m2);
                            }
                        }
                    }
                }
                // Captures
                for (int df : {-1, 1}) {
                    int tf = ff + df;
                    if (tf < 0 || tf > 7) continue;
                    int to = fwd - (from - (fr * 8)) + tf; // = (fr+dir)*8 + tf
                    to = (fr + dir) * 8 + tf;
                    if (to < 0 || to >= 64) continue;
                    bool canCap = (sq[to] != EMPTY && isColor(sq[to], !us)) || (to == epSquare);
                    if (!canCap) continue;
                    if ((to >> 3) == promoR) {
                        for (int pr : {5,4,3,2}) {
                            Move m{(uint8_t)from,(uint8_t)to,(uint8_t)pr}; m.toUCI();
                            if (isLegalAfterMove(m)) moves.push_back(m);
                        }
                    } else {
                        Move m{(uint8_t)from,(uint8_t)to,0}; m.toUCI();
                        if (isLegalAfterMove(m)) moves.push_back(m);
                    }
                }
            }
            else if (pt == 2) { // Knight
                static const int nd[] = {-17,-15,-10,-6,6,10,15,17};
                for (int d : nd) {
                    int to = from + d;
                    if (to < 0 || to > 63) continue;
                    int tf = to & 7, tr = to >> 3;
                    if (abs(tf - ff) + abs(tr - fr) != 3) continue;
                    if (isColor(sq[to], us)) continue;
                    Move m{(uint8_t)from,(uint8_t)to,0}; m.toUCI();
                    if (isLegalAfterMove(m)) moves.push_back(m);
                }
            }
            else if (pt == 3 || pt == 4 || pt == 5) { // Bishop, Rook, Queen
                static const int bishopD[][2] = {{1,1},{1,-1},{-1,1},{-1,-1}};
                static const int rookD[][2] = {{1,0},{-1,0},{0,1},{0,-1}};
                auto slide = [&](const int dirs[][2], int count) {
                    for (int d = 0; d < count; d++) {
                        int cr = fr + dirs[d][0], cf = ff + dirs[d][1];
                        while (cr >= 0 && cr <= 7 && cf >= 0 && cf <= 7) {
                            int to = cr * 8 + cf;
                            if (isColor(sq[to], us)) break;
                            Move m{(uint8_t)from,(uint8_t)to,0}; m.toUCI();
                            if (isLegalAfterMove(m)) moves.push_back(m);
                            if (sq[to] != EMPTY) break;
                            cr += dirs[d][0]; cf += dirs[d][1];
                        }
                    }
                };
                if (pt == 3 || pt == 5) slide(bishopD, 4);
                if (pt == 4 || pt == 5) slide(rookD, 4);
            }
            else if (pt == 6) { // King
                for (int dr = -1; dr <= 1; dr++) for (int df = -1; df <= 1; df++) {
                    if (!dr && !df) continue;
                    int tr = fr + dr, tf = ff + df;
                    if (tr < 0 || tr > 7 || tf < 0 || tf > 7) continue;
                    int to = tr * 8 + tf;
                    if (isColor(sq[to], us)) continue;
                    Move m{(uint8_t)from,(uint8_t)to,0}; m.toUCI();
                    if (isLegalAfterMove(m)) moves.push_back(m);
                }
                // Castling
                if (us && from == 4) {
                    if ((castling & 1) && sq[5]==EMPTY && sq[6]==EMPTY &&
                        !isAttacked(4,false) && !isAttacked(5,false) && !isAttacked(6,false)) {
                        Move m{4,6,0}; m.toUCI();
                        moves.push_back(m);
                    }
                    if ((castling & 2) && sq[3]==EMPTY && sq[2]==EMPTY && sq[1]==EMPTY &&
                        !isAttacked(4,false) && !isAttacked(3,false) && !isAttacked(2,false)) {
                        Move m{4,2,0}; m.toUCI();
                        moves.push_back(m);
                    }
                }
                if (!us && from == 60) {
                    if ((castling & 4) && sq[61]==EMPTY && sq[62]==EMPTY &&
                        !isAttacked(60,true) && !isAttacked(61,true) && !isAttacked(62,true)) {
                        Move m{60,62,0}; m.toUCI();
                        moves.push_back(m);
                    }
                    if ((castling & 8) && sq[59]==EMPTY && sq[58]==EMPTY && sq[57]==EMPTY &&
                        !isAttacked(60,true) && !isAttacked(59,true) && !isAttacked(58,true)) {
                        Move m{60,58,0}; m.toUCI();
                        moves.push_back(m);
                    }
                }
            }
        }
        return moves;
    }

    // Parse FEN
    static Board fromFEN(const char *fen) {
        Board b{};
        memset(b.sq, 0, sizeof(b.sq));
        b.epSquare = -1;
        int r = 7, f = 0;
        const char *p = fen;
        while (*p && *p != ' ') {
            if (*p == '/') { r--; f = 0; }
            else if (*p >= '1' && *p <= '8') f += *p - '0';
            else {
                Piece pc = EMPTY;
                switch (*p) {
                    case 'P': pc = W_PAWN; break; case 'N': pc = W_KNIGHT; break;
                    case 'B': pc = W_BISHOP; break; case 'R': pc = W_ROOK; break;
                    case 'Q': pc = W_QUEEN; break; case 'K': pc = W_KING; break;
                    case 'p': pc = B_PAWN; break; case 'n': pc = B_KNIGHT; break;
                    case 'b': pc = B_BISHOP; break; case 'r': pc = B_ROOK; break;
                    case 'q': pc = B_QUEEN; break; case 'k': pc = B_KING; break;
                }
                if (pc != EMPTY && r >= 0 && f < 8) b.sq[r * 8 + f] = pc;
                f++;
            }
            p++;
        }
        if (*p == ' ') p++;
        b.whiteToMove = (*p != 'b');
        if (*p) p++;
        if (*p == ' ') p++;
        while (*p && *p != ' ') {
            switch (*p) {
                case 'K': b.castling |= 1; break; case 'Q': b.castling |= 2; break;
                case 'k': b.castling |= 4; break; case 'q': b.castling |= 8; break;
            }
            p++;
        }
        if (*p == ' ') p++;
        if (*p && *p != '-') {
            int ef = p[0] - 'a', er = p[1] - '1';
            if (ef >= 0 && ef < 8 && er >= 0 && er < 8)
                b.epSquare = static_cast<int8_t>(er * 8 + ef);
        }
        // Accept four-field positions as well as FEN with both counters.
        while (*p && *p != ' ') ++p;
        auto readCounter = [&p](int fallback) {
            while (*p == ' ') ++p;
            if (*p < '0' || *p > '9') return fallback;
            int value = 0;
            while (*p >= '0' && *p <= '9') {
                const int digit = *p++ - '0';
                value = value > (INT_MAX - digit) / 10 ? INT_MAX : value * 10 + digit;
            }
            return value;
        };
        b.halfmove = readCounter(0);
        b.fullmove = std::max(1, readCounter(1));
        return b;
    }

    std::string toFEN() const {
        std::string fen;
        for (int r = 7; r >= 0; r--) {
            int empty = 0;
            for (int f = 0; f < 8; f++) {
                Piece p = sq[r * 8 + f];
                if (p == EMPTY) { empty++; continue; }
                if (empty) { fen += static_cast<char>('0' + empty); empty = 0; }
                static constexpr char pc[] = ".PNBRQK..pnbrqk";
                static_assert(sizeof(pc) == B_KING + 2);
                fen += pc[p];
            }
            if (empty) fen += static_cast<char>('0' + empty);
            if (r > 0) fen += '/';
        }
        fen += whiteToMove ? " w " : " b ";
        std::string c;
        if (castling & 1) c += 'K'; if (castling & 2) c += 'Q';
        if (castling & 4) c += 'k'; if (castling & 8) c += 'q';
        fen += c.empty() ? "-" : c;
        fen += ' ';
        if (epSquare >= 0) {
            fen += ('a' + (epSquare & 7));
            fen += ('1' + (epSquare >> 3));
        } else fen += '-';
        fen += " " + std::to_string(halfmove) + " " + std::to_string(fullmove);
        return fen;
    }

    // Move index encoding: from*64 + to for normal, 4096 + from_file*32 + to_file*4 + promo_idx for underpromotions
    // Total: 4096 + 8*8*4 = 4096 + 256 = 4352
    static int moveToIndex(Move m) {
        if (m.promo && m.promo != 5) { // underpromotion (not queen)
            int fromFile = m.from & 7;
            int toFile = m.to & 7;
            int promoIdx = m.promo - 2; // N=0, B=1, R=2
            return 4096 + fromFile * 32 + toFile * 4 + promoIdx;
        }
        return (int)m.from * 64 + (int)m.to;
    }

    static Move indexToMove(int idx, bool whiteToMove) {
        Move m{};
        if (idx >= 4096) {
            int rest = idx - 4096;
            int fromFile = rest / 32;
            int toFile = (rest % 32) / 4;
            int promoIdx = rest % 4;
            int fromRank = whiteToMove ? 6 : 1;
            int toRank = whiteToMove ? 7 : 0;
            m.from = fromRank * 8 + fromFile;
            m.to = toRank * 8 + toFile;
            m.promo = promoIdx + 2; // N=2, B=3, R=4
        } else {
            m.from = idx / 64;
            m.to = idx % 64;
            m.promo = 0;
            // Auto-detect queen promotion
            // (pawn reaching last rank without explicit promo = queen)
        }
        m.toUCI();
        return m;
    }

    // Geometry features for the 16 layers
    int countAttacksOn(int square, bool byWhite) const {
        int count = 0;
        // Simplified: just check if attacked (for now)
        if (isAttacked(square, byWhite)) count = 1;
        return count;
    }

    // King shelter score (0-3): count pawns in front of king
    int kingShelter(bool white) const {
        int k = findKing(white);
        if (k < 0) return 0;
        int kr = k >> 3, kf = k & 7;
        int dir = white ? 1 : -1;
        int count = 0;
        Piece pawn = white ? W_PAWN : B_PAWN;
        for (int df = -1; df <= 1; df++) {
            int f = kf + df;
            if (f < 0 || f > 7) continue;
            int r = kr + dir;
            if (r >= 0 && r <= 7 && sq[r * 8 + f] == pawn) count++;
            r += dir;
            if (r >= 0 && r <= 7 && sq[r * 8 + f] == pawn) count++;
        }
        return count;
    }

    bool isPassedPawn(int square) const {
        Piece p = sq[square];
        if (pieceType(p) != 1) return false;
        bool white = isWhite(p);
        int r = square >> 3, f = square & 7;
        int dir = white ? 1 : -1;
        Piece enemyPawn = white ? B_PAWN : W_PAWN;
        for (int cr = r + dir; cr >= 0 && cr <= 7; cr += dir) {
            for (int df = -1; df <= 1; df++) {
                int cf = f + df;
                if (cf < 0 || cf > 7) continue;
                if (sq[cr * 8 + cf] == enemyPawn) return false;
            }
        }
        return true;
    }

    // FNV-1a hash of the board position
    uint64_t hash() const {
        uint64_t h = 14695981039346656037ULL;
        for (int i = 0; i < 64; i++) {
            h ^= sq[i]; h *= 1099511628211ULL;
        }
        h ^= static_cast<uint64_t>(whiteToMove); h *= 1099511628211ULL;
        h ^= castling; h *= 1099511628211ULL;
        h ^= (uint8_t)(epSquare + 1); h *= 1099511628211ULL;
        return h;
    }
};

} // namespace cap
