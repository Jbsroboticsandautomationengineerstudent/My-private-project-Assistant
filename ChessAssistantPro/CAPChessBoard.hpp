#pragma once
#include <cstdint>
#include <climits>
#include <limits>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>

namespace cap {

enum class Terminal { None, Checkmate, Stalemate, Insufficient, FiftyMove, Threefold };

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
    char uci[6]{};
    // Preserve the mover for existing one-argument moveToIndex callers.
    bool whiteToMove = true;

    void toUCI() {
        if (from >= 64 || to >= 64 || (promo && (promo < 2 || promo > 5))) {
            uci[0] = 0;
            return;
        }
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

    // Geometric attacks include pinned pieces. Only the first occupied
    // square on each ray can attack the target along that ray.
    int attackCount(int square, bool byWhite) const {
        if (square < 0 || square >= 64) return 0;
        const int file = square & 7, rank = square >> 3;
        int count = 0;
        const auto onBoard = [](int f, int r) {
            return f >= 0 && f < 8 && r >= 0 && r < 8;
        };
        const int pawnRank = rank + (byWhite ? -1 : 1);
        for (int f : {file - 1, file + 1})
            if (onBoard(f, pawnRank) && sq[pawnRank * 8 + f] == (byWhite ? W_PAWN : B_PAWN))
                ++count;

        static constexpr int knights[][2] = {
            {1,2}, {1,-2}, {-1,2}, {-1,-2}, {2,1}, {2,-1}, {-2,1}, {-2,-1}
        };
        for (const auto& delta : knights) {
            const int f = file + delta[0], r = rank + delta[1];
            if (onBoard(f, r) && sq[r * 8 + f] == (byWhite ? W_KNIGHT : B_KNIGHT))
                ++count;
        }

        for (int df = -1; df <= 1; ++df) for (int dr = -1; dr <= 1; ++dr) {
            if (!df && !dr) continue;
            for (int f = file + df, r = rank + dr; onBoard(f, r); f += df, r += dr) {
                const Piece pc = sq[r * 8 + f];
                if (pc == EMPTY) continue;
                const bool adjacent = f == file + df && r == rank + dr;
                const int type = pieceType(pc);
                if (isColor(pc, byWhite) &&
                    (type == W_QUEEN || (adjacent && type == W_KING) ||
                     type == (df && dr ? W_BISHOP : W_ROOK)))
                    ++count;
                break;
            }
        }
        return count;
    }

    bool isAttacked(int square, bool byWhite) const {
        return attackCount(square, byWhite) != 0;
    }

    int countAttacksOn(int square, bool byWhite) const {
        return attackCount(square, byWhite);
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
                b.epSquare = static_cast<int8_t>((m.from + m.to) / 2);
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
                    const int to = (fr + dir) * 8 + tf;
                    if (to < 0 || to >= 64) continue;
                    const bool enPassant = to == epSquare && sq[to] == EMPTY &&
                        fr == (us ? 4 : 3) && sq[to - dir * 8] == (us ? B_PAWN : W_PAWN);
                    if (!isColor(sq[to], !us) && !enPassant) continue;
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
                    if ((castling & 1) && sq[7] == W_ROOK && sq[5]==EMPTY && sq[6]==EMPTY &&
                        !isAttacked(4,false) && !isAttacked(5,false) && !isAttacked(6,false)) {
                        Move m{4,6,0}; m.toUCI();
                        moves.push_back(m);
                    }
                    if ((castling & 2) && sq[0] == W_ROOK && sq[3]==EMPTY && sq[2]==EMPTY && sq[1]==EMPTY &&
                        !isAttacked(4,false) && !isAttacked(3,false) && !isAttacked(2,false)) {
                        Move m{4,2,0}; m.toUCI();
                        moves.push_back(m);
                    }
                }
                if (!us && from == 60) {
                    if ((castling & 4) && sq[63] == B_ROOK && sq[61]==EMPTY && sq[62]==EMPTY &&
                        !isAttacked(60,true) && !isAttacked(61,true) && !isAttacked(62,true)) {
                        Move m{60,62,0}; m.toUCI();
                        moves.push_back(m);
                    }
                    if ((castling & 8) && sq[56] == B_ROOK && sq[59]==EMPTY && sq[58]==EMPTY && sq[57]==EMPTY &&
                        !isAttacked(60,true) && !isAttacked(59,true) && !isAttacked(58,true)) {
                        Move m{60,58,0}; m.toUCI();
                        moves.push_back(m);
                    }
                }
            }
        }
        for (auto& move : moves) move.whiteToMove = us;
        return moves;
    }

    // A mate can still be constructed with two knights or opposite-color
    // bishops. Only count material that rules out every possible mating line.
    bool insufficientMaterial() const {
        int knights = 0;
        int bishopColors = 0;
        for (int i = 0; i < 64; ++i) {
            if (sq[i] == EMPTY) continue;
            switch (pieceType(sq[i])) {
                case W_KING: break;
                case W_KNIGHT: ++knights; break;
                case W_BISHOP: bishopColors |= 1 << ((i ^ (i >> 3)) & 1); break;
                default: return false;
            }
        }
        return knights == 0 ? bishopColors != 3 : knights == 1 && bishopColors == 0;
    }

    // Search assumes draws are claimed when available. A checkmating move
    // ends the game first, even if it also raises the halfmove clock to 100.
    Terminal terminal(int occurrences, const std::vector<Move>& legal) const {
        if (legal.empty()) return inCheck() ? Terminal::Checkmate : Terminal::Stalemate;
        if (insufficientMaterial()) return Terminal::Insufficient;
        if (halfmove >= 100) return Terminal::FiftyMove;
        if (occurrences >= 3) return Terminal::Threefold;
        return Terminal::None;
    }

    Terminal terminal(int occurrences = 1) const {
        return terminal(occurrences, generateLegalMoves());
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
            fen += static_cast<char>('a' + (epSquare & 7));
            fen += static_cast<char>('1' + (epSquare >> 3));
        } else fen += '-';
        fen += " " + std::to_string(halfmove) + " " + std::to_string(fullmove);
        return fen;
    }

    // Check the invariants needed for standard chess move generation. This
    // does not attempt to reconstruct the entire game from a single position.
    bool validPosition() const {
        if (halfmove < 0 || fullmove < 1 || castling > 15) return false;
        int kings[2]{}, pawns[2]{}, pieces[2]{};
        for (int i = 0; i < 64; ++i) {
            const Piece pc = sq[i];
            if (pc == EMPTY) continue;
            if (!isWhite(pc) && !isBlack(pc)) return false;
            const int color = isWhite(pc) ? 0 : 1;
            if (++pieces[color] > 16) return false;
            if (pieceType(pc) == W_KING) ++kings[color];
            if (pieceType(pc) == W_PAWN && (i < 8 || i >= 56 || ++pawns[color] > 8))
                return false;
        }
        if (kings[0] != 1 || kings[1] != 1) return false;
        if (isAttacked(findKing(!whiteToMove), whiteToMove)) return false;
        if (attackCount(findKing(whiteToMove), !whiteToMove) > 2) return false;
        if ((castling & 3) && sq[4] != W_KING) return false;
        if ((castling & 12) && sq[60] != B_KING) return false;
        if ((castling & 1) && sq[7] != W_ROOK) return false;
        if ((castling & 2) && sq[0] != W_ROOK) return false;
        if ((castling & 4) && sq[63] != B_ROOK) return false;
        if ((castling & 8) && sq[56] != B_ROOK) return false;
        if (epSquare == -1) return true;
        // Standard FEN may record a double push even if nobody can capture.
        const int step = whiteToMove ? 8 : -8;
        return epSquare / 8 == (whiteToMove ? 5 : 2) && halfmove == 0 &&
               sq[epSquare] == EMPTY && sq[epSquare + step] == EMPTY &&
               sq[epSquare - step] == (whiteToMove ? B_PAWN : W_PAWN);
    }

    // Require an exact canonical FEN round trip to reject malformed fields,
    // unknown symbols and silently clamped counters in the permissive parser.
    // Four-field positions omit both clocks and default to 0 and 1.
    static bool tryFromFEN(const char* fen, Board& out) {
        if (!fen) return false;
        size_t length = 0;
        int separators = 0;
        while (fen[length]) {
            if (length >= 128) return false;
            if (fen[length++] == ' ') ++separators;
        }
        if (separators != 3 && separators != 5) return false;
        const Board parsed = fromFEN(fen);
        if (!parsed.validPosition()) return false;
        std::string expected(fen, length);
        if (separators == 3) expected += " 0 1";
        if (parsed.toFEN() != expected) return false;
        out = parsed;
        return true;
    }

    static constexpr int moveCount = 4352;
    static constexpr int tokenCount = 64 * 96;
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

    // The rank reflection is its own inverse. Files never change.
    static constexpr int relativeSquare(int square, bool white) {
        return white ? square : (square ^ 56);
    }

    // This vocabulary includes non-legal moves. Legality is checked separately.
    static int moveToIndex(const Move& m, bool white) {
        if (m.from >= 64 || m.to >= 64) return -1;
        const int from = relativeSquare(m.from, white);
        const int to = relativeSquare(m.to, white);
        if (!m.promo) return 64 * from + to;
        if (from / 8 != 6 || to / 8 != 7 || m.promo < 2 || m.promo > 5) return -1;
        // Chess.dylib 0x63B0C reads "qrbn" at 0x6DB08.
        return 4096 + 32 * (from & 7) + 4 * (to & 7) + (5 - m.promo);
    }

    static int moveToIndex(const Move& m) {
        return moveToIndex(m, m.whiteToMove);
    }

    static Move indexToMove(int idx, bool white) {
        if (idx < 0 || idx >= moveCount) return Move{64, 64, 0};
        const bool promotion = idx >= 4096;
        const int slot = idx - 4096;
        const int from = promotion ? 48 + slot / 32 : idx / 64;
        const int to = promotion ? 56 + (slot / 4) % 8 : idx % 64;
        Move m{};
        m.from = static_cast<uint8_t>(relativeSquare(from, white));
        m.to = static_cast<uint8_t>(relativeSquare(to, white));
        m.promo = static_cast<uint8_t>(promotion ? 5 - slot % 4 : 0);
        m.whiteToMove = white;
        m.toUCI();
        return m;
    }

    // Contiguous Float32 [1,64,96]. Each 12-channel block describes the
    // SAME position (0x64124..0x6416C), with the moving side first.
    static void encodeTokens(const Board& b, float* out) {
        std::fill_n(out, tokenCount, 0.0f);
        for (int square = 0; square < 64; ++square) {
            const Piece pc = b.sq[square];
            if (!isWhite(pc) && !isBlack(pc)) continue;
            const int row = relativeSquare(square, b.whiteToMove);
            const int channel = pieceType(pc) - 1 + (isColor(pc, b.whiteToMove) ? 0 : 6);
            for (int copy = 0; copy < 8; ++copy)
                out[row * 96 + copy * 12 + channel] = 1.0f;
        }
    }

    // Placement only. The caller must supply the actual mover. Castling,
    // en passant and clocks cannot be recovered from these tokens.
    // Reject malformed rows without partially updating the destination.
    static bool decodeTokens(const float* data, bool white, Board& out) {
        if (!data) return false;
        Board b{};
        b.whiteToMove = white;
        b.epSquare = -1;
        for (int row = 0; row < 64; ++row) {
            const float* block = data + row * 96;
            for (int copy = 1; copy < 8; ++copy)
                if (std::memcmp(block, block + copy * 12, 12 * sizeof(float)) != 0)
                    return false;
            const int square = relativeSquare(row, white);
            for (int c = 0; c < 12; ++c) {
                if (block[c] == 0.0f && !std::signbit(block[c])) continue;
                if (block[c] != 1.0f || b.sq[square] != EMPTY) return false;
                const bool pieceWhite = (c < 6) == white;
                b.sq[square] = static_cast<Piece>((pieceWhite ? 1 : 9) + c % 6);
            }
        }
        out = b;
        return true;
    }

    static Board decodeTokens(const float* data, bool white) {
        Board b{};
        b.whiteToMove = white;
        b.epSquare = -1;
        decodeTokens(data, white, b);
        return b;
    }

    // Preserve the names used by Tweak.xm.
    static void encodeBoardToTensor(const Board& b, float* out) {
        encodeTokens(b, out);
    }

    static Board decodeBoardFromTensor(const float* data, bool white) {
        return decodeTokens(data, white);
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

    // Lightweight geometry, independent of move probabilities or a search.
    enum Motif : unsigned { Hanging=1, Fork=2, Pin=4, Skewer=8, Discovered=16,
        DoubleCheck=32, BackRank=64, FFile=128, Exposed=256, Trapped=512 };
    unsigned motifs(int square, bool us) const {
        if(square<0 || square>=64 || !isColor(sq[square],us)) return 0;
        const int k=findKing(!us), t=pieceType(sq[square]);
        if(k<0) return 0;
        const int checks=attackCount(k,us);
        unsigned flags=0;
        if(checks>=2) flags|=DoubleCheck;
        Board without=*this;
        without.sq[square]=EMPTY;
        if(checks && without.isAttacked(k,us)) flags|=Discovered;
        if(kingShelter(!us)<=1) flags|=Exposed;
        if(checks && k/8==(us?7:0)) {
            bool boxed=true;
            for(int f=std::max(0,(k&7)-1);f<=std::min(7,(k&7)+1);++f)
                if(!isColor(sq[(us?48:8)+f],!us)) boxed=false;
            if(boxed) flags|=BackRank;
        }
        if(isAttacked(us?53:13,us)) flags|=FFile;
        if(t!=6 && isAttacked(square,!us) && !isAttacked(square,us)) {
            flags|=Hanging;
            Board a=*this;
            a.whiteToMove=us;
            a.epSquare=-1;
            bool escapes=false;
            for(const auto& m:a.generateLegalMoves()) if(m.from==square &&
                !a.makeMove(m).isAttacked(m.to,!us)) { escapes=true; break; }
            if(!escapes) flags|=Trapped;
        }
        int targets=0;
        for(int i=0;i<64;++i) if(isColor(sq[i],!us) && pieceType(sq[i])>=2 &&
            attackCount(i,us)>without.attackCount(i,us)) ++targets;
        if(targets>=2) flags|=Fork;
        if(t>=3 && t<=5) for(int df=-1;df<=1;++df) for(int dr=-1;dr<=1;++dr) {
            if((!df && !dr) || (t==3 && (!df || !dr)) || (t==4 && df && dr)) continue;
            int front=0;
            for(int f=(square&7)+df,r=square/8+dr;f>=0&&f<8&&r>=0&&r<8;f+=df,r+=dr) {
                const Piece pc=sq[r*8+f];
                if(!pc) continue;
                if(isColor(pc,us)) break;
                if(!front) { front=pieceType(pc); continue; }
                if(pieceType(pc)>front) flags|=Pin;
                if(pieceType(pc)<front) flags|=Skewer;
                break;
            }
        }
        return flags;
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

    // Repetition depends on legal move availability. A pinned pawn cannot
    // make an otherwise identical position distinct by its nominal EP right.
    uint64_t repetitionHash() const {
        if (epSquare == -1) return hash();
        for (const auto& move : generateLegalMoves()) {
            if (move.to == epSquare && pieceType(sq[move.from]) == W_PAWN &&
                sq[move.to] == EMPTY && (move.from & 7) != (move.to & 7))
                return hash();
        }
        Board canonical = *this;
        canonical.epSquare = -1;
        return canonical.hash();
    }
};

} // namespace cap
