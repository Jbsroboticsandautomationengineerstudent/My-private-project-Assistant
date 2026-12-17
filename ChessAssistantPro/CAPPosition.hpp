#pragma once
#include "CAPChessBoard.hpp"

namespace cap {
inline uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
inline double uniform64(uint64_t x) {
    return static_cast<double>(mix64(x) >> 11) * 0x1.0p-53;
}
inline double strength(int e) { return std::clamp((e - 400.0) / 3100, 0.0, 1.0); }
inline int stage(int e) { return e < 1500 ? 1 : e < 2000 ? 2 : e < 2500 ? 3 : 4; }
inline int range(int a, int b) {
    return std::max(std::abs((a & 7) - (b & 7)), std::abs(a / 8 - b / 8));
}
enum class Skeleton { Other, IQP, Carlsbad, Hedgehog, Hole, Bind, Stonewall,
    Hanging, French, Locked, Benoni, Open, Fianchetto };
enum class Ending { None, Pawn, Knight, Bishop, Rook, Queen, Heavy };
enum class Plan { Develop, Open, Wing, Weakness };
struct Map {
    const char* band = "-";
    Skeleton structure = Skeleton::Other;
    Ending ending = Ending::None;
    Plan plan = Plan::Develop;
    bool reversed = false, exposed = false, opposite = false;
    int tension = 0, development = 0, pieces = 0;
    uint64_t zobrist = 0, pawns = 0;
    const char* name() const {
        static constexpr const char* names[] = {"other","IQP","Carlsbad","Hedgehog","Boleslavsky",
            "Maroczy","Stonewall","Hanging","French","KID","Benoni","Open","Fianchetto"};
        return names[static_cast<int>(structure)];
    }
};

// Families, not historical move-order codes. A pawn mask is exact and
// the Zobrist key also distinguishes non-pawns, mover and legal rights.
struct Formation {
    uint64_t w = 0, b = 0;
    bool has(int square, bool white) const {
        return ((white ? w : b) >> square) & 1;
    }
    bool file(int f, bool white) const {
        return ((white ? w : b) & (0x0101010101010101ULL << f)) != 0;
    }
    Skeleton match(bool reverse) const {
        auto us = [&](int s){return has(reverse ? s^56 : s,!reverse);};
        auto them = [&](int s){return has(reverse ? s^56 : s,reverse);};
        auto own = [&](int f){return file(f,!reverse);};
        auto opp = [&](int f){return file(f,reverse);};
        if (us(27) && us(36) && them(35) && them(44)) return Skeleton::French;
        if (us(35) && us(28) && them(43) && them(36)) return Skeleton::Locked;
        if (us(35) && them(43) && them(34) && !opp(4)) return Skeleton::Benoni;
        if (us(26) && us(28) && !opp(2) && !own(3)) return Skeleton::Bind;
        if (them(40) && them(41) && them(43) && them(44) && !opp(2)) return Skeleton::Hedgehog;
        if (us(27) && us(29) && us(20) && us(18)) return Skeleton::Stonewall;
        if (us(27) && them(35) && !own(2) && opp(2) && own(4) && !opp(4)) return Skeleton::Carlsbad;
        if (us(26) && us(27) && !own(1) && !own(4)) return Skeleton::Hanging;
        if (own(3) && !own(2) && !own(4)) return Skeleton::IQP;
        if (them(36) && !opp(2) && !them(35) && !them(27)) return Skeleton::Hole;
        return Skeleton::Other;
    }
};

inline Map classify(const Board& b) {
    Formation p;
    Map x;
    int kinds = 0, locked = 0, open = 0;
    bool weak = false;
    const int wk = b.findKing(true), bk = b.findKing(false);
    x.opposite = std::abs((wk&7)-(bk&7)) >= 4;
    x.exposed = b.kingShelter(!b.whiteToMove) <= 1;
    for (int i = 0; i < 64; ++i) {
        const auto pc = b.sq[i];
        if (!pc) continue;
        ++x.pieces;
        const bool white = isWhite(pc);
        const int t = pieceType(pc);
        const uint64_t key = mix64(static_cast<uint64_t>(pc) * 64 + i);
        x.zobrist ^= key;
        if (t == 1) {
            (white ? p.w : p.b) |= uint64_t{1} << i;
            x.pawns ^= key;
        } else if (t != 6) {
            kinds |= 1 << t;
            if ((t == 2 || t == 3) && i/8 != (white ? 0 : 7))
                x.development += white == b.whiteToMove ? 1 : -1;
        }
        if (t != 6 && b.attackCount(i,!white)) x.tension += 1 + (b.attackCount(i,white) > 0);
    }
    x.zobrist ^= mix64(1024 + b.castling * 2 + b.whiteToMove);
    if (b.epSquare >= 0 && b.hash() == b.repetitionHash()) x.zobrist ^= mix64(1100+b.epSquare);
    if (x.pieces <= 12) {
        switch (kinds) {
            case 0: x.ending=Ending::Pawn; break;
            case 4: x.ending=Ending::Knight; break;
            case 8: x.ending=Ending::Bishop; break;
            case 16: x.ending=Ending::Rook; break;
            case 32: x.ending=Ending::Queen; break;
            case 48: x.ending=Ending::Heavy; break;
        }
    }
    for (int f = 0; f < 8; ++f) {
        if ((f==3 || f==4) && (!p.file(f,true) || !p.file(f,false))) ++open;
        if (p.file(f,!b.whiteToMove) && !(f && p.file(f-1,!b.whiteToMove)) &&
            !(f<7 && p.file(f+1,!b.whiteToMove))) weak=true;
    }
    for (int i : {26,27,28,29,34,35,36,37})
        if (p.has(i,true) && p.has(i+8,false)) ++locked;

    const auto* s = b.sq;
    const bool g6=s[46]==B_PAWN || s[54]==B_BISHOP;
    const bool g3=s[22]==W_PAWN || s[14]==W_BISHOP;
    const bool c4=s[26]==W_PAWN, e4=s[28]==W_PAWN, d4=s[27]==W_PAWN;
    const bool d5=s[35]==B_PAWN, c5=s[34]==B_PAWN, e5=s[36]==B_PAWN;
    const bool e6=s[44]==B_PAWN, c6=s[42]==B_PAWN;
    const bool knight=s[45]==B_KNIGHT;
    x.structure=p.match(false);
    if (x.structure==Skeleton::Other) {
        x.structure=p.match(true);
        x.reversed=x.structure!=Skeleton::Other;
    }
    if (x.structure==Skeleton::Other) {
        if (g3 || g6) x.structure=Skeleton::Fianchetto;
        else if (p.w && !p.file(3,true) && !p.file(3,false) && !p.file(4,true) && !p.file(4,false))
            x.structure=Skeleton::Open;
    }
    x.plan = locked >= 2 ? Plan::Wing : weak ? Plan::Weakness :
             open || x.development>0 ? Plan::Open : Plan::Develop;
    if (x.ending!=Ending::None || x.pieces<20) return x;
    if (x.structure==Skeleton::IQP && d4 && e6 && !p.file(2,false)) x.band="D30-69";
    else if (s[35]==B_QUEEN && p.file(2,false) && !p.file(4,true)) x.band="B00-09";
    else if (c6 && d4 && s[28]==W_KNIGHT && !p.file(4,true)) x.band="B10-19";
    else if (c4 && e5 && !d4 && !e4) x.band="A10-39";
    else if (x.structure==Skeleton::French) x.band="C00-19";
    else if (x.structure==Skeleton::Carlsbad) x.band=x.reversed?"B10-19":"D30-69";
    else if (x.structure==Skeleton::Locked) x.band="E60-99";
    else if (x.structure==Skeleton::Benoni) x.band="A50-79";
    else if (x.structure==Skeleton::Bind || x.structure==Skeleton::Hole ||
             x.structure==Skeleton::Hedgehog || (e4 && (c5 || (!p.file(2,false) && !p.file(3,true)))))
        x.band="B20-99";
    else if ((d4 || s[35]==W_PAWN) && s[37]==B_PAWN) x.band="A80-99";
    else if ((d4 && (c4 || s[26]==B_PAWN)) || (s[35]==W_PAWN && c4)) {
        if (g6 && d5) x.band="D70-99";
        else if (g6) x.band="E60-99";
        else if (s[25]==B_BISHOP && s[18]==W_KNIGHT && !d5) x.band="E20-59";
        else if ((g3 || s[25]==B_BISHOP || s[41]==B_PAWN) && knight && !c6) x.band="E00-19";
        else if (d5 && e6) x.band="D30-69";
        else if (d5 || s[26]==B_PAWN) x.band="D06-29";
        else if (e6 && knight) x.band="E00-19";
        else x.band="A50-79";
    } else if (e4 || s[36]==W_PAWN || (s[27]==W_KNIGHT && e5) || (s[27]==W_PAWN && s[26]==B_PAWN) || (s[25]==B_BISHOP && e6 && d5)) {
        if (e5 || (s[27]==W_KNIGHT && !p.file(4,false) && p.file(2,false)) ||
            (s[26]==W_BISHOP && (!p.file(4,false) || s[24]==B_BISHOP))) x.band=s[33]==W_BISHOP || (s[24]==W_BISHOP && s[40]==B_PAWN) ||
                    (s[17]==W_BISHOP && s[33]==B_PAWN) ? "C60-99" : "C20-59";
        else if (c6 && !e6) x.band="B10-19";
        else if (e6) x.band="C00-19";
        else x.band="B00-09";
    } else if (d4) x.band=d5?"D00-05":"A40-49";
    else if (c4) x.band="A10-39";
    else x.band="A00-09";
    return x;
}

inline double planNudge(const Board& b, const Map& x, Move m, int elo, int ply, int habit) {
    const int level = stage(elo);
    if (level==1 || x.ending!=Ending::None) return 0;
    const bool us=b.whiteToMove;
    const int to=Board::relativeSquare(m.to,us), f=to&7, t=pieceType(b.sq[m.from]);
    const bool pawn=t==1, minor=t==2 || t==3;
    double bonus=0;
    if (ply <= (level==2 ? 8 : 14)) {
        // Session habits apply to families of moves, never a sequence.
        const bool line = habit==0 ? to==18 || to==27 : habit==1 ? to==22 || to==14 :
                          habit==2 ? to==20 || to==27 : to==26 || to==28;
        if ((pawn || t==3) && line) bonus+=us ? .012 : .022;
        if (us && (to==28 || to==27 || to==26) && pawn) bonus+=.01;
    }
    if (level<3) return bonus;
    const bool primary=us!=x.reversed;
    // Mirror the same central break for the reversed Sicilian.
    if ((x.band[0]=='B' && x.band[1]=='2' && us) ||
        (x.band[0]=='A' && x.band[1]=='1' && b.sq[36]==B_PAWN && !us)) {
        if (pawn && to==27) bonus+=.015;
    }
    const bool wing = f<=1 || f>=6;
    bool aligned=false;
    switch(x.structure) {
        case Skeleton::IQP: aligned=primary ? pawn && f==3 : t==2 && to==27; break;
        case Skeleton::Carlsbad: aligned=primary ? pawn && f==1 : f>=4 && to>=24; break;
        case Skeleton::Hedgehog: aligned=pawn && (primary ? f==0 || f==4 : f==1 || f==3); break;
        case Skeleton::Hole: aligned=primary ? minor && to==35 : pawn && f==5; break;
        case Skeleton::Bind: aligned=primary ? minor && to>=18 : pawn && (f==1 || f==3); break;
        case Skeleton::Stonewall: aligned=primary ? to==36 || f==7 : pawn && f==2; break;
        case Skeleton::Hanging: aligned=primary ? pawn && (f==2 || f==3) : t==4 && (f==2 || f==3); break;
        case Skeleton::French: aligned=pawn && (primary ? f==5 || f==7 : f==2 || f==5); break;
        case Skeleton::Locked: aligned=pawn && (primary ? f<=2 : f>=5); break;
        case Skeleton::Benoni: aligned=pawn && (primary ? f==4 || f==5 : f==1); break;
        case Skeleton::Open: aligned=(t==4 && (f==3 || f==4)) || minor; break;
        case Skeleton::Fianchetto: aligned=to==14 || to==9 || (pawn && (to==27 || to==28)); break;
        default: break;
    }
    if (aligned) bonus+=.025;
    if (t==3 && pieceType(b.sq[m.to])==3 && x.plan==Plan::Wing) {
        int blocked=0;
        for(int i=8;i<56;++i) if(isColor(b.sq[i],us) && pieceType(b.sq[i])==1 &&
            ((i^(i>>3)^m.from^(m.from>>3))&1)==0 && b.sq[i+(us?8:-8)]) ++blocked;
        if(blocked>=2) bonus+=.01;
    }
    if (x.plan==Plan::Open && minor && to>=16) bonus+=.012;
    if (x.plan==Plan::Wing && pawn && wing) bonus+=.01;
    if (x.plan==Plan::Weakness && t==4 && to>=24) bonus+=.012;
    if (level==4) {
        const bool flank=b.sq[Board::relativeSquare(54,us)]==(us?B_BISHOP:W_BISHOP);
        const bool london=!us && b.sq[29]==W_BISHOP && b.sq[18]==W_PAWN && b.sq[20]==W_PAWN;
        if ((flank && ((to==20 && t==3)||(to==11 && t==5)||(f==7 && pawn))) ||
            (london && ((to==26 && pawn) || (to==17 && t==5)))) bonus+=.024;
    }
    return std::clamp(bonus,-.06,.06);
}

inline int pawnDamage(const Board& b,bool white) {
    int files[10]{}, damage=0;
    for (int i=0;i<64;++i) if (b.sq[i]==(white?W_PAWN:B_PAWN)) ++files[1+(i&7)];
    for(int f=1;f<=8;++f) if (files[f])
        damage+=files[f]-1+(!files[f-1] && !files[f+1]);
    return damage;
}

inline double positional(const Board& b, const Board& child, Move m, double value) {
    const bool us=b.whiteToMove;
    const int t=pieceType(b.sq[m.from]), to=Board::relativeSquare(m.to,us);
    double v=.012*(pawnDamage(b,us)-pawnDamage(child,us));
    if(t==1 && child.isPassedPawn(m.to)) v+=.02;
    if(t==2 && to>=26 && to<=45 && (to&7)>=2 && (to&7)<=5 && child.isAttacked(m.to,us)) v+=.016;
    if(t==4) {
        bool open=true;
        for(int i=m.to&7;i<64;i+=8) if(pieceType(child.sq[i])==1) open=false;
        if(open || to/8==6) v+=.018;
    }
    int bishops[2]{},colors[2]{};
    for(int i=0;i<64;++i) if(pieceType(child.sq[i])==3) {
        int side=isWhite(child.sq[i])==us;
        ++bishops[side];
        colors[side]|=1<<((i^(i>>3))&1);
    }
    if(bishops[1]>=2 && bishops[0]<2) v+=.012;
    if(bishops[1]==1 && bishops[0]==1 && colors[1]!=colors[0] && b.sq[m.to])
        v+=value<.45?.012:-.008;
    return std::clamp(v,-.04,.04);
}

inline double technique(const Board& b,const Board& child,Move m,Ending ending,int elo,double value) {
    if(ending==Ending::None) return 0;
    const bool us=b.whiteToMove;
    const int t=pieceType(b.sq[m.from]), k=child.findKing(us), other=child.findKing(!us);
    const bool safe=!child.isAttacked(m.to,!us);
    const int file=k&7, rank=k>>3;
    double score=0;
    if(t==6 && safe) {
        score+=.008*(range(m.from,27)-range(k,27));
        if(range(k,other)==2 && (file==(other&7)||rank==other/8)) score+=.016;
    }
    for(int i=0;i<64;++i) if(pieceType(child.sq[i])==1 && child.isPassedPawn(i)) {
        const bool ours=isColor(child.sq[i],us);
        const int toGoal=(i&7)+(isWhite(child.sq[i])?56:0);
        const int steps=range(i,toGoal);
        if(ours && m.to==i) score+=range(other,toGoal)>steps+1?.033:.011;
        if(!ours && t==6 && range(k,toGoal)<=steps && range(m.from,toGoal)>steps) score+=.024;
        if((ending==Ending::Rook || ending==Ending::Heavy) && t==4 && (m.to&7)==(i&7) &&
           (m.to<i)==isWhite(child.sq[i])) score+=.026;
    }
    if(safe) switch(ending) {
        case Ending::Pawn: if(t==6 && range(k,other)<range(m.from,other)) score+=.012; break;
        case Ending::Knight: if(t==2 && range(m.to,27)<=2) score+=.018; break;
        case Ending::Bishop: if(t==3 && std::abs((m.to&7)-file)>=2) score+=.014; break;
        case Ending::Rook: if(t==4 && Board::relativeSquare(m.to,us)/8==6) score+=.018; break;
        case Ending::Queen: if(t==5 && child.inCheck()) score+=.014; break;
        case Ending::Heavy: if((t==4 || t==5) && child.isAttacked(m.to,us)) score+=.014; break;
        default: break;
    }
    if(safe && value>=.68 && pieceType(b.sq[m.to])>=2 && child.whiteMaterial()+child.blackMaterial()==0)
        score+=.015;
    return std::clamp(score,-.06,.06)*strength(elo);
}
} // namespace cap
