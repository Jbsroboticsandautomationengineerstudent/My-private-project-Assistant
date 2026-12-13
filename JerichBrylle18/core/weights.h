// His deeper judgment (D-42), fitted to the results of his own play-outs of 16,000 positions
// taken from 20,058 real rated games (two study rounds; round 2 kept: +44 over round 1, +52 over
// the plain PeSTO judgment in core-vs-core matches). name: middlegame, endgame
static struct WInit { WInit() {
    W_MG[F_DOUBLED] = -3; W_EG[F_DOUBLED] = -3;
    W_MG[F_ISOLATED] = -3; W_EG[F_ISOLATED] = 1;
    W_MG[F_PROTECTED] = 2; W_EG[F_PROTECTED] = 9;
    W_MG[F_PASSED1] = 0; W_EG[F_PASSED1] = 2;
    W_MG[F_PASSED2] = 0; W_EG[F_PASSED2] = 4;
    W_MG[F_PASSED3] = 2; W_EG[F_PASSED3] = 9;
    W_MG[F_PASSED4] = 3; W_EG[F_PASSED4] = 9;
    W_MG[F_PASSED5] = 1; W_EG[F_PASSED5] = 5;
    W_MG[F_PASSED6] = 0; W_EG[F_PASSED6] = 0;
    W_MG[F_BPAIR] = 0; W_EG[F_BPAIR] = 1;
    W_MG[F_ROOK_OPEN] = 3; W_EG[F_ROOK_OPEN] = -2;
    W_MG[F_ROOK_SEMI] = -1; W_EG[F_ROOK_SEMI] = -2;
    W_MG[F_MOB_N] = 0; W_EG[F_MOB_N] = -1;
    W_MG[F_MOB_B] = 1; W_EG[F_MOB_B] = 1;
    W_MG[F_MOB_R] = 5; W_EG[F_MOB_R] = -2;
    W_MG[F_MOB_Q] = 3; W_EG[F_MOB_Q] = -2;
    W_MG[F_KATT_N] = 0; W_EG[F_KATT_N] = -2;
    W_MG[F_KATT_B] = 2; W_EG[F_KATT_B] = 0;
    W_MG[F_KATT_R] = 2; W_EG[F_KATT_R] = -1;
    W_MG[F_KATT_Q] = 1; W_EG[F_KATT_Q] = 0;
    W_MG[F_KATT_UNITS2] = 2; W_EG[F_KATT_UNITS2] = 0;
    W_MG[F_SHELTER_HOLE] = -4; W_EG[F_SHELTER_HOLE] = -1;
    W_MG[F_KING_OPEN] = -2; W_EG[F_KING_OPEN] = -4;
    W_MG[F_OUTPOST] = 3; W_EG[F_OUTPOST] = 4;
    W_MG[F_PAWN_THREAT] = -3; W_EG[F_PAWN_THREAT] = -1;
    W_MG[F_HANGING] = -3; W_EG[F_HANGING] = -2;
} } w_init_;
