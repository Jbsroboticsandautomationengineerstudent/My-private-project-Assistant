#import <Foundation/Foundation.h>
#import <UIKit/UIKit.h>
#import <CoreML/CoreML.h>
#import <objc/runtime.h>
#import <objc/message.h>
#import <substrate.h>
#import <dlfcn.h>
#import <dispatch/dispatch.h>
#import <QuartzCore/QuartzCore.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <stdio.h>
#include <stdarg.h>
#include <vector>
#include <string>
#include <algorithm>
#include <atomic>
#include <unordered_set>
#include <unordered_map>
#include "CAPChessBoard.hpp"

// ============================================================
// MARK: — Globals
// ============================================================
static NSMutableArray<NSString *> *capInAppLogEntries = nil;
static const NSUInteger kCAPMaxLogEntries = 200;
static NSString * const kCAPVersion = @"v5.0-MAIA16L";

static void CAPUILog(NSString *format, ...) __attribute__((format(__NSString__, 1, 2)));
static void CAPUILog(NSString *format, ...) {
    va_list args;
    va_start(args, format);
    NSString *message = [[NSString alloc] initWithFormat:format arguments:args];
    va_end(args);
    NSDateFormatter *df = [[NSDateFormatter alloc] init];
    [df setDateFormat:@"HH:mm:ss"];
    NSString *ts = [df stringFromDate:[NSDate date]];
    NSString *entry = [NSString stringWithFormat:@"[%@] %@", ts, message];
    fprintf(stderr, "%s\n", entry.UTF8String);
    fflush(stderr);
    @synchronized(capInAppLogEntries) {
        if (!capInAppLogEntries) capInAppLogEntries = [NSMutableArray new];
        [capInAppLogEntries addObject:entry];
        while (capInAppLogEntries.count > kCAPMaxLogEntries)
            [capInAppLogEntries removeObjectAtIndex:0];
    }
}

// ============================================================
// MARK: — SplitMix64 PRNG (deterministic per seed, zero flicker)
// ============================================================
static uint64_t splitMix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
static double splitMix64Double(uint64_t *state) {
    return (double)(splitMix64(state) >> 11) / (double)(1ULL << 53);
}

// ============================================================
// MARK: — Per-Game State
// ============================================================
struct CAPMaiaGameState {
    uint64_t gameSessionSalt;
    int      gameRepertoireWeapon; // 0,1,2
    int      plyCount;
    bool     isWhiteSide;
    double   lastMoveTimestamp;
    double   moveIntervalEMA;

    uint64_t prevBoardHash;
    std::unordered_set<uint64_t> seenBoardHashes;
    uint8_t  lastOurMoveFrom, lastOurMoveTo;

    std::unordered_map<int, float> lastPredictedOpponentProbs; // moveIndex -> prob
    float    prevSelfValue;
    float    prevExpectedValue;

    int      lockInMovesRemaining;
    int      surpriseShockMovesRemaining;
    bool     punishActive;
    int      microMissCount;
    float    opponentAccuracyEMA;

    int      prevPieceCount;

    void reset() {
        uint64_t seed = (uint64_t)arc4random() | ((uint64_t)arc4random() << 32);
        gameSessionSalt = seed;
        gameRepertoireWeapon = (int)(seed % 3);
        plyCount = 0;
        isWhiteSide = true;
        lastMoveTimestamp = CACurrentMediaTime();
        moveIntervalEMA = 5.0;
        prevBoardHash = 0;
        seenBoardHashes.clear();
        lastOurMoveFrom = lastOurMoveTo = 255;
        lastPredictedOpponentProbs.clear();
        prevSelfValue = 0.5f;
        prevExpectedValue = 0.5f;
        lockInMovesRemaining = 0;
        surpriseShockMovesRemaining = 0;
        punishActive = false;
        microMissCount = 0;
        opponentAccuracyEMA = 0.50f;
        prevPieceCount = 32;
    }
};
static CAPMaiaGameState capGameState;

// ============================================================
// MARK: — Maia toggle state
// ============================================================
static BOOL capMaiaToggleOn = NO; // tracks Chess.dylib's "Maia (Human-Like)" toggle
static thread_local bool capInMaiaHook = false; // re-entrancy guard

// ============================================================
// MARK: — Board tensor encoding (96 planes on 64 squares)
// ============================================================

// Maia-3 5m uses 96 planes:
//   0-11:  piece planes (P,N,B,R,Q,K, p,n,b,r,q,k) from side-to-move perspective
//  12-23:  piece planes from opponent perspective (repetition/history or mirror)
//  24-87:  additional feature planes (castling, en passant, etc.)
//  88-95:  reserved/padding
// The exact plane layout must match what Chess.dylib encodes in _MaiaGo.
// Since we intercept AFTER Chess.dylib builds the tensor, we don't need to re-encode.

// ============================================================
// MARK: — Move index mapping (4352 = 64*64 + 256 underpromotions)
// ============================================================

static int capMoveToIndex(const cap::Move &m) {
    return cap::Board::moveToIndex(const_cast<cap::Move&>(m));
}

// ============================================================
// MARK: — Softmax + sampling utilities
// ============================================================

static void capSoftmax(float *logits, int n, float temperature) {
    if (n <= 0) return;
    float maxL = logits[0];
    for (int i = 1; i < n; i++) maxL = fmaxf(maxL, logits[i]);
    float sum = 0;
    for (int i = 0; i < n; i++) {
        logits[i] = expf((logits[i] - maxL) / fmaxf(temperature, 0.01f));
        sum += logits[i];
    }
    if (sum > 0) for (int i = 0; i < n; i++) logits[i] /= sum;
}

// WDL -> win probability
static float capWDLToValue(const float *wdl) {
    // wdl is [1,3] logits: [win, draw, loss]
    float ew = expf(wdl[0]), ed = expf(wdl[1]), el = expf(wdl[2]);
    float s = ew + ed + el;
    if (s <= 0) return 0.5f;
    return fminf(0.99f, fmaxf(0.01f, (ew + 0.5f * ed) / s));
}

// ============================================================
// MARK: — MLModel hook: the 16-layer Maia engine
// ============================================================

// Original IMP storage
static IMP capOrigPrediction2 = NULL; // predictionFromFeatures:error:

static id capHookedPrediction(id self, SEL _cmd, id<MLFeatureProvider> features, NSError **error) {
    // Re-entrancy guard: if we're already inside the hook, pass through
    if (capInMaiaHook) {
        return ((id(*)(id,SEL,id,NSError**))capOrigPrediction2)(self, _cmd, features, error);
    }

    // Check if the Maia toggle is ON
    if (!capMaiaToggleOn) {
        return ((id(*)(id,SEL,id,NSError**))capOrigPrediction2)(self, _cmd, features, error);
    }

    // Check if this is a Maia model call by looking for our expected input features
    MLMultiArray *tokens = nil;
    MLMultiArray *selfElo = nil;
    MLMultiArray *oppoElo = nil;
    @try {
        tokens  = [[features featureValueForName:@"tokens"] multiArrayValue];
        selfElo = [[features featureValueForName:@"self_elo"] multiArrayValue];
        oppoElo = [[features featureValueForName:@"oppo_elo"] multiArrayValue];
    } @catch (...) {}

    if (!tokens || !selfElo || !oppoElo) {
        // Not a Maia model call — pass through untouched
        return ((id(*)(id,SEL,id,NSError**))capOrigPrediction2)(self, _cmd, features, error);
    }

    // Verify tensor shape [1, 64, 96]
    if (tokens.count != 1 * 64 * 96) {
        return ((id(*)(id,SEL,id,NSError**))capOrigPrediction2)(self, _cmd, features, error);
    }

    double wallStart = CACurrentMediaTime();
    capInMaiaHook = true;

    // ---- Read input Elo values ----
    int E = (int)selfElo[0].intValue;
    int oppoE = (int)oppoElo[0].intValue;
    E = MAX(0, MIN(5000, E));
    oppoE = MAX(0, MIN(5000, oppoE));

    // ---- Compute board hash from tensor bytes for caching ----
    uint64_t boardHash = 14695981039346656037ULL;
    float *tokenData = (float *)tokens.dataPointer;
    for (int i = 0; i < (int)tokens.count; i++) {
        uint32_t bits;
        memcpy(&bits, &tokenData[i], 4);
        boardHash ^= bits;
        boardHash *= 1099511628211ULL;
    }
    boardHash ^= ((uint64_t)E << 32);

    // ---- Detect new game (board hash change) ----
    int pieceCount = 0;
    // Count non-zero planes to estimate piece count (rough)
    for (int sq = 0; sq < 64; sq++) {
        bool hasPiece = false;
        for (int p = 0; p < 12; p++) {
            if (tokenData[sq * 96 + p] > 0.5f) { hasPiece = true; break; }
        }
        if (hasPiece) pieceCount++;
    }

    if (pieceCount > capGameState.prevPieceCount + 4 || capGameState.plyCount == 0) {
        capGameState.reset();
        CAPUILog(@"[MAIA-16L] New game detected, state reset");
    }
    capGameState.prevPieceCount = pieceCount;

    // ---- Determine side to move from tensor (plane 0-5 = our pieces) ----
    // Count if more pieces on planes 0-5 (white side) match typical white position
    // Actually, the model always encodes from side-to-move perspective
    bool whiteToMove = true; // We'll infer from plyCount parity
    if (capGameState.plyCount > 0) {
        whiteToMove = capGameState.isWhiteSide ? (capGameState.plyCount % 2 == 0)
                                                : (capGameState.plyCount % 2 == 1);
    }

    // ---- PASS 1: Run original CoreML at (E, oppoE_eff) ----
    // Update opponent accuracy EMA
    float oppoAccuracy = capGameState.opponentAccuracyEMA;
    float oppoEloEff = fminf(5000, fmaxf(0, E + (oppoAccuracy - 0.50f) * 320.0f));

    // Build feature provider for Pass 1 with adjusted oppo elo
    @autoreleasepool {
        // Create modified oppo_elo
        MLMultiArray *oppoEloAdj = [[MLMultiArray alloc] initWithShape:@[@1]
            dataType:MLMultiArrayDataTypeInt32 error:nil];
        oppoEloAdj[0] = @((int)oppoEloEff);

        // We need to build a feature provider with the adjusted oppo_elo
        NSDictionary *dict1 = @{
            @"tokens": [MLFeatureValue featureValueWithMultiArray:tokens],
            @"self_elo": [MLFeatureValue featureValueWithMultiArray:selfElo],
            @"oppo_elo": [MLFeatureValue featureValueWithMultiArray:oppoEloAdj]
        };
        MLDictionaryFeatureProvider *fp1 = [[MLDictionaryFeatureProvider alloc]
            initWithDictionary:dict1 error:nil];

        id<MLFeatureProvider> result1 = ((id(*)(id,SEL,id,NSError**))capOrigPrediction2)(
            self, _cmd, fp1, error);
        if (!result1 || (error && *error)) {
            capInMaiaHook = false;
            return result1;
        }

        MLMultiArray *moveLogits1 = [[result1 featureValueForName:@"move_logits"] multiArrayValue];
        MLMultiArray *valueLogits1 = [[result1 featureValueForName:@"value_logits"] multiArrayValue];
        if (!moveLogits1 || !valueLogits1 || moveLogits1.count != 4352) {
            capInMaiaHook = false;
            return result1;
        }

        float *ml1 = (float *)moveLogits1.dataPointer;
        float vl1[3] = {
            ((float *)valueLogits1.dataPointer)[0],
            ((float *)valueLogits1.dataPointer)[1],
            ((float *)valueLogits1.dataPointer)[2]
        };
        float V_now = capWDLToValue(vl1);

        // ---- Layer 14 Pre-Check: Opponent-Move Reader ----
        if (capGameState.plyCount >= 4) {
            if (V_now - capGameState.prevExpectedValue >= 0.08f) {
                capGameState.punishActive = true;
            } else {
                capGameState.punishActive = false;
            }
            if (capGameState.prevSelfValue - V_now >= 0.04f ||
                (V_now >= 0.38f && V_now <= 0.49f)) {
                capGameState.lockInMovesRemaining = 3;
            }
        }

        // ---- Compute dynamic Elo lift ----
        float eloScale = fminf(1.0f, fmaxf(0.0f, (E - 1000.0f) / 1200.0f));
        float dE = 100.0f + eloScale * 50.0f;
        if (capGameState.lockInMovesRemaining > 0) dE += 70.0f;
        if (capGameState.punishActive) dE += 90.0f;
        int E_plus = MIN(5000, E + (int)dE);

        // ---- PASS 2: Run CoreML at (E+dE, oppoE_eff) for sharper logits ----
        MLMultiArray *selfEloPlus = [[MLMultiArray alloc] initWithShape:@[@1]
            dataType:MLMultiArrayDataTypeInt32 error:nil];
        selfEloPlus[0] = @(E_plus);

        NSDictionary *dict2 = @{
            @"tokens": [MLFeatureValue featureValueWithMultiArray:tokens],
            @"self_elo": [MLFeatureValue featureValueWithMultiArray:selfEloPlus],
            @"oppo_elo": [MLFeatureValue featureValueWithMultiArray:oppoEloAdj]
        };
        MLDictionaryFeatureProvider *fp2 = [[MLDictionaryFeatureProvider alloc]
            initWithDictionary:dict2 error:nil];

        id<MLFeatureProvider> result2 = ((id(*)(id,SEL,id,NSError**))capOrigPrediction2)(
            self, _cmd, fp2, error);
        float ml2[4352];
        if (result2) {
            MLMultiArray *moveLogits2 = [[result2 featureValueForName:@"move_logits"] multiArrayValue];
            if (moveLogits2 && moveLogits2.count == 4352) {
                memcpy(ml2, (float *)moveLogits2.dataPointer, sizeof(ml2));
            } else {
                memcpy(ml2, ml1, sizeof(ml2));
            }
        } else {
            memcpy(ml2, ml1, sizeof(ml2));
        }

        // ---- Layer 1: Blend logits ----
        float alpha = 0.36f + eloScale * 0.14f; // 0.36 -> 0.50
        if (capGameState.lockInMovesRemaining > 0 || capGameState.punishActive) {
            alpha = fminf(0.58f, alpha + 0.08f);
        }
        float z_blend[4352];
        for (int i = 0; i < 4352; i++) {
            z_blend[i] = (1.0f - alpha) * ml1[i] + alpha * ml2[i];
        }

        // ---- Layer 2: Candidate gate ----
        // Find top K moves by z_blend (K=5 normal, K=6 punish)
        int K = capGameState.punishActive ? 6 : 5;
        struct Candidate {
            int idx;
            float z;
            float p;
            float EV;      // 2-ply expected value
            float EV_worst;
            float humanNudge;
            float z_final;
            bool isReflex;
            bool isBrilliant;
            bool isTrap;
        };
        std::vector<Candidate> cands;
        cands.reserve(K + 2);

        // Softmax z_blend to get probabilities for gating
        float p_blend[4352];
        memcpy(p_blend, z_blend, sizeof(p_blend));
        capSoftmax(p_blend, 4352, 1.0f);

        // Collect top K by logit value
        std::vector<std::pair<float,int>> sorted_moves;
        sorted_moves.reserve(4352);
        for (int i = 0; i < 4352; i++) sorted_moves.push_back({z_blend[i], i});
        std::partial_sort(sorted_moves.begin(), sorted_moves.begin() + MIN(K+10, 4352),
                          sorted_moves.end(), [](auto &a, auto &b){ return a.first > b.first; });

        for (int i = 0; i < MIN(K+10, (int)sorted_moves.size()); i++) {
            if ((int)cands.size() >= K && p_blend[sorted_moves[i].second] < 0.015f) break;
            if ((int)cands.size() >= K) break;
            Candidate c{};
            c.idx = sorted_moves[i].second;
            c.z = sorted_moves[i].first;
            c.p = p_blend[c.idx];
            c.EV = V_now;
            c.EV_worst = V_now;
            c.isReflex = false;
            c.isBrilliant = false;
            c.isTrap = false;
            c.humanNudge = 0;
            cands.push_back(c);
        }
        if (cands.size() < 2 && sorted_moves.size() >= 2) {
            for (int i = (int)cands.size(); i < 2 && i < (int)sorted_moves.size(); i++) {
                Candidate c{};
                c.idx = sorted_moves[i].second;
                c.z = sorted_moves[i].first;
                c.p = p_blend[c.idx];
                c.EV = V_now; c.EV_worst = V_now;
                c.isReflex = c.isBrilliant = c.isTrap = false;
                c.humanNudge = 0;
                cands.push_back(c);
            }
        }

        // ---- Layer 11: Reflex Gate ----
        bool isReflexMove = false;
        if (cands.size() > 0 && cands[0].p >= 0.72f && !capGameState.punishActive) {
            isReflexMove = true;
            cands[0].isReflex = true;
        }

        // ---- Layer 12: Surprise shock detection ----
        if (capGameState.plyCount >= 4) {
            float valDrop = capGameState.prevSelfValue - V_now;
            if (valDrop >= 0.15f) {
                capGameState.surpriseShockMovesRemaining = 2;
            }
        }

        // ---- Layer 13: Opponent accuracy EMA update ----
        if (capGameState.plyCount >= 2) {
            float expectedSwing = capGameState.prevExpectedValue - V_now;
            float normAcc = 1.0f - fminf(1.0f, fmaxf(0.0f, fabsf(expectedSwing) * 3.0f));
            capGameState.opponentAccuracyEMA =
                0.85f * capGameState.opponentAccuracyEMA + 0.15f * normAcc;
        }

        // ---- Layers 3/4: Per-candidate EV via pass1/pass2 differential ----
        for (auto &c : cands) {
            float logitGain = ml2[c.idx] - ml1[c.idx];
            c.EV = V_now + logitGain * 0.008f;
            c.EV = fminf(0.99f, fmaxf(0.01f, c.EV));
            c.EV_worst = c.EV - (1.0f - capGameState.opponentAccuracyEMA) * 0.04f;
        }

        // ---- Layer 8/10/14: Dynamic Grace Zone (blunder damping) ----
        float delta_state, lambda_state;
        if (capGameState.punishActive) {
            delta_state = 0.025f; lambda_state = 14.0f;
        } else if (V_now >= 0.68f) {
            delta_state = 0.032f; lambda_state = 12.5f;
        } else if (capGameState.lockInMovesRemaining > 0) {
            delta_state = 0.038f; lambda_state = 11.5f;
        } else if (capGameState.plyCount <= 12) {
            delta_state = 0.038f; lambda_state = 10.5f;
        } else {
            delta_state = 0.065f; lambda_state = 9.0f;
        }

        float EV_max = -999.0f;
        for (auto &c : cands) EV_max = fmaxf(EV_max, c.EV);

        for (auto &c : cands) {
            float excessLoss = fmaxf(0.0f, EV_max - c.EV - delta_state);
            c.z_final = c.z - lambda_state * excessLoss + c.humanNudge;
        }

        // ---- Layer 15: Plan continuity (boost same destination square) ----
        if (capGameState.lastOurMoveTo != 255) {
            for (auto &c : cands) {
                int toSq = c.idx % 64;
                int fromSq = (c.idx < 4096) ? (c.idx / 64) : -1;
                if (toSq == capGameState.lastOurMoveTo ||
                    fromSq == (int)capGameState.lastOurMoveTo) {
                    c.z_final += 0.15f;
                }
            }
        }

        // ---- Layer 16: Draw awareness (repetition avoidance) ----
        int repCount = 0;
        if (capGameState.seenBoardHashes.count(boardHash)) repCount++;
        if (repCount > 0 && V_now > 0.52f) {
            for (auto &c : cands) c.z_final -= 0.3f * repCount;
        } else if (repCount > 0 && V_now < 0.40f) {
            for (auto &c : cands) c.z_final += 0.15f * repCount;
        }

        // ---- Layer 6: Temperature ----
        float H = 0;
        {
            float topP[20];
            int nTop = MIN(20, (int)cands.size());
            for (int i = 0; i < nTop; i++) topP[i] = cands[i].p;
            for (int i = 0; i < nTop; i++) {
                if (topP[i] > 1e-7f) H -= topP[i] * logf(topP[i]);
            }
        }
        float T_base = 0.84f - fminf(0.24f, eloScale * 0.24f); // 0.84 at 1000, 0.60 at 2400+
        float shockBump = (capGameState.surpriseShockMovesRemaining > 0) ? 0.11f : 0.0f;
        float clockBump = (capGameState.moveIntervalEMA < 2.2) ? 0.07f : 0.0f;
        float repTighten = (repCount > 0 && V_now > 0.52f) ? 0.12f : 0.0f;
        float focusTighten = (capGameState.punishActive ? 0.14f : 0.0f)
                           + (capGameState.lockInMovesRemaining > 0 ? 0.09f : 0.0f)
                           + (V_now >= 0.68f ? 0.06f : 0.0f)
                           + repTighten;
        float T = fminf(1.12f, fmaxf(0.50f,
            T_base + 0.20f * fminf(1.0f, H / 2.2f) + shockBump + clockBump - focusTighten));

        // ---- Layer 7/9: Sampling ----
        // Apply temperature and sort
        std::vector<float> z_T(cands.size());
        for (int i = 0; i < (int)cands.size(); i++) z_T[i] = cands[i].z_final;
        capSoftmax(z_T.data(), (int)z_T.size(), T);

        // Top-p nucleus
        float topP_cutoff = 0.96f - eloScale * 0.08f; // 0.96 at low, 0.88 at high
        std::vector<std::pair<float,int>> sorted_cands;
        for (int i = 0; i < (int)cands.size(); i++) sorted_cands.push_back({z_T[i], i});
        std::sort(sorted_cands.begin(), sorted_cands.end(),
                  [](auto &a, auto &b){ return a.first > b.first; });

        float cumP = 0;
        int nucleus_n = 0;
        for (auto &[p, idx] : sorted_cands) {
            cumP += p;
            nucleus_n++;
            if (cumP >= topP_cutoff && nucleus_n >= 2) break;
        }

        // Sample 3 moves without replacement using SplitMix64
        uint64_t rngState = boardHash ^ capGameState.gameSessionSalt;
        int picks[3] = {-1, -1, -1};
        for (int pick = 0; pick < 3 && pick < nucleus_n; pick++) {
            // Renormalize
            float sumW = 0;
            for (int i = 0; i < nucleus_n; i++) {
                bool used = false;
                for (int j = 0; j < pick; j++) if (picks[j] == sorted_cands[i].second) used = true;
                if (!used) sumW += sorted_cands[i].first;
            }
            float r = (float)splitMix64Double(&rngState) * sumW;
            float acc = 0;
            for (int i = 0; i < nucleus_n; i++) {
                bool used = false;
                for (int j = 0; j < pick; j++) if (picks[j] == sorted_cands[i].second) used = true;
                if (used) continue;
                acc += sorted_cands[i].first;
                if (acc >= r || i == nucleus_n - 1) {
                    picks[pick] = sorted_cands[i].second;
                    break;
                }
            }
        }
        if (isReflexMove) picks[0] = 0; // Always pick top1 for reflex

        // ---- Write final scores back into MLMultiArray ----
        // Create output with modified move_logits that rank our picks highest
        // We write large logits for our top 3 picks so Chess.dylib draws them as arrows
        float *outLogits = (float *)moveLogits1.dataPointer;

        // First, suppress all logits
        for (int i = 0; i < 4352; i++) outLogits[i] = -100.0f;

        // Then set our picks with descending scores
        for (int i = 0; i < 3; i++) {
            if (picks[i] < 0 || picks[i] >= (int)cands.size()) continue;
            int moveIdx = cands[picks[i]].idx;
            outLogits[moveIdx] = 10.0f - (float)i * 2.0f; // 10, 8, 6
        }

        // Value logits: keep original (Chess.dylib uses them for display percentages)
        // The WDL logits from result1 are already in the output

        // ---- Update game state ----
        capGameState.plyCount++;
        capGameState.prevSelfValue = V_now;
        if (picks[0] >= 0 && picks[0] < (int)cands.size()) {
            int pickedMoveIdx = cands[picks[0]].idx;
            capGameState.prevExpectedValue = cands[picks[0]].EV;
            capGameState.lastOurMoveFrom = (pickedMoveIdx < 4096)
                ? (uint8_t)(pickedMoveIdx / 64) : 255;
            capGameState.lastOurMoveTo = (uint8_t)(pickedMoveIdx % 64);
        }
        if (capGameState.lockInMovesRemaining > 0) capGameState.lockInMovesRemaining--;
        if (capGameState.surpriseShockMovesRemaining > 0) capGameState.surpriseShockMovesRemaining--;
        capGameState.prevBoardHash = boardHash;
        capGameState.seenBoardHashes.insert(boardHash);

        double elapsed_ms = (CACurrentMediaTime() - wallStart) * 1000.0;

        // Determine state string
        const char *stateStr = "NORM";
        if (isReflexMove) stateStr = "REFLEX";
        else if (capGameState.punishActive) stateStr = "PUNISH";
        else if (capGameState.lockInMovesRemaining > 0) stateStr = "LOCK";
        else if (V_now >= 0.68f) stateStr = "CONV";
        else if (capGameState.surpriseShockMovesRemaining > 0) stateStr = "SHK";

        const char *phaseStr = "MID";
        if (capGameState.plyCount <= 14) phaseStr = "OPN";
        else if (pieceCount <= 10) phaseStr = "END";

        // Pick move index for log
        int pickedIdx = (picks[0] >= 0 && picks[0] < (int)cands.size()) ? cands[picks[0]].idx : -1;
        cap::Move pickedMove = cap::Board::indexToMove(pickedIdx, whiteToMove);

        CAPUILog(@"[MAIA-16L] E=%d/%d V=%.2f H=%.1f T=%.2f st=%s ph=%s raw=%d -> pick=%s(%.0f%%) %.0fms",
                 E, (int)oppoEloEff, V_now, H, T, stateStr, phaseStr,
                 cands.size() > 0 ? cands[0].idx : -1,
                 pickedMove.uci, cands.size() > 0 ? cands[picks[0] >= 0 ? picks[0] : 0].p * 100 : 0,
                 elapsed_ms);

        capInMaiaHook = false;
        return result1; // Return the modified result1 (we wrote into its MLMultiArray in-place)
    } // @autoreleasepool
}

// Hook for the 3-argument variant (predictionFromFeatures:options:error:)
static IMP capOrigPrediction3 = NULL;
static id capHookedPrediction3(id self, SEL _cmd, id<MLFeatureProvider> features, id options, NSError **error) {
    if (capInMaiaHook || !capMaiaToggleOn) {
        return ((id(*)(id,SEL,id,id,NSError**))capOrigPrediction3)(self, _cmd, features, options, error);
    }
    // Check if this is a Maia call
    MLMultiArray *tokens = nil;
    @try { tokens = [[features featureValueForName:@"tokens"] multiArrayValue]; } @catch (...) {}
    if (!tokens || tokens.count != 64 * 96) {
        return ((id(*)(id,SEL,id,id,NSError**))capOrigPrediction3)(self, _cmd, features, options, error);
    }
    // Delegate to the 2-arg hook logic
    return capHookedPrediction(self, @selector(predictionFromFeatures:error:), features, error);
}

// ============================================================
// MARK: — Debug Log Viewer
// ============================================================

static char kCAPDebugLogBtnKey;

static void CAPShowDebugLog(UIView *fromView) {
    UIViewController *presenter = fromView.window.rootViewController;
    while (presenter.presentedViewController) presenter = presenter.presentedViewController;
    if (!presenter) return;
    NSString *text;
    @synchronized(capInAppLogEntries) {
        text = capInAppLogEntries.count > 0
            ? [capInAppLogEntries componentsJoinedByString:@"\n"]
            : @"(no log entries yet)";
    }
    UIViewController *logVC = [[UIViewController alloc] init];
    logVC.title = @"CAP Debug Log";
    logVC.view.backgroundColor = [UIColor blackColor];
    UITextView *tv = [[UITextView alloc] initWithFrame:logVC.view.bounds];
    tv.autoresizingMask = UIViewAutoresizingFlexibleWidth | UIViewAutoresizingFlexibleHeight;
    tv.backgroundColor = [UIColor blackColor];
    tv.textColor = [UIColor greenColor];
    tv.font = [UIFont fontWithName:@"Menlo" size:11];
    tv.editable = NO;
    tv.text = text;
    [logVC.view addSubview:tv];
    logVC.navigationItem.rightBarButtonItem =
        [[UIBarButtonItem alloc] initWithTitle:@"Close" style:UIBarButtonItemStyleDone
            target:presenter action:@selector(dismissViewControllerAnimated:completion:)];
    UINavigationController *nav = [[UINavigationController alloc] initWithRootViewController:logVC];
    nav.modalPresentationStyle = UIModalPresentationPageSheet;
    [presenter presentViewController:nav animated:YES completion:^{
        [tv scrollRangeToVisible:NSMakeRange(tv.text.length > 0 ? tv.text.length - 1 : 0, 1)];
    }];
}

// Find the pause/settings button in Chess.dylib's assistant panel
static UIButton *CAPFindPauseButton(UIView *root) {
    if ([root isKindOfClass:UIButton.class]) {
        UIButton *b = (UIButton *)root;
        NSString *t = [b titleForState:UIControlStateNormal];
        if ([t containsString:@"ause"] || [t containsString:@"esume"] || [t containsString:@"ettings"])
            return b;
    }
    for (UIView *sub in root.subviews) {
        UIButton *found = CAPFindPauseButton(sub);
        if (found) return found;
    }
    return nil;
}

static void CAPInsertDebugLogButton(id panel) {
    if (![panel isKindOfClass:UIView.class]) return;
    UIButton *existing = objc_getAssociatedObject(panel, &kCAPDebugLogBtnKey);
    if ([existing isDescendantOfView:(UIView *)panel]) return;
    UIButton *pause = CAPFindPauseButton((UIView *)panel);
    if (!pause) return;
    UIView *child = pause;
    UIStackView *stack = nil;
    while (child.superview) {
        UIView *parent = child.superview;
        if ([parent isKindOfClass:UIStackView.class] &&
            [((UIStackView *)parent).arrangedSubviews containsObject:child]) {
            stack = (UIStackView *)parent;
            break;
        }
        child = parent;
    }
    if (!stack) return;
    NSUInteger idx = [stack.arrangedSubviews indexOfObject:child];
    if (idx == NSNotFound) return;
    UIButton *btn = [UIButton buttonWithType:UIButtonTypeSystem];
    [btn setTitle:@"Debug Log" forState:UIControlStateNormal];
    btn.titleLabel.font = [UIFont systemFontOfSize:15 weight:UIFontWeightMedium];
    [btn addTarget:panel action:@selector(cap_showDebugLog) forControlEvents:UIControlEventTouchUpInside];
    [stack insertArrangedSubview:btn atIndex:idx + 1];
    objc_setAssociatedObject(panel, &kCAPDebugLogBtnKey, btn, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
}

// ============================================================
// MARK: — %hook CHSettingsPanel (debug log button only)
// ============================================================

%hook CHSettingsPanel
- (void)build {
    %orig;
    CAPInsertDebugLogButton(self);
}
- (void)populate {
    %orig;
    CAPInsertDebugLogButton(self);
}
%new
- (void)cap_showDebugLog {
    CAPShowDebugLog((UIView *)self);
}
%end

// ============================================================
// MARK: — Maia toggle observer
// ============================================================

static void CAPObserveMaiaToggle(void) {
    NSUserDefaults *ud = [NSUserDefaults standardUserDefaults];
    capMaiaToggleOn = [ud boolForKey:@"ChessAssist_UseMaia"];

    // Observe changes
    [[NSNotificationCenter defaultCenter] addObserverForName:NSUserDefaultsDidChangeNotification
        object:nil queue:[NSOperationQueue mainQueue]
        usingBlock:^(NSNotification *note) {
            BOOL newVal = [[NSUserDefaults standardUserDefaults] boolForKey:@"ChessAssist_UseMaia"];
            if (newVal != capMaiaToggleOn) {
                capMaiaToggleOn = newVal;
                CAPUILog(@"[MAIA-16L] Maia toggle: %@", newVal ? @"ON" : @"OFF");
                if (!newVal) {
                    // Reset game state when turning off
                    capGameState.reset();
                }
            }
        }];
}

// ============================================================
// MARK: — %ctor
// ============================================================

%ctor {
    @autoreleasepool {
        CAPUILog(@"loaded %@ (ChessAssistantPro)", kCAPVersion);

        // Initialize game state
        capGameState.reset();

        // Observe Maia toggle
        CAPObserveMaiaToggle();
        CAPUILog(@"[MAIA-16L] Maia toggle initial: %@", capMaiaToggleOn ? @"ON" : @"OFF");

        // Hook MLModel predictionFromFeatures:error: via MSHookMessageEx
        Class mlModelClass = objc_getClass("MLModel");
        if (mlModelClass) {
            // Hook 2-arg selector
            SEL sel2 = @selector(predictionFromFeatures:error:);
            Method m2 = class_getInstanceMethod(mlModelClass, sel2);
            if (m2) {
                capOrigPrediction2 = method_getImplementation(m2);
                method_setImplementation(m2, (IMP)capHookedPrediction);
                CAPUILog(@"[HOOK] MLModel predictionFromFeatures:error: hooked");
            } else {
                CAPUILog(@"[HOOK] WARNING: MLModel predictionFromFeatures:error: not found");
            }

            // Hook 3-arg selector
            SEL sel3 = @selector(predictionFromFeatures:options:error:);
            Method m3 = class_getInstanceMethod(mlModelClass, sel3);
            if (m3) {
                capOrigPrediction3 = method_getImplementation(m3);
                method_setImplementation(m3, (IMP)capHookedPrediction3);
                CAPUILog(@"[HOOK] MLModel predictionFromFeatures:options:error: hooked");
            }
        } else {
            CAPUILog(@"[HOOK] WARNING: MLModel class not found");
        }

        // Log Chess.dylib presence
        BOOL chessDylibPresent = NO;
        for (uint32_t i = 0; i < _dyld_image_count(); i++) {
            const char *name = _dyld_get_image_name(i);
            if (name && strstr(name, "/Chess.dylib")) {
                chessDylibPresent = YES;
                CAPUILog(@"Chess.dylib host found at %s", name);
                break;
            }
        }
        if (!chessDylibPresent)
            CAPUILog(@"WARNING: Chess.dylib NOT FOUND");

        CAPUILog(@"[MAIA-16L] Ready — SF16 untouched when Maia OFF, 16-layer upgrade when Maia ON");
    }
}
