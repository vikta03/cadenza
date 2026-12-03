// FORGE v2 — Phase 1b: clean, high-selectivity single-thread alpha-beta search.
// GPL-3.0-or-later.
//
// Phase 1b upgrades over Phase 1a:
//  - Threat-aware butterfly history + pawn-structure history + 6-ply contHist
//  - 6-table correction history (pawn, minor, white/black non-pawn, cont2, prevMove)
//  - 1024-scaled fractional LMR + hindsight deeper/shallower LMR re-search
//  - Two-stage IIR, tighter qsearch SEE (>= 0), capture futility + capHist SEE pruning
//  - Singular extensions from depth 5 + double/negative extensions

#include "search.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <iostream>
#include <mutex>
#include <sstream>
#include <thread>

#include "movegen.h"
#include "movepick.h"
#include "nnue_v2.h"
#include "syzygy.h"
#include "tt.h"
#include "uci.h"

namespace boring {

namespace Search {

int               Threads      = 1;
int               MoveOverhead = 30;
int               MultiPV      = 1;
std::atomic<bool> Ponder{false};
bool              AdaptiveTime = true;
int               Contempt     = 0;

}  // namespace Search

using namespace Search;

namespace {

enum NodeType { NonPV, PV, Root };

// --------------------------------------------------------------- SPSA tunable params
// Zero-overhead constexpr in standard builds; UCI spin options when -DFORGE_TUNE;
// thread_local ints when -DFORGE_EMBED_SPSA.
#ifdef FORGE_EMBED_SPSA
#define FORGE_TUNE_PARAM(Name, Default, MinV, MaxV) thread_local int Name = Default;
#elif defined(FORGE_TUNE)
#define FORGE_TUNE_PARAM(Name, Default, MinV, MaxV) int Name = Default;
#else
#define FORGE_TUNE_PARAM(Name, Default, MinV, MaxV) constexpr int Name = Default;
#endif

#ifdef FORGE_TUNE_HEADER
#include FORGE_TUNE_HEADER
#else
#define FORGE_TUNE_PARAMS(X)           \
    X(CorrScale, 40, 10, 100)          \
    X(EvalHistMul, 4, 1, 16)           \
    X(RazorBase, 105, 20, 300)         \
    X(RazorQuad, 55, 15, 150)          \
    X(RfpMargin, 42, 15, 100)          \
    X(RfpImp, 24, 0, 80)               \
    X(NmpEvalDiv, 48, 16, 128)         \
    X(NmpSeMul, 5, 0, 20)              \
    X(NmpSeBase, 70, 0, 200)           \
    X(ProbcutMargin, 45, 15, 150)      \
    X(ProbcutImp, 15, 0, 60)           \
    X(LmrQuietBase, 72, 20, 150)       \
    X(LmrQuietDiv, 215, 120, 400)      \
    X(LmrNoisyBase, 25, 0, 100)        \
    X(LmrNoisyDiv, 325, 150, 600)      \
    X(LmrTtPv, 768, 0, 2048)           \
    X(LmrNotImp, 768, 0, 2048)         \
    X(LmrCutQuiet, 1280, 0, 2560)      \
    X(LmrCutNoisy, 768, 0, 2048)       \
    X(LmrTtCap, 768, 0, 2048)          \
    X(LmrCutoff, 1024, 0, 2560)        \
    X(LmrHistDiv, 11000, 4000, 25000)  \
    X(CapFutBase, 45, 0, 150)          \
    X(CapFutMul, 40, 10, 120)          \
    X(SeeNoisyMul, 160, 40, 350)       \
    X(HistPruneMul, 3500, 1000, 9000)  \
    X(FutBase, 42, 0, 150)             \
    X(FutMul, 44, 10, 120)             \
    X(SeeQuietMul, 25, 8, 80)          \
    X(SeBetaMul, 32, 8, 80)            \
    X(SeDoubleMargin, 18, 4, 60)       \
    X(AspDelta, 8, 4, 32)
#endif

#ifdef FORGE_V2_TUNE_HEADER
#include FORGE_V2_TUNE_HEADER
#else
#define FORGE_V2_TUNE_PARAMS(X)        \
    X(RfpCorrMul, 24, 0, 80)           \
    X(LmrCorrMul, 32, 0, 128)          \
    X(TmMtg, 20, 12, 36)               \
    X(TmIncPct, 92, 60, 100)           \
    X(TmMaxMul, 38, 20, 65)            \
    X(TmRampBase, 82, 60, 100)         \
    X(TmStabMin, 78, 50, 100)          \
    X(TmStabMax, 135, 105, 180)        \
    X(TmEffortBase, 155, 110, 220)     \
    X(TmEffortMul, 85, 30, 150)        \
    X(TmNextPred, 105, 50, 175)        \
    X(TmMinFloor, 55, 30, 85)
#endif

#define FORGE_ALL_TUNE_PARAMS(X)       \
    FORGE_TUNE_PARAMS(X)               \
    FORGE_V2_TUNE_PARAMS(X)

namespace TP {
FORGE_ALL_TUNE_PARAMS(FORGE_TUNE_PARAM)
}  // namespace TP

// --------------------------------------------------------------- LMR tables & worker state

struct alignas(64) Worker {
    ButterflyHistory    mainHistory;
    PawnHistory         pawnHistory;
    CaptureHistory      captureHistory;
    ContinuationHistory continuationHistory;
    CounterMoveHistory  counterMoves;
    CorrectionHistory   corrHistory;
#ifdef S1C_MOD
    LowPlyHistory       lowPlyHistory;
#endif
    PieceToHistory      sentinelContinuation;
    NNUEv2::ActiveStack accum;

    std::vector<RootMove> rootMoves;
    std::vector<RootMove> completedRootMoves;

    int                   threadIdx      = 0;
    uint64_t              nodes          = 0;
    std::atomic<uint64_t> atomicNodes{0};
    uint64_t              evalCount      = 0;
    int                   rootDepth      = 0;
    int                   completedDepth = 0;
    int                   selDepth       = 0;
    int                   pvIdx          = 0;
    int                   nmpMinPly      = 0;
    Color                 rootColor      = WHITE;
    bool                  silent         = false;
    bool                  restrictedRoot = false;
#ifdef C4_OPTIMISM
    int                   optimism[COLOR_NB] = {0, 0};
#endif

    void clear() {
        mainHistory.clear();
        pawnHistory.clear();
        captureHistory.clear();
        continuationHistory.clear();
        counterMoves.clear();
        corrHistory.clear();
#ifdef S1C_MOD
        lowPlyHistory.clear();
#endif
        sentinelContinuation = PieceToHistory{};
        rootMoves.clear();
        completedRootMoves.clear();
        nodes = evalCount = 0;
        atomicNodes.store(0, std::memory_order_relaxed);
        rootDepth = completedDepth = selDepth = pvIdx = nmpMinPly = 0;
#ifdef C4_OPTIMISM
        optimism[WHITE] = optimism[BLACK] = 0;
#endif
    }
};

#ifdef FORGE_EMBED_SPSA
struct EmbedState {
    Worker             workerObj;
    TranspositionTable ttObj;
    TimeManager        timeObj;
    LimitsType         limitsObj;
    int                lmrObj[2][64][64]{};
    std::atomic<bool>  stoppedObj{false};
};

thread_local EmbedState* g_embed = nullptr;

#define worker  (g_embed->workerObj)
#define TT      (g_embed->ttObj)
#define Time    (g_embed->timeObj)
#define Limits  (g_embed->limitsObj)
#define LMR     (g_embed->lmrObj)
#define Stopped (g_embed->stoppedObj)
#else
// Scaled by 1024: [0]=quiet, [1]=noisy.
int                                    LMR[2][64][64];
std::vector<std::unique_ptr<Worker>>   Workers;
std::vector<std::thread>               HelperThreads;
#if defined(__GNUC__) && !defined(_WIN32)
thread_local __attribute__((tls_model("initial-exec"))) Worker* CurrentWorker = nullptr;
#else
thread_local Worker* CurrentWorker = nullptr;
#endif
TimeManager                            Time;
LimitsType                             Limits;

std::atomic<bool> Stopped{false};

#define worker (*CurrentWorker)

void ensure_workers(int count) {
    count = std::clamp(count, 1, 256);
    if (int(Workers.size()) != count) {
        Workers.resize(size_t(count));
        for (int i = 0; i < count; ++i) {
            if (!Workers[i]) {
                Workers[i]            = std::make_unique<Worker>();
                Workers[i]->threadIdx = i;
            }
        }
    }
    if (!CurrentWorker)
        CurrentWorker = Workers[0].get();
}

uint64_t total_nodes() {
    uint64_t sum = 0;
    for (const auto& w : Workers) {
        if (!w)
            continue;
        if (w.get() == CurrentWorker)
            sum += w->nodes;
        else
            sum += w->atomicNodes.load(std::memory_order_relaxed);
    }
    return sum;
}

void join_helpers() {
    for (auto& th : HelperThreads)
        if (th.joinable())
            th.join();
    HelperThreads.clear();
}
#endif

std::atomic<bool>       Running{false};
std::atomic<bool>       Pondering{false};
std::atomic<bool>       StopOnPonderHit{false};
std::thread             SearchThread;
std::mutex              OutputMutex;
std::condition_variable OutputReady;
bool                    ExplicitStop = false;

// --------------------------------------------------------------- helpers

constexpr int RULE50_TT_THRESHOLD = 48;

inline Key tt_key(const Position& pos) {
    const int clock = pos.rule50_count();
    if (clock < RULE50_TT_THRESHOLD)
        return pos.key();

    uint64_t tag = uint64_t(clock) + 0x9e3779b97f4a7c15ULL;
    tag          = (tag ^ (tag >> 30)) * 0xbf58476d1ce4e5b9ULL;
    tag          = (tag ^ (tag >> 27)) * 0x94d049bb133111ebULL;
    return pos.key() ^ (tag ^ (tag >> 31));
}

inline Value eval_raw(const Position& pos) {
    const Value v = worker.accum.evaluate(pos);
    ++worker.evalCount;
#ifndef NDEBUG
    if ((worker.evalCount & 255) == 0)
        assert(v == NNUEv2::evaluate_full_global(pos));
#endif
    return v;
}

inline Value cached_static_eval(const Position& pos, TTEntry* tte, const TTEntry& ttData) {
    Value value = ttData.eval();
    if (value == VALUE_NONE) {
        value = eval_raw(pos);
        if (Search::Threads == 1)
            TT.store_eval(tte, value);
    }
    return value;
}

inline Value value_to_tt(Value v, int ply) {
    assert(v != VALUE_NONE);
    return is_win(v) ? Value(v + ply) : is_loss(v) ? Value(v - ply) : v;
}

inline Value value_from_tt(Value v, int ply, int rule50) {
    if (v == VALUE_NONE)
        return VALUE_NONE;
    if (is_win(v)) {
        if (VALUE_MATE - v > 99 - rule50)
            return VALUE_MATE_IN_MAX_PLY - 1;
        return Value(v - ply);
    }
    if (is_loss(v)) {
        if (VALUE_MATE + v > 99 - rule50)
            return VALUE_MATED_IN_MAX_PLY + 1;
        return Value(v + ply);
    }
    return v;
}

inline void update_pv(Move* pv, Move move, const Move* childPv) {
    *pv++ = move;
    if (childPv)
        while (*childPv != MOVE_NONE)
            *pv++ = *childPv++;
    *pv = MOVE_NONE;
}

inline Value draw_value(const Position& pos) {
    if (Search::Contempt == 0)
        return VALUE_DRAW;
    return pos.side_to_move() == worker.rootColor ? Value(-Search::Contempt)
                                                  : Value(Search::Contempt);
}

// ------------------------------------------------------ correction history

inline bool cont2_key(const Position& pos, const Stack* ss, Key& out) {
#ifdef S1B_CORRHIST
    (void) pos;
    const Stack* prev1 = ss - 1;
    const Stack* prev2 = ss - 2;
    if (prev1->currentMove == MOVE_NONE || prev1->currentMove == MOVE_NULL
        || prev1->movedPiece == NO_PIECE || prev2->currentMove == MOVE_NONE
        || prev2->currentMove == MOVE_NULL || prev2->movedPiece == NO_PIECE)
        return false;
    const uint64_t m1 = uint64_t(int(prev1->movedPiece) * 64 + int(to_sq(prev1->currentMove)));
    const uint64_t m2 = uint64_t(int(prev2->movedPiece) * 64 + int(to_sq(prev2->currentMove)));
    out               = (m1 * 0x9e3779b97f4a7c15ULL) ^ (m2 * 0xbf58476d1ce4e5b9ULL);
    return true;
#else
    const Stack* prev = ss - 2;
    if (prev->currentMove == MOVE_NONE || prev->currentMove == MOVE_NULL
        || prev->movedPiece == NO_PIECE)
        return false;
    out = pos.key()
        ^ (Key(int(prev->movedPiece) * 64 + int(to_sq(prev->currentMove))) * 0x9e3779b97f4a7c15ULL);
    return true;
#endif
}

#ifdef C4_CORRHIST_V3
inline bool cont4_key(const Stack* ss, Key& out) {
    const Stack* prev1 = ss - 1;
    const Stack* prev4 = ss - 4;
    if (prev1->currentMove == MOVE_NONE || prev1->currentMove == MOVE_NULL
        || prev1->movedPiece == NO_PIECE || prev4->currentMove == MOVE_NONE
        || prev4->currentMove == MOVE_NULL || prev4->movedPiece == NO_PIECE)
        return false;
    const uint64_t m1 = uint64_t(int(prev1->movedPiece) * 64 + int(to_sq(prev1->currentMove)));
    const uint64_t m4 = uint64_t(int(prev4->movedPiece) * 64 + int(to_sq(prev4->currentMove)));
    out               = (m1 * 0x9e3779b97f4a7c15ULL) ^ (m4 * 0x94d049bb133111ebULL);
    return true;
}
#endif

Value corrected_eval(const Position& pos, Stack* ss, Value raw) {
    ss->corrDelta = 0;
    if (raw == VALUE_NONE || is_decisive(raw))
        return raw;

    const Color us = pos.side_to_move();
#ifdef S1B_CORRHIST
    int64_t sum = 0;
#ifdef S1B_V2
    sum += 110LL * worker.corrHistory.pawn[us][CorrectionHistory::index(pos.pawn_key())].v;
    sum += 55LL * worker.corrHistory.minor[us][CorrectionHistory::index(pos.minor_piece_key())].v;
    sum += 55LL * worker.corrHistory.major[us][CorrectionHistory::index(pos.major_piece_key())].v;
    sum += 75LL * worker.corrHistory.nonPawn[us][WHITE][CorrectionHistory::index(pos.non_pawn_key(WHITE))].v;
    sum += 75LL * worker.corrHistory.nonPawn[us][BLACK][CorrectionHistory::index(pos.non_pawn_key(BLACK))].v;
    Key ck = 0;
    if (cont2_key(pos, ss, ck))
        sum += 50LL * worker.corrHistory.cont2[us][CorrectionHistory::index(ck)].v;
    const Stack* prev1 = ss - 1;
    if (prev1->currentMove != MOVE_NONE && prev1->currentMove != MOVE_NULL
        && prev1->movedPiece != NO_PIECE)
        sum += 30LL * worker.corrHistory.prevMove[us][prev1->movedPiece][to_sq(prev1->currentMove)].v;
#ifdef C4_CORRHIST_V3
    Key ck4 = 0;
    if (cont4_key(ss, ck4))
        sum += 40LL * worker.corrHistory.cont4[us][CorrectionHistory::index(ck4)].v;
#endif

    const int corr     = std::clamp(int(sum / (512LL * CORR_SCALE)), -400, 400);
#else
    sum += 100LL * worker.corrHistory.pawn[us][CorrectionHistory::index(pos.pawn_key())].v;
    sum += 55LL * worker.corrHistory.minor[us][CorrectionHistory::index(pos.minor_piece_key())].v;
    sum += 55LL * worker.corrHistory.major[us][CorrectionHistory::index(pos.major_piece_key())].v;
    sum += 70LL * worker.corrHistory.nonPawn[us][WHITE][CorrectionHistory::index(pos.non_pawn_key(WHITE))].v;
    sum += 70LL * worker.corrHistory.nonPawn[us][BLACK][CorrectionHistory::index(pos.non_pawn_key(BLACK))].v;
    Key ck = 0;
    if (cont2_key(pos, ss, ck))
        sum += 50LL * worker.corrHistory.cont2[us][CorrectionHistory::index(ck)].v;

    const int corr     = std::clamp(int(sum / (256LL * CORR_SCALE)), -250, 250);
#endif
    ss->corrDelta      = std::abs(corr);
#ifdef C4_RULE50
    const int r50      = std::min(pos.rule50_count(), 100);
    const int dampened = (r50 <= 50) ? (int(raw) * (200 - r50) / 200)
                                     : (int(raw) * ((100 - r50) * 3) / 200);
#else
    const int dampened = int(raw) * (200 - std::min(pos.rule50_count(), 100)) / 200;
#endif
#ifdef C4_OPTIMISM
    const int optPhase = std::min(popcount(pos.pieces()) - 2, 24);
    const int optBias  = (worker.optimism[us] * optPhase) / 24;
    return Value(std::clamp(dampened + corr + optBias,
                            int(VALUE_MATED_IN_MAX_PLY + 1),
                            int(VALUE_MATE_IN_MAX_PLY - 1)));
#else
    return Value(std::clamp(dampened + corr,
                            int(VALUE_MATED_IN_MAX_PLY + 1),
                            int(VALUE_MATE_IN_MAX_PLY - 1)));
#endif
#else
    int64_t sum = 0;
    int     w   = 0;

    sum += 3LL * worker.corrHistory.pawn[us][CorrectionHistory::index(pos.pawn_key())].v;
    w += 3;
    sum += 2LL * worker.corrHistory.minor[us][CorrectionHistory::index(pos.minor_piece_key())].v;
    w += 2;
    sum += 2LL * worker.corrHistory.nonPawn[us][WHITE][CorrectionHistory::index(pos.non_pawn_key(WHITE))].v;
    w += 2;
    sum += 2LL * worker.corrHistory.nonPawn[us][BLACK][CorrectionHistory::index(pos.non_pawn_key(BLACK))].v;
    w += 2;

    Key ck = 0;
    if (cont2_key(pos, ss, ck)) {
        sum += 2LL * worker.corrHistory.cont2[us][CorrectionHistory::index(ck)].v;
        w += 2;
    }

    const Stack* prev1 = ss - 1;
    if (prev1->currentMove != MOVE_NONE && prev1->currentMove != MOVE_NULL
        && prev1->movedPiece != NO_PIECE) {
        sum += 2LL * worker.corrHistory.prevMove[us][prev1->movedPiece][to_sq(prev1->currentMove)].v;
        w += 2;
    }

    const int corr     = int((sum / w) * TP::CorrScale / (100 * CORR_SCALE));
    ss->corrDelta      = std::abs(corr);
#ifdef C4_RULE50
    const int r50      = std::min(pos.rule50_count(), 100);
    const int dampened = (r50 <= 50) ? (int(raw) * (200 - r50) / 200)
                                     : (int(raw) * ((100 - r50) * 3) / 200);
#else
    const int dampened = int(raw) * (200 - std::min(pos.rule50_count(), 100)) / 200;
#endif
    return Value(std::clamp(dampened + corr,
                            int(VALUE_MATED_IN_MAX_PLY + 1),
                            int(VALUE_MATE_IN_MAX_PLY - 1)));
#endif
}

void update_correction(const Position& pos, const Stack* ss, Value raw, Value searched, int depth) {
    if (raw == VALUE_NONE || is_decisive(raw) || is_decisive(searched) || pos.rule50_count() >= 85)
        return;

    const Color us = pos.side_to_move();
#ifdef S1B_CORRHIST
#ifdef S1B_V2
#ifdef C4_RULE50
    const int r50      = std::min(pos.rule50_count(), 100);
    const int dampened = (r50 <= 50) ? (int(raw) * (200 - r50) / 200)
                                     : (int(raw) * ((100 - r50) * 3) / 200);
#else
    const int dampened = int(raw) * (200 - std::min(pos.rule50_count(), 100)) / 200;
#endif
    const int diff     = int(searched) - dampened;
#else
    // Update against dampened+corrected residual so rule50 dampening never poisons winning endgames
    // and additive tables converge cleanly without over-shooting.
    const int diff = int(searched) - int(ss->staticEval);
#endif
    worker.corrHistory.pawn[us][CorrectionHistory::index(pos.pawn_key())].update(diff, depth);
    worker.corrHistory.minor[us][CorrectionHistory::index(pos.minor_piece_key())].update(diff, depth);
    worker.corrHistory.major[us][CorrectionHistory::index(pos.major_piece_key())].update(diff, depth);
    worker.corrHistory.nonPawn[us][WHITE][CorrectionHistory::index(pos.non_pawn_key(WHITE))].update(diff, depth);
    worker.corrHistory.nonPawn[us][BLACK][CorrectionHistory::index(pos.non_pawn_key(BLACK))].update(diff, depth);
    Key ck = 0;
    if (cont2_key(pos, ss, ck))
        worker.corrHistory.cont2[us][CorrectionHistory::index(ck)].update(diff, depth);
#ifdef S1B_V2
    const Stack* prev1 = ss - 1;
    if (prev1->currentMove != MOVE_NONE && prev1->currentMove != MOVE_NULL
        && prev1->movedPiece != NO_PIECE)
        worker.corrHistory.prevMove[us][prev1->movedPiece][to_sq(prev1->currentMove)].update(diff, depth);
#endif
#ifdef C4_CORRHIST_V3
    Key ck4 = 0;
    if (cont4_key(ss, ck4))
        worker.corrHistory.cont4[us][CorrectionHistory::index(ck4)].update(diff, depth);
#endif
#else
#ifdef CADENZA_V2_SEARCH
#ifdef C4_RULE50
    const int r50      = std::min(pos.rule50_count(), 100);
    const int dampened = (r50 <= 50) ? (int(raw) * (200 - r50) / 200)
                                     : (int(raw) * ((100 - r50) * 3) / 200);
#else
    const int dampened = int(raw) * (200 - std::min(pos.rule50_count(), 100)) / 200;
#endif
    const int diff     = int(searched) - dampened;
#else
    const int diff = int(searched) - int(raw);
#endif

    worker.corrHistory.pawn[us][CorrectionHistory::index(pos.pawn_key())].update(diff, depth);
    worker.corrHistory.minor[us][CorrectionHistory::index(pos.minor_piece_key())].update(diff, depth);
    worker.corrHistory.nonPawn[us][WHITE][CorrectionHistory::index(pos.non_pawn_key(WHITE))].update(diff, depth);
    worker.corrHistory.nonPawn[us][BLACK][CorrectionHistory::index(pos.non_pawn_key(BLACK))].update(diff, depth);

    Key ck = 0;
    if (cont2_key(pos, ss, ck))
        worker.corrHistory.cont2[us][CorrectionHistory::index(ck)].update(diff, depth);

    const Stack* prev1 = ss - 1;
    if (prev1->currentMove != MOVE_NONE && prev1->currentMove != MOVE_NULL
        && prev1->movedPiece != NO_PIECE)
        worker.corrHistory.prevMove[us][prev1->movedPiece][to_sq(prev1->currentMove)].update(diff, depth);
#endif
}

// ------------------------------------------------------ history updates

void update_continuation_histories(const Stack* ss, Piece moved, Square to, int bonus) {
    for (int plyBack : {1, 2, 4, 6}) {
        const Stack* prev = ss - plyBack;
        if (prev->currentMove != MOVE_NONE && prev->currentMove != MOVE_NULL
            && prev->movedPiece != NO_PIECE) {
            const int w = (plyBack == 6) ? bonus / 2 : bonus;
            worker.continuationHistory(prev->movedPiece, to_sq(prev->currentMove))(moved, to)
                .update(w);
        }
    }
}

void update_quiet_stats(const Position&   pos,
                        const Stack*      ss,
                        Move              move,
                        const ThreatInfo& threats,
                        int               bonus) {
    const Color     us      = pos.side_to_move();
    const Piece     moved   = pos.moved_piece(move);
    const PieceType pt      = type_of(moved);
    const Square    from    = from_sq(move);
    const Square    to      = to_sq(move);
    const bool      fromThr = threats.threatened(pt, from);
    const bool      toThr   = threats.threatened(pt, to);

    worker.mainHistory(us, move, fromThr, toThr).update(bonus);
    worker.pawnHistory(pos.pawn_key(), moved, to).update(bonus);
#ifdef S1C_MOD
    if (ss->ply < LOW_PLY_HIST_PLIES)
        worker.lowPlyHistory(ss->ply, move).update(bonus);
#endif
    update_continuation_histories(ss, moved, to, bonus);
}

void update_all_stats(const Position&   pos,
                      Stack*            ss,
                      Move              bestMove,
                      const Move*       quiets,
                      int               quietCount,
                      const Move*       captures,
                      int               captureCount,
                      const ThreatInfo& threats,
                      int               depth) {
    const int bonus = history_bonus(depth);
    const int malus = -history_malus(depth);

    if (!pos.capture_stage(bestMove)) {
        if (ss->killers[0] != bestMove) {
            ss->killers[1] = ss->killers[0];
            ss->killers[0] = bestMove;
        }
        if ((ss - 1)->currentMove != MOVE_NONE && (ss - 1)->currentMove != MOVE_NULL) {
            const Square prevSq = to_sq((ss - 1)->currentMove);
#ifdef S1A_BUGFIX
            if ((ss - 1)->movedPiece != NO_PIECE)
                worker.counterMoves((ss - 1)->movedPiece, prevSq) = bestMove;
#else
            worker.counterMoves(pos.piece_on(prevSq), prevSq) = bestMove;
#endif
        }

        update_quiet_stats(pos, ss, bestMove, threats, bonus);
        for (int i = 0; i < quietCount; ++i)
            update_quiet_stats(pos, ss, quiets[i], threats, malus);
    } else {
        worker.captureHistory(pos.moved_piece(bestMove), to_sq(bestMove),
                              pos.captured_piece_type(bestMove))
            .update(bonus);
    }

    for (int i = 0; i < captureCount; ++i)
        worker.captureHistory(pos.moved_piece(captures[i]), to_sq(captures[i]),
                              pos.captured_piece_type(captures[i]))
            .update(malus);
}

// ------------------------------------------------------ stopping & time

inline void check_time() {
    worker.atomicNodes.store(worker.nodes, std::memory_order_relaxed);
    if (Stopped.load(std::memory_order_relaxed))
        return;

    if (worker.threadIdx != 0)
        return;

#ifdef FORGE_EMBED_SPSA
    const uint64_t nodesNow = worker.nodes;
#else
    const uint64_t nodesNow = (Search::Threads > 1) ? total_nodes() : worker.nodes;
#endif
    if (Limits.nodes && nodesNow >= Limits.nodes) {
        Stopped.store(true, std::memory_order_relaxed);
        return;
    }

    if (Time.maximum() && !Pondering.load(std::memory_order_relaxed)
        && Time.elapsed() >= Time.maximum())
        Stopped.store(true, std::memory_order_relaxed);
}

inline void maybe_check_time() {
#ifdef C4_TM_SAFE
    const uint64_t mask = (Time.maximum() && Time.maximum() < 150) ? 511ULL : 1023ULL;
    if ((worker.nodes & mask) == 0)
        check_time();
#else
    if ((worker.nodes & 1023) == 0)
        check_time();
#endif
}

void wait_for_output_permission() {
    std::unique_lock<std::mutex> lock(OutputMutex);
    OutputReady.wait(lock, [] {
        return ExplicitStop || (!Pondering.load(std::memory_order_relaxed) && !Limits.infinite);
    });
}

// ------------------------------------------------------ quiescence search

template<NodeType nodeType>
Value qsearch(Position& pos, Stack* ss, Value alpha, Value beta, int depth) {
    constexpr bool PvNode = (nodeType == PV);

    assert(-VALUE_INFINITE <= alpha && alpha < beta && beta <= VALUE_INFINITE);
    assert(PvNode || beta == alpha + 1);
    assert(depth <= 0);

    if (Stopped.load(std::memory_order_relaxed))
        return VALUE_ZERO;

    Move      pv[MAX_PLY + 1];
    StateInfo st;

    if (PvNode) {
        (ss + 1)->pv = pv;
        ss->pv[0]    = MOVE_NONE;
    }

    ss->inCheck = bool(pos.checkers());

    if (pos.is_draw(ss->ply)
        || (!ss->inCheck && !pos.non_pawn_material(pos.side_to_move()) && !has_legal_move(pos)))
        return draw_value(pos);
    if (ss->ply >= MAX_PLY)
        return ss->inCheck ? (!has_legal_move(pos) ? mated_in(ss->ply) : draw_value(pos))
                           : eval_raw(pos);

    if (PvNode && worker.selDepth < ss->ply + 1)
        worker.selDepth = ss->ply + 1;

#ifdef S1A_BUGFIX
    const int ttDepth = DEPTH_QS;
#else
    const int ttDepth = (ss->inCheck || depth >= DEPTH_QS) ? DEPTH_QS : DEPTH_QS - 1;
#endif

    const Key      posKey  = tt_key(pos);
    bool           ttHit   = false;
    TTEntry        ttData{};
    TTEntry* const tte     = TT.probe(posKey, ttHit, ttData);
    const Value    ttValue = ttHit ? value_from_tt(ttData.value(), ss->ply, pos.rule50_count())
                                   : VALUE_NONE;
    const Move     ttMove  = ttHit ? ttData.move() : MOVE_NONE;
    const bool     pvHit   = ttHit && ttData.is_pv();

    if (!PvNode && ttHit && pos.rule50_count() < 90 && ttData.depth() >= ttDepth
        && ttValue != VALUE_NONE
        && (ttData.bound() & (ttValue >= beta ? BOUND_LOWER : BOUND_UPPER)))
        return ttValue;

    Value bestValue     = -VALUE_INFINITE;
    Value futilityBase  = -VALUE_INFINITE;
    Value rawStaticEval = VALUE_NONE;

    if (ss->inCheck) {
        ss->staticEval = VALUE_NONE;
    } else {
        if (ttHit) {
            rawStaticEval  = cached_static_eval(pos, tte, ttData);
            ss->staticEval = bestValue = corrected_eval(pos, ss, rawStaticEval);

            if (pos.rule50_count() < 90 && ttValue != VALUE_NONE
                && (ttData.bound() & (ttValue > bestValue ? BOUND_LOWER : BOUND_UPPER)))
                bestValue = ttValue;
        } else {
            rawStaticEval  = eval_raw(pos);
            ss->staticEval = bestValue = corrected_eval(pos, ss, rawStaticEval);
        }

        if (bestValue >= beta) {
            if (!ttHit)
                TT.save(tte, posKey, value_to_tt(bestValue, ss->ply), false, BOUND_LOWER,
                        DEPTH_NONE, MOVE_NONE, rawStaticEval, TT.generation());
            return bestValue;
        }

        if (bestValue > alpha)
            alpha = bestValue;

#ifdef S1A_BUGFIX
        futilityBase = bestValue + 130;
#else
        futilityBase = bestValue + 45;
#endif
    }

    const PieceToHistory* contHist[] = {(ss - 1)->continuationHistory,
                                        (ss - 2)->continuationHistory};
    MovePicker mp(pos, ttMove, &worker.mainHistory, &worker.captureHistory, contHist);

    Move bestMove = MOVE_NONE;
    Move move     = MOVE_NONE;
#ifdef C4_PRUNE_V2
    int  qsMoveCount = 0;
#endif

    while ((move = mp.next_move()) != MOVE_NONE) {
        assert(is_ok(move));
        if (!pos.legal(move))
            continue;
#ifdef C4_PRUNE_V2
        ++qsMoveCount;
        if (ss->inCheck && bestValue > VALUE_MATED_IN_MAX_PLY && qsMoveCount >= 2
            && !pos.capture_stage(move) && !pos.see_ge(move, 0))
            continue;
#endif

        const bool givesCheck = pos.gives_check(move);

        if (bestValue > VALUE_MATED_IN_MAX_PLY && !ss->inCheck
            && pos.non_pawn_material(pos.side_to_move())) {

            if (!givesCheck && type_of(move) != PROMOTION) {
#ifdef S1A_BUGFIX
                const Value victimVal =
                    type_of(move) == CASTLING ? VALUE_ZERO
                                              : SEE_PIECE_VALUE[pos.captured_piece_type(move)];
                const Value futilityValue = futilityBase + victimVal;
#else
                const Value victimWide =
                    Value(SEE_PIECE_VALUE[pos.captured_piece_type(move)] / 4);
                const Value futilityValue = futilityBase + victimWide;
#endif

                if (futilityValue <= alpha) {
                    bestValue = std::max(bestValue, futilityValue);
                    continue;
                }

                if (futilityBase <= alpha && !pos.see_ge(move, 1)) {
                    bestValue = std::max(bestValue, futilityBase);
                    continue;
                }
            }

            // Skip losing captures in quiescence (SEE < 0).
            if (!pos.see_ge(move, 0))
                continue;
        }

        ss->currentMove         = move;
        ss->movedPiece          = pos.moved_piece(move);
        ss->continuationHistory = &worker.continuationHistory(ss->movedPiece, to_sq(move));

        TT.prefetch(pos.key_after(move));
        pos.do_move(move, st, givesCheck);
        worker.accum.push(pos);
        ++worker.nodes;

        maybe_check_time();

        const Value value = -qsearch<nodeType>(pos, ss + 1, -beta, -alpha, depth - 1);

        worker.accum.pop();
        pos.undo_move(move);

        if (Stopped.load(std::memory_order_relaxed))
            return VALUE_ZERO;

        if (value > bestValue) {
            bestValue = value;
            if (value > alpha) {
                bestMove = move;
                if (PvNode)
                    update_pv(ss->pv, move, (ss + 1)->pv);
                if (value >= beta) {
                    ++ss->cutoffCnt;
                    if (pos.capture_stage(move))
                        worker.captureHistory(pos.moved_piece(move), to_sq(move),
                                              pos.captured_piece_type(move))
                            .update(history_bonus(1));
                    break;
                }
                alpha = value;
            }
        }
    }

    if (ss->inCheck && bestValue == -VALUE_INFINITE)
        return mated_in(ss->ply);

    TT.save(tte, posKey, value_to_tt(bestValue, ss->ply), pvHit,
            bestValue >= beta ? BOUND_LOWER : BOUND_UPPER, ttDepth, bestMove, rawStaticEval,
            TT.generation());

    return bestValue;
}

// ------------------------------------------------------ main PVS search

template<NodeType nodeType>
Value search(Position& pos, Stack* ss, Value alpha, Value beta, int depth, bool cutNode) {
    constexpr bool PvNode   = (nodeType != NonPV);
    constexpr bool rootNode = (nodeType == Root);

    if (depth <= 0)
        return qsearch<PvNode ? PV : NonPV>(pos, ss, alpha, beta, 0);

    assert(-VALUE_INFINITE <= alpha && alpha < beta && beta <= VALUE_INFINITE);
    assert(PvNode || beta == alpha + 1);
    assert(!(PvNode && cutNode));

    const Value alphaOriginal = alpha;
    const Value betaOriginal  = beta;

    Move      pv[MAX_PLY + 1];
    StateInfo st;
    Move      capturesSearched[32];
    Move      quietsSearched[64];

    const Color us           = pos.side_to_move();
    const Move  excludedMove = ss->excludedMove;

    ss->inCheck   = bool(pos.checkers());
    ss->moveCount = 0;
    ss->reduction = 0;

    if (!rootNode) {
        if (Stopped.load(std::memory_order_relaxed))
            return VALUE_ZERO;

        if (pos.is_draw(ss->ply))
            return draw_value(pos);
        if (ss->ply >= MAX_PLY)
            return ss->inCheck ? (!has_legal_move(pos) ? mated_in(ss->ply) : draw_value(pos))
                               : eval_raw(pos);

        alpha = std::max(mated_in(ss->ply), alpha);
        beta  = std::min(mate_in(ss->ply + 1), beta);
        if (alpha >= beta)
            return alpha;
    }

    (ss + 1)->excludedMove = MOVE_NONE;
#ifdef S1A_BUGFIX
    (ss + 1)->killers[0] = (ss + 1)->killers[1] = MOVE_NONE;
#else
    (ss + 2)->killers[0] = (ss + 2)->killers[1] = MOVE_NONE;
#endif
    (ss + 2)->cutoffCnt  = 0;
    ss->doubleExtensions = (ss - 1)->doubleExtensions;

    if (PvNode && worker.selDepth < ss->ply + 1)
        worker.selDepth = ss->ply + 1;

    // --- 1. Transposition Table Probe ---
    const Key      posKey  = tt_key(pos);
    bool           ttHit   = false;
    TTEntry        ttData{};
    TTEntry* const tte     = TT.probe(posKey, ttHit, ttData);
    const Value    ttValue = ttHit ? value_from_tt(ttData.value(), ss->ply, pos.rule50_count())
                                   : VALUE_NONE;
    const Move     ttMove  = rootNode ? worker.rootMoves[worker.pvIdx].pv[0]
                                      : (ttHit ? ttData.move() : MOVE_NONE);

    if (!excludedMove)
        ss->ttPv = PvNode || (ttHit && ttData.is_pv());

    if (!PvNode && !excludedMove && ttHit && pos.rule50_count() < 90
        && ttData.depth() > depth - (ttValue <= beta) && ttValue != VALUE_NONE
        && (ttData.bound() & (ttValue >= beta ? BOUND_LOWER : BOUND_UPPER))) {
        if (ttMove != MOVE_NONE && ttValue >= beta && pos.pseudo_legal(ttMove)
            && !pos.capture_stage(ttMove)) {
            const ThreatInfo thr = compute_threats(pos);
            update_quiet_stats(pos, ss, ttMove, thr, history_bonus(depth));
        }
        return ttValue;
    }

    // --- 1b. Syzygy WDL Interior Probe ---
    if (!rootNode && !excludedMove) {
        Value tbVal = VALUE_NONE;
        if (Syzygy::interior(pos, ss->ply, depth, tbVal)) {
            const Bound bound = tbVal > VALUE_DRAW ? BOUND_LOWER
                              : tbVal < VALUE_DRAW ? BOUND_UPPER
                                                   : BOUND_EXACT;
            if (bound == BOUND_EXACT
                || (bound == BOUND_LOWER ? tbVal >= beta : tbVal <= alpha)) {
                TT.save(tte, posKey, value_to_tt(tbVal, ss->ply), ss->ttPv, bound,
                        std::min(MAX_PLY - 1, depth + 6), MOVE_NONE, VALUE_NONE, TT.generation());
                return tbVal;
            }
            if (PvNode && bound == BOUND_LOWER && tbVal > alpha)
                alpha = tbVal;
        }
    }

    // --- 2. Static Evaluation & Correction History ---
    Value eval          = VALUE_NONE;
    Value rawStaticEval = VALUE_NONE;
    bool  improving     = false;

    if (ss->inCheck) {
        ss->staticEval = VALUE_NONE;
        goto moves_loop;
    }

    if (excludedMove) {
        eval = ss->staticEval;
    } else if (ttHit) {
        rawStaticEval  = cached_static_eval(pos, tte, ttData);
        eval = ss->staticEval = corrected_eval(pos, ss, rawStaticEval);

        if (!(rootNode && worker.restrictedRoot) && pos.rule50_count() < 90
            && ttValue != VALUE_NONE
            && (ttData.bound() & (ttValue > eval ? BOUND_LOWER : BOUND_UPPER)))
            eval = ttValue;
    } else {
        rawStaticEval  = eval_raw(pos);
        eval = ss->staticEval = corrected_eval(pos, ss, rawStaticEval);
        TT.save(tte, posKey, VALUE_NONE, ss->ttPv, BOUND_NONE, DEPTH_NONE, MOVE_NONE,
                rawStaticEval, TT.generation());
    }

    improving = (ss - 2)->staticEval == VALUE_NONE
                  ? ((ss - 4)->staticEval == VALUE_NONE || ss->staticEval > (ss - 4)->staticEval)
                  : ss->staticEval > (ss - 2)->staticEval;

    if (!rootNode && !excludedMove && (ss - 1)->staticEval != VALUE_NONE) {
        const int evalSum = int(ss->staticEval) + int((ss - 1)->staticEval);
        if ((ss - 1)->reduction >= 3 && evalSum < -40)
            ++depth;
        else if (!PvNode && depth >= 2 && (ss - 1)->reduction >= 1 && evalSum > 110)
            --depth;
    }

    // Static-eval difference feeds the opponent's prior quiet move history.
    if (!excludedMove && (ss - 1)->currentMove != MOVE_NONE && (ss - 1)->currentMove != MOVE_NULL
        && (ss - 1)->staticEval != VALUE_NONE && !pos.captured_piece()
        && type_of((ss - 1)->currentMove) != PROMOTION) {
#ifdef S1B_CORRHIST
        const int gain = -(int(ss->staticEval) + int((ss - 1)->staticEval)) + 30;
        worker.mainHistory(~us, (ss - 1)->currentMove, (ss - 1)->fromThr, (ss - 1)->toThr)
            .update(std::clamp(gain * 4, -800, 800));
#else
        const int gain = -(int(ss->staticEval) + int((ss - 1)->staticEval));
        worker.mainHistory(~us, (ss - 1)->currentMove, (ss - 1)->fromThr, (ss - 1)->toThr)
            .update(std::clamp(gain * TP::EvalHistMul, -800, 800));
#endif
    }

    // --- 3. Forward Pruning (Non-PV, not in check, not singular verification) ---
    if (!PvNode && !excludedMove) {
        // 3a. Razoring
        if (depth <= 3 && eval < alpha - TP::RazorBase - TP::RazorQuad * depth * depth) {
            const Value qv = qsearch<NonPV>(pos, ss, alpha - 1, alpha, 0);
            if (Stopped.load(std::memory_order_relaxed))
                return VALUE_ZERO;
            if (qv < alpha)
                return qv;
        }

        // 3b. Reverse Futility Pruning (RFP) — fail-medium return
#if defined(CADENZA_V2_SEARCH) || defined(S1B_CORRHIST)
        const int rfpMargin = TP::RfpMargin * depth - TP::RfpImp * int(improving)
                            + (ss->corrDelta * TP::RfpCorrMul) / 64;
#else
        const int rfpMargin = TP::RfpMargin * depth - TP::RfpImp * int(improving);
#endif
#ifdef C4_SINGULAR_V2
        if (!ss->ttPv && depth <= 9 && eval >= beta && !is_decisive(eval) && !is_loss(beta)
            && eval - rfpMargin >= beta)
            return Value((eval + beta) / 2);
#else
        if (!ss->ttPv && depth <= 8 && eval >= beta && !is_decisive(eval) && !is_loss(beta)
            && eval - rfpMargin >= beta)
            return Value((eval + beta) / 2);
#endif

        // 3c. Null Move Pruning (NMP)
        if ((ss - 1)->currentMove != MOVE_NULL && eval >= beta
            && ss->staticEval >= beta - TP::NmpSeMul * depth + TP::NmpSeBase && pos.non_pawn_material(us)
            && ss->ply >= worker.nmpMinPly && !is_loss(beta)
#ifdef C4_PRUNE_V2
            && !(ttHit && (ttData.bound() & BOUND_UPPER) && ttValue != VALUE_NONE
                 && ttValue < beta && ttData.depth() >= depth - 4)
#endif
        ) {

#ifdef S1A_BUGFIX
#ifdef S1A_TUNE
            const int R = 4 + depth / 3 + std::min(int(eval - beta) / TP::NmpEvalDiv, 3);
#else
            const int R = 4 + depth / 3 + std::min(int(eval - beta) / 170, 3);
#endif
#else
            const int R = 4 + depth / 3 + std::min(int(eval - beta) / TP::NmpEvalDiv, 5);
#endif

            ss->currentMove         = MOVE_NULL;
            ss->movedPiece          = NO_PIECE;
            ss->continuationHistory = &worker.sentinelContinuation;

            pos.do_null_move(st);
            TT.prefetch(tt_key(pos));
            Value nullValue = -search<NonPV>(pos, ss + 1, -beta, -beta + 1, depth - R, !cutNode);
            pos.undo_null_move();

            if (Stopped.load(std::memory_order_relaxed))
                return VALUE_ZERO;

            if (nullValue >= beta) {
                if (is_win(nullValue))
                    nullValue = beta;

                if (worker.nmpMinPly || depth < 14)
                    return nullValue;

#ifdef S1A_BUGFIX
                const int verifDepth = std::max(1, depth - R);
                worker.nmpMinPly     = ss->ply + std::max(1, 3 * verifDepth / 4);
                const Value v        = search<NonPV>(pos, ss, beta - 1, beta, verifDepth, false);
#else
                worker.nmpMinPly = ss->ply + 3 * (depth - R) / 4;
                const Value v    = search<NonPV>(pos, ss, beta - 1, beta, depth - R, false);
#endif
                worker.nmpMinPly = 0;

                if (Stopped.load(std::memory_order_relaxed))
                    return VALUE_ZERO;
                if (v >= beta)
                    return nullValue;
            }
        }

        // 3d. ProbCut
#ifdef S1A_BUGFIX
#ifdef S1A_TUNE
        const Value probCutBeta = Value(beta + TP::ProbcutMargin - TP::ProbcutImp * int(improving));
#else
        const Value probCutBeta = Value(beta + 150 - TP::ProbcutImp * int(improving));
#endif
#else
        const Value probCutBeta = Value(beta + TP::ProbcutMargin - TP::ProbcutImp * int(improving));
#endif
        if (depth >= 5 && !is_decisive(beta)
            && !(ttHit && ttData.depth() >= depth - 3 && ttValue != VALUE_NONE
                 && ttValue < probCutBeta)) {

#ifdef S1A_BUGFIX
            const int  seeThreshold = std::max(0, int(probCutBeta - ss->staticEval));
#else
            const int  seeThreshold = 4 * int(probCutBeta - ss->staticEval);
#endif
            MovePicker pcPicker(pos, ttMove, seeThreshold, &worker.captureHistory);

            Move pcMove = MOVE_NONE;
            while ((pcMove = pcPicker.next_move()) != MOVE_NONE) {
                if (!pos.legal(pcMove))
                    continue;

                ss->currentMove = pcMove;
                ss->movedPiece  = pos.moved_piece(pcMove);
                ss->continuationHistory =
                    &worker.continuationHistory(ss->movedPiece, to_sq(pcMove));

                TT.prefetch(pos.key_after(pcMove));
                pos.do_move(pcMove, st);
                worker.accum.push(pos);
                ++worker.nodes;
                maybe_check_time();

                Value v = -qsearch<NonPV>(pos, ss + 1, -probCutBeta, -probCutBeta + 1, 0);
                if (v >= probCutBeta)
                    v = -search<NonPV>(pos, ss + 1, -probCutBeta, -probCutBeta + 1, depth - 4,
                                       !cutNode);

                worker.accum.pop();
                pos.undo_move(pcMove);

                if (Stopped.load(std::memory_order_relaxed))
                    return VALUE_ZERO;

                if (v >= probCutBeta) {
#ifdef C4_PRUNE_V2
                    worker.captureHistory(ss->movedPiece, to_sq(pcMove),
                                          pos.captured_piece_type(pcMove))
                        .update(history_bonus(depth));
#endif
                    TT.save(tte, posKey, value_to_tt(v, ss->ply), ss->ttPv, BOUND_LOWER, depth - 3,
                            pcMove, rawStaticEval, TT.generation());
                    return v;
                }
            }
        }
    }

    // --- 4. Two-Stage Internal Iterative Reduction (IIR) ---
    if (!ttMove && !excludedMove) {
        if (depth >= 4 && (PvNode || cutNode))
            --depth;
        if (depth >= 8 && cutNode)
            --depth;
    }

moves_loop:

    const PieceToHistory* contHist[] = {
        (ss - 1)->continuationHistory, (ss - 2)->continuationHistory,
        (ss - 3)->continuationHistory, (ss - 4)->continuationHistory,
        (ss - 5)->continuationHistory, (ss - 6)->continuationHistory};

    Move countermove = MOVE_NONE;
    if ((ss - 1)->currentMove != MOVE_NONE && (ss - 1)->currentMove != MOVE_NULL) {
        const Square prevSq = to_sq((ss - 1)->currentMove);
#ifdef S1A_BUGFIX
        if ((ss - 1)->movedPiece != NO_PIECE)
            countermove = worker.counterMoves((ss - 1)->movedPiece, prevSq);
#else
        countermove = worker.counterMoves(pos.piece_on(prevSq), prevSq);
#endif
    }

    ThreatInfo threats{};
    bool       threatsReady = false;
    auto       ensure_threats = [&]() -> const ThreatInfo& {
        if (!threatsReady) {
            threats      = compute_threats(pos);
            threatsReady = true;
        }
        return threats;
    };
    const Key  pawnKey = pos.pawn_key();

    MovePicker mp(pos, ttMove, depth, &worker.mainHistory, &worker.pawnHistory,
                  &worker.captureHistory, contHist, ss->killers, countermove,
                  &threats, &threatsReady
#ifdef S1C_MOD
                  , &worker.lowPlyHistory, ss->ply
#endif
    );

    Value bestValue        = -VALUE_INFINITE;
    Move  bestMove         = MOVE_NONE;
    int   moveCount        = 0;
    int   captureCount     = 0;
    int   quietCount       = 0;
    bool  moveCountPruning = false;

    const bool ttCapture = ttMove != MOVE_NONE && pos.pseudo_legal(ttMove)
                        && pos.capture_stage(ttMove);

    Move move = MOVE_NONE;
    while ((move = mp.next_move(moveCountPruning)) != MOVE_NONE) {
        assert(is_ok(move));

        if (move == excludedMove)
            continue;

        if (rootNode
            && std::find(worker.rootMoves.begin() + worker.pvIdx, worker.rootMoves.end(), move)
                   == worker.rootMoves.end())
            continue;

        if (!rootNode && !pos.legal(move))
            continue;

        ss->moveCount = ++moveCount;

        const bool      givesCheck = pos.gives_check(move);
        const bool      capture    = pos.capture_stage(move);
        const Piece     movedPiece = pos.moved_piece(move);
        const PieceType pt         = type_of(movedPiece);
        const Square    from       = from_sq(move);
        const Square    to         = to_sq(move);

        int  quietHist = 0;
        int  capHist   = 0;
        bool fromThr   = false;
        bool toThr     = false;
        if (!capture) {
            const ThreatInfo& thr = ensure_threats();
            fromThr   = thr.threatened(pt, from);
            toThr     = thr.threatened(pt, to);
            quietHist = worker.mainHistory(us, move, fromThr, toThr)
                      + worker.pawnHistory(pawnKey, movedPiece, to)
                      + (*contHist[0])(movedPiece, to)
                      + (*contHist[1])(movedPiece, to)
                      + (*contHist[3])(movedPiece, to) / 2
#if defined(CADENZA_V2_SEARCH) || defined(S1B_CORRHIST)
                      + (*contHist[5])(movedPiece, to) / 2
#endif
#ifdef S1C_MOD
                      + (ss->ply < LOW_PLY_HIST_PLIES ? worker.lowPlyHistory(ss->ply, move) : 0)
#endif
                      ;
        } else {
            capHist = worker.captureHistory(movedPiece, to, pos.captured_piece_type(move));
        }

        // --- 5. Smooth 1024-Scaled Late Move Reduction (separate quiet/noisy tables) ---
        int r1024 = LMR[int(capture)][std::min(depth, 63)][std::min(moveCount, 63)];
        r1024 -= int(PvNode) * 1024;
        r1024 -= int(ss->ttPv) * TP::LmrTtPv;
#ifdef C4_LMR_V2
        if (ss->ttPv && ttHit && ttValue != VALUE_NONE && ttValue <= alpha)
            r1024 += 1024;
        if (!ttMove && !PvNode)
            r1024 += 512;
#endif
        r1024 += int(!improving) * TP::LmrNotImp;
        r1024 += int(!PvNode && cutNode) * (capture ? TP::LmrCutNoisy : TP::LmrCutQuiet);
        r1024 += int(!capture && ttCapture) * TP::LmrTtCap;
        r1024 -= int(givesCheck) * 640;
#if defined(CADENZA_V2_SEARCH) || defined(S1B_CORRHIST)
        r1024 -= std::min((ss->corrDelta * TP::LmrCorrMul) / 16, 1024);
#endif
        if ((ss + 1)->cutoffCnt > 3)
            r1024 += TP::LmrCutoff;
        if (move == ss->killers[0] || move == ss->killers[1] || move == countermove)
            r1024 -= 512;
        if (!capture) {
            if (fromThr && !toThr)
                r1024 -= 512;
            else if (!fromThr && toThr)
                r1024 += 512;
            r1024 -= std::clamp(quietHist * 1024 / TP::LmrHistDiv, -2560, 2560);
        } else {
            r1024 -= std::clamp(capHist * 1024 / 10000, -1536, 1536);
        }

#ifdef S1A_BUGFIX
        const int r            = (r1024 >= 0) ? (r1024 / 1024) : -((-r1024) / 1024);
#else
        const int r            = std::max(0, r1024 / 1024);
#endif
        const int newDepthBase = depth - 1;
        const int lmrDepth     = std::max(newDepthBase - std::max(0, r), 0);

        // --- 6. Move-Loop Pruning (Non-root, non-losing) ---
        if (!rootNode && pos.non_pawn_material(us) && bestValue > VALUE_MATED_IN_MAX_PLY) {
            const int lmpLimit = (3 + depth * depth) / (2 - int(improving));
            moveCountPruning   = (moveCount >= lmpLimit);

#ifdef S1A_BUGFIX
            if (capture) {
                // Capture futility pruning at shallow lmrDepth (non-checking captures only).
                if (!ss->inCheck && !givesCheck && type_of(move) != PROMOTION && lmrDepth <= 6) {
                    const Value victimVal = SEE_PIECE_VALUE[pos.captured_piece_type(move)];
                    if (ss->staticEval + TP::CapFutBase + TP::CapFutMul * lmrDepth + victimVal
                        <= alpha)
                        continue;
                }

                // Capture-history-adjusted SEE pruning (capped depth & non-PV).
#ifdef S1A_TUNE
                if (!PvNode && depth <= 8
                    && !pos.see_ge(move, -TP::SeeNoisyMul * depth - capHist / 48))
                    continue;
#else
                if (!PvNode && depth <= 8 && !pos.see_ge(move, -100 * depth - capHist / 48))
                    continue;
#endif
            } else if (!givesCheck) {
                // History pruning.
                if (lmrDepth <= 5 && quietHist < -TP::HistPruneMul * depth)
                    continue;

                // Futility pruning.
#ifdef C4_CORRHIST_V3
                if (!ss->inCheck && lmrDepth <= 10
                    && ss->staticEval + TP::FutBase + TP::FutMul * lmrDepth + ss->corrDelta / 6
                           <= alpha)
                    continue;
#else
                if (!ss->inCheck && lmrDepth <= 10
                    && ss->staticEval + TP::FutBase + TP::FutMul * lmrDepth <= alpha)
                    continue;
#endif

                // Quiet SEE pruning (capped depth & non-PV).
                if (!PvNode && lmrDepth <= 8
                    && !pos.see_ge(move, -TP::SeeQuietMul * lmrDepth * lmrDepth))
                    continue;
            }
#else
            if (capture || givesCheck) {
                // Capture futility pruning at shallow lmrDepth (non-checking captures only).
                if (!ss->inCheck && !givesCheck && capture && type_of(move) != PROMOTION
                    && lmrDepth <= 6) {
                    const Value victimWide =
                        Value(SEE_PIECE_VALUE[pos.captured_piece_type(move)] / 4);
                    if (ss->staticEval + TP::CapFutBase + TP::CapFutMul * lmrDepth + victimWide <= alpha)
                        continue;
                }

                // Capture-history-adjusted SEE pruning.
                if (!pos.see_ge(move, -TP::SeeNoisyMul * depth - capHist / 48))
                    continue;
            } else {
                // History pruning.
                if (lmrDepth <= 5 && quietHist < -TP::HistPruneMul * depth)
                    continue;

                // Futility pruning.
#ifdef C4_CORRHIST_V3
                if (!ss->inCheck && lmrDepth <= 10
                    && ss->staticEval + TP::FutBase + TP::FutMul * lmrDepth + ss->corrDelta / 6
                           <= alpha)
                    continue;
#else
                if (!ss->inCheck && lmrDepth <= 10
                    && ss->staticEval + TP::FutBase + TP::FutMul * lmrDepth <= alpha)
                    continue;
#endif

                // Quiet SEE pruning.
                if (!pos.see_ge(move, -TP::SeeQuietMul * lmrDepth * lmrDepth))
                    continue;
            }
#endif
        }

        // --- 7. Extensions (Singular, Double, Negative, Safe Checks, 7th-Rank Pawns) ---
        int extension        = 0;
        ss->doubleExtensions = (ss - 1)->doubleExtensions;

        if (ss->ply < worker.rootDepth * 2) {
            if (!rootNode && depth >= 5 && move == ttMove && !excludedMove && ttHit
                && !is_decisive(ttValue) && (ttData.bound() & BOUND_LOWER)
                && ttData.depth() >= depth - 3) {

                const Value singularBeta  = Value(ttValue - (TP::SeBetaMul * depth) / 16);
                const int   singularDepth = (depth - 1) / 2;

                ss->excludedMove = move;
                const Value sv =
                    search<NonPV>(pos, ss, singularBeta - 1, singularBeta, singularDepth, cutNode);
                ss->excludedMove = MOVE_NONE;

                if (Stopped.load(std::memory_order_relaxed))
                    return VALUE_ZERO;

                if (sv < singularBeta) {
                    extension = 1;
                    if (!PvNode && sv < singularBeta - TP::SeDoubleMargin && ss->doubleExtensions < 10) {
                        extension = 2;
                        ++ss->doubleExtensions;
#ifdef C4_SINGULAR_V2
                        if (!capture && sv < singularBeta - 220)
                            extension = 3;
#endif
                    }
                } else if (singularBeta >= beta) {
                    return singularBeta;
                } else if (ttValue >= beta) {
                    extension = -2;
                } else if (cutNode) {
                    extension = -1;
#ifdef C4_SINGULAR_V2
                } else if (ttValue <= alpha) {
                    extension = -1;
#endif
                }
            } else if ((givesCheck && depth >= 6 && pos.see_ge(move, 0))
                       || (pt == PAWN && relative_rank(us, to) == RANK_7 && pos.see_ge(move, 0))) {
                extension = 1;
            }
        }

        const int newDepth = newDepthBase + extension;

        ss->currentMove         = move;
        ss->movedPiece          = movedPiece;
        ss->fromThr             = fromThr;
        ss->toThr               = toThr;
        ss->continuationHistory = &worker.continuationHistory(movedPiece, to);

        TT.prefetch(pos.key_after(move));
        const uint64_t nodesBeforeMove = worker.nodes;
        pos.do_move(move, st, givesCheck);
        worker.accum.push(pos);
        ++worker.nodes;

        maybe_check_time();

        // --- 8. PVS + LMR + Hindsight Deeper/Shallower Re-Search ---
        Value value = VALUE_ZERO;

#ifdef S1A_BUGFIX
        if (depth >= 2 && moveCount > 1 + int(rootNode) && r > 0) {
            const int d   = std::clamp(newDepth - r, 1, newDepth);
            ss->reduction = newDepth - d;
            value         = -search<NonPV>(pos, ss + 1, -(alpha + 1), -alpha, d, true);
            ss->reduction = 0;

            if (value > alpha && d < newDepth) {
                const bool doDeeper    = value > (bestValue + 24 + 2 * newDepth);
                const bool doShallower = value < (bestValue + newDepth);
                const int  reDepth     = std::max(1, newDepth + int(doDeeper) - int(doShallower));

                if (reDepth > d)
                    value = -search<NonPV>(pos, ss + 1, -(alpha + 1), -alpha, reDepth, !cutNode);

                if (!capture && !Stopped.load(std::memory_order_relaxed)
                    && (value <= alpha || value >= beta)) {
                    const int b = history_bonus(newDepth) / 2;
                    update_continuation_histories(ss, movedPiece, to, value >= beta ? b : -b);
                }
            }
        } else if (!PvNode || moveCount > 1) {
            const int d = (depth >= 2 && moveCount > 1 + int(rootNode) && r < 0)
                            ? std::min(newDepth + 1, MAX_PLY - 1)
                            : newDepth;
            value = -search<NonPV>(pos, ss + 1, -(alpha + 1), -alpha, d, !cutNode);
        }
#else
        if (depth >= 2 && moveCount > 1 + int(rootNode)) {
            const int d = std::clamp(newDepth - r, 1, newDepth + 1);
            value       = -search<NonPV>(pos, ss + 1, -(alpha + 1), -alpha, d, true);

            if (value > alpha && d < newDepth) {
                const bool doDeeper    = value > (bestValue + 24 + 2 * newDepth);
                const bool doShallower = value < (bestValue + newDepth);
                const int  reDepth     = std::max(1, newDepth + int(doDeeper) - int(doShallower));

                if (reDepth > d)
                    value = -search<NonPV>(pos, ss + 1, -(alpha + 1), -alpha, reDepth, !cutNode);

                if (!capture && !Stopped.load(std::memory_order_relaxed)
                    && (value <= alpha || value >= beta)) {
                    const int b = history_bonus(newDepth) / 2;
                    update_continuation_histories(ss, movedPiece, to, value >= beta ? b : -b);
                }
            }
        } else if (!PvNode || moveCount > 1) {
            value = -search<NonPV>(pos, ss + 1, -(alpha + 1), -alpha, newDepth, !cutNode);
        }
#endif

        if (PvNode && (moveCount == 1 || value > alpha)) {
            (ss + 1)->pv    = pv;
            (ss + 1)->pv[0] = MOVE_NONE;
            value           = -search<PV>(pos, ss + 1, -beta, -alpha, newDepth, false);
        }

        worker.accum.pop();
        pos.undo_move(move);

        if (Stopped.load(std::memory_order_relaxed))
            return VALUE_ZERO;

        if (rootNode) {
            RootMove& rm = *std::find(worker.rootMoves.begin(), worker.rootMoves.end(), move);
            rm.effortNodes += worker.nodes - nodesBeforeMove;

            if (moveCount == 1 || value > alpha) {
                rm.score = rm.uciScore = value;
                rm.selDepth            = worker.selDepth;
                rm.pv.resize(1);
                for (Move* m = (ss + 1)->pv; m && *m != MOVE_NONE; ++m)
                    rm.pv.push_back(*m);
            } else {
                rm.score = -VALUE_INFINITE;
            }
        }

        if (value > bestValue) {
            bestValue = value;
            if (value > alpha) {
                bestMove = move;
                if (PvNode && !rootNode)
                    update_pv(ss->pv, move, (ss + 1)->pv);
                if (value >= beta) {
                    ++ss->cutoffCnt;
                    break;
                }
                alpha = value;
            }
        }

        if (move != bestMove) {
            if (capture && captureCount < 32)
                capturesSearched[captureCount++] = move;
            else if (!capture && quietCount < 64)
                quietsSearched[quietCount++] = move;
        }
    }

    // --- 9. Terminal & Statistics Updates ---
    if (moveCount == 0) {
        bestValue = excludedMove ? alpha : (ss->inCheck ? mated_in(ss->ply) : draw_value(pos));
    } else if (bestMove != MOVE_NONE) {
#if defined(CADENZA_V2_SEARCH) || defined(S1B_CORRHIST)
        const int statDepth =
            (bestValue >= beta
             && ((!ss->inCheck && ss->staticEval != VALUE_NONE && ss->staticEval <= alphaOriginal)
#ifdef C4_LMR_V2
                 || bestValue > beta + 100
#endif
                 ))
                ? (depth + 1)
                : depth;
        const ThreatInfo& thrForStats = !pos.capture_stage(bestMove) ? ensure_threats() : threats;
        update_all_stats(pos, ss, bestMove, quietsSearched, quietCount, capturesSearched,
                         captureCount, thrForStats, statDepth);
#else
        update_all_stats(pos, ss, bestMove, quietsSearched, quietCount, capturesSearched,
                         captureCount, threats, depth);
#endif
    } else if (depth >= 3 && (ss - 1)->currentMove != MOVE_NONE
               && (ss - 1)->currentMove != MOVE_NULL && !pos.captured_piece()) {
        // Prior move led to an all-node fail-low: reward opponent's previous quiet move slightly.
        const Stack* prev1 = ss - 1;
        if (prev1->movedPiece != NO_PIECE) {
            update_continuation_histories(ss - 1, prev1->movedPiece, to_sq(prev1->currentMove),
                                          history_bonus(depth) / 2);
#ifdef C4_LMR_V2
            worker.mainHistory(~us, prev1->currentMove, prev1->fromThr, prev1->toThr)
                .update(history_bonus(depth) / 3);
#endif
        }
    }

#ifdef S1B_CORRHIST
    if (!(rootNode && worker.restrictedRoot) && !excludedMove && !ss->inCheck && depth >= 1
        && rawStaticEval != VALUE_NONE && ss->staticEval != VALUE_NONE
        && (bestMove == MOVE_NONE || !pos.capture_stage(bestMove))) {
        const bool informative =
            bestValue >= betaOriginal ? bestValue > ss->staticEval
                                      : (bestValue <= alphaOriginal ? bestValue < ss->staticEval
                                                                    : true);
        if (informative)
            update_correction(pos, ss, rawStaticEval, bestValue, depth);
    }
#else
    if (!(rootNode && worker.restrictedRoot) && !excludedMove && !ss->inCheck && depth >= 2
        && rawStaticEval != VALUE_NONE
        && (bestMove == MOVE_NONE || !pos.capture_stage(bestMove))) {
        const bool informative =
            bestValue >= betaOriginal ? bestValue > rawStaticEval
                                      : (bestValue <= alphaOriginal ? bestValue < rawStaticEval
                                                                    : true);
        if (informative)
            update_correction(pos, ss, rawStaticEval, bestValue, depth);
    }
#endif

    if (!excludedMove && !(rootNode && (worker.pvIdx || worker.restrictedRoot))) {
        const Bound bound = bestValue >= beta    ? BOUND_LOWER
                          : (PvNode && bestMove) ? BOUND_EXACT
                                                 : BOUND_UPPER;
        TT.save(tte, posKey, value_to_tt(bestValue, ss->ply), ss->ttPv, bound, depth, bestMove,
                rawStaticEval, TT.generation());
    }

    assert(bestValue > -VALUE_INFINITE && bestValue < VALUE_INFINITE);
    return bestValue;
}

// ------------------------------------------------------ iterative deepening

std::string format_pv_line(const RootMove& rm, int depth, TimePoint elapsed, int pvIdx) {
#ifdef FORGE_EMBED_SPSA
    const uint64_t reportedNodes = worker.nodes;
#else
    const uint64_t reportedNodes = (Search::Threads > 1) ? total_nodes() : worker.nodes;
#endif
    std::ostringstream ss;
    ss << "info depth " << depth << " seldepth " << rm.selDepth << " multipv " << (pvIdx + 1)
       << " score " << UCI::value(rm.uciScore) << " nodes " << reportedNodes << " nps "
       << (reportedNodes * 1000 / std::max<TimePoint>(elapsed, 1)) << " hashfull " << TT.hashfull()
       << " tbhits " << Syzygy::hits() << " time " << elapsed << " pv";
    for (Move m : rm.pv)
        ss << ' ' << UCI::move(m);
    return ss.str();
}

#ifndef FORGE_EMBED_SPSA
Worker* select_best_worker() {
    Worker* best = Workers[0].get();
    if (Workers.size() <= 1 || best->completedRootMoves.empty())
        return best;

    Value minScore = VALUE_INFINITE;
    for (const auto& w : Workers) {
        if (w && w->completedDepth > 0 && !w->completedRootMoves.empty())
            minScore = std::min(minScore, w->completedRootMoves[0].score);
    }
    if (minScore == VALUE_INFINITE)
        return best;

    auto vote_for = [&](Move m) {
        int64_t v = 0;
        for (const auto& w : Workers) {
            if (!w || w->completedDepth <= 0 || w->completedRootMoves.empty())
                continue;
            if (w->completedRootMoves[0].pv[0] == m)
                v += int64_t(w->completedRootMoves[0].score - minScore + 14) * w->completedDepth;
        }
        return v;
    };

    for (size_t i = 1; i < Workers.size(); ++i) {
        Worker* cand = Workers[i].get();
        if (!cand || cand->completedDepth <= 0 || cand->completedRootMoves.empty())
            continue;

        const Value bestScore = best->completedRootMoves[0].score;
        const Value candScore = cand->completedRootMoves[0].score;

        if (is_win(bestScore)) {
            if (candScore > bestScore)
                best = cand;
        } else if (is_win(candScore)) {
            best = cand;
        } else if (is_loss(bestScore)) {
            if (candScore > bestScore)
                best = cand;
        } else if (!is_loss(candScore)) {
            const int64_t bestVote = vote_for(best->completedRootMoves[0].pv[0]);
            const int64_t candVote = vote_for(cand->completedRootMoves[0].pv[0]);
            if (candVote > bestVote
                || (candVote == bestVote && cand->completedDepth > best->completedDepth)
                || (candVote == bestVote && cand->completedDepth == best->completedDepth
                    && candScore > bestScore))
                best = cand;
        }
    }
    return best;
}
#endif

void iterative_deepening(Position* pos) {
    const bool isMain = (worker.threadIdx == 0);
    if (worker.rootMoves.empty()) {
        if (isMain && !worker.silent) {
            std::cout << "info depth 0 score "
                      << UCI::value(pos->checkers() ? -VALUE_MATE : VALUE_DRAW) << std::endl;
            wait_for_output_permission();
            std::cout << "bestmove 0000" << std::endl;
        }
        return;
    }

    worker.accum.set_weights(&NNUEv2::weights());
    worker.accum.reset(*pos);
    worker.rootColor = pos->side_to_move();

    Stack  stack[MAX_PLY + 12] = {};
    Stack* ss                  = stack + 8;
    Move   pv[MAX_PLY + 1];

    for (int i = 1; i <= 8; ++i) {
        (ss - i)->continuationHistory = &worker.sentinelContinuation;
        (ss - i)->staticEval          = VALUE_NONE;
        (ss - i)->currentMove         = MOVE_NONE;
        (ss - i)->movedPiece          = NO_PIECE;
    }
    for (int i = 0; i <= MAX_PLY + 2; ++i)
        (ss + i)->ply = i;
    ss->pv = pv;

    Value          bestValue         = -VALUE_INFINITE;
    Value          previousBest      = VALUE_NONE;
    Move           lastBestMove      = MOVE_NONE;
    int            lastBestMoveDepth = 0;
#ifdef CADENZA_V2_TM
    Value          lastMateScore     = VALUE_NONE;
    int            mateStreak        = 0;
#endif
    Value          scoreHistory[3]   = {VALUE_NONE, VALUE_NONE, VALUE_NONE};
    int            scoreHistoryCount = 0;
    int            scoreHistoryNext  = 0;
    worker.completedRootMoves.clear();
    const RootMove legalFallback     = worker.rootMoves.front();

    const int multiPV = std::min<int>(std::max(1, Search::MultiPV), int(worker.rootMoves.size()));

    static constexpr int SkipSize[20]  = {1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4};
    static constexpr int SkipPhase[20] = {0, 1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 6, 7};

    while (++worker.rootDepth < MAX_PLY && !Stopped.load(std::memory_order_relaxed)
           && !(Limits.depth && worker.rootDepth > Limits.depth)) {

        // Lazy SMP depth diversity for helper threads (main thread stays strictly unmodified).
        if (!isMain && worker.rootDepth > 1) {
            const int idx = (worker.threadIdx - 1) % 20;
            if (((worker.rootDepth + SkipPhase[idx]) / SkipSize[idx]) % 2 == 0)
                continue;
        }

        const TimePoint iterationStartTime  = Time.elapsed();
        const uint64_t  iterationStartNodes = worker.nodes;

        for (RootMove& rm : worker.rootMoves) {
            rm.previousScore = rm.score;
            rm.effortNodes   = 0;
        }

        for (worker.pvIdx = 0;
             worker.pvIdx < multiPV && !Stopped.load(std::memory_order_relaxed); ++worker.pvIdx) {

            worker.selDepth = 0;

            Value delta = Value(TP::AspDelta + (isMain ? 0 : (worker.threadIdx & 3) * 2));
            Value alpha = -VALUE_INFINITE;
            Value beta  = VALUE_INFINITE;

            if (worker.rootDepth >= 4) {
                const Value prev = worker.rootMoves[worker.pvIdx].previousScore;
                delta            = Value(TP::AspDelta + std::abs(prev) / 64
                                         + (isMain ? 0 : (worker.threadIdx & 3) * 2));
                alpha            = std::max(Value(prev - delta), -VALUE_INFINITE);
                beta             = std::min(Value(prev + delta), VALUE_INFINITE);
            }

            int failHighCount = 0;

            while (true) {
#ifdef S1A_BUGFIX
                const int adjustedDepth =
                    std::max(1, worker.rootDepth - std::min(failHighCount, 3));
#else
                const int adjustedDepth = std::max(1, worker.rootDepth - failHighCount);
#endif
                bestValue = search<Root>(*pos, ss, alpha, beta, adjustedDepth, false);

                std::stable_sort(worker.rootMoves.begin() + worker.pvIdx, worker.rootMoves.end());

                if (Stopped.load(std::memory_order_relaxed))
                    break;

                if (bestValue <= alpha) {
                    beta          = Value((alpha + beta) / 2);
                    alpha         = std::max(Value(bestValue - delta), -VALUE_INFINITE);
                    failHighCount = 0;
#ifdef S1A_BUGFIX
                    if (delta > 500 || is_decisive(bestValue))
                        alpha = -VALUE_INFINITE;
#endif
                } else if (bestValue >= beta) {
                    beta = std::min(Value(bestValue + delta), VALUE_INFINITE);
#ifdef S1A_BUGFIX
                    if (!is_decisive(bestValue))
                        ++failHighCount;
                    if (delta > 500 || is_decisive(bestValue))
                        beta = VALUE_INFINITE;
#else
                    ++failHighCount;
#endif
                } else {
                    break;
                }

                delta = Value(delta + delta / 3);
            }

            std::stable_sort(worker.rootMoves.begin(), worker.rootMoves.begin() + worker.pvIdx + 1);
        }

        worker.atomicNodes.store(worker.nodes, std::memory_order_relaxed);

        if (!Stopped.load(std::memory_order_relaxed)) {
            worker.completedDepth     = worker.rootDepth;
            worker.completedRootMoves = worker.rootMoves;

            if (isMain && !worker.silent)
                for (int i = 0; i < multiPV; ++i)
                    std::cout << format_pv_line(worker.rootMoves[i], worker.rootDepth,
                                                Time.elapsed(), i)
                              << std::endl;
        } else if (multiPV == 1 && !worker.completedRootMoves.empty() && !worker.rootMoves.empty()
                   && worker.rootMoves[0].score > -VALUE_INFINITE
                   && worker.rootMoves[0].pv[0] != worker.completedRootMoves[0].pv[0]
                   && worker.rootMoves[0].score > worker.completedRootMoves[0].score) {
            // Preserve a strictly better move discovered before hard timeout.
            worker.completedRootMoves[0] = worker.rootMoves[0];
        }

        if (!isMain)
            continue;

#ifdef S1A_BUGFIX
        const Move prevBestMoveForMate = lastBestMove;
#endif
        if (worker.rootMoves[0].pv[0] != lastBestMove) {
            lastBestMove      = worker.rootMoves[0].pv[0];
            lastBestMoveDepth = worker.rootDepth;
        }

        if (Limits.mate && bestValue >= VALUE_MATE_IN_MAX_PLY
            && VALUE_MATE - bestValue <= 2 * Limits.mate)
            break;

#ifdef CADENZA_V2_TM
        if (Time.optimum() && !Stopped.load(std::memory_order_relaxed)
            && !Pondering.load(std::memory_order_relaxed)) {
            // Instant exit on a single legal move (just enough depth to populate TT/eval).
            if (worker.rootMoves.size() == 1 && worker.rootDepth >= 4)
                break;

            // Stop early on confirmed forced mates instead of burning 4-6s/move on M13..M7.
            const Value topScore = worker.rootMoves[0].score;
            if (!Limits.mate && multiPV == 1 && is_decisive(topScore) && worker.rootDepth >= 6) {
#ifdef S1A_BUGFIX
                if (topScore == lastMateScore && worker.rootMoves[0].pv[0] == prevBestMoveForMate)
#else
                if (topScore == lastMateScore && worker.rootMoves[0].pv[0] == lastBestMove)
#endif
                    ++mateStreak;
                else {
                    lastMateScore = topScore;
                    mateStreak    = 1;
                }
                if (mateStreak >= 2)
                    break;
            } else {
                mateStreak    = 0;
                lastMateScore = VALUE_NONE;
            }
        }
#endif

        if (Time.optimum() && !Stopped.load(std::memory_order_relaxed)) {
            const TimePoint elapsed       = Time.elapsed();
            const TimePoint lastIteration = elapsed - iterationStartTime;
            TimePoint       target        = Time.optimum();

            if (AdaptiveTime && multiPV == 1) {
                const int stableFor = worker.rootDepth - lastBestMoveDepth;
#ifdef S1D_TM
                const double stabMin = 0.52;
                const double stabMax = 1.32;
                const double stabilityFactor =
                    stableFor == 0 ? stabMax
                  : stableFor == 1 ? (1.0 + (stabMax - 1.0) * 0.45)
                  : stableFor <= 3 ? 1.00
                  : stableFor <= 5 ? (1.0 - (1.0 - stabMin) * 0.55)
                                   : stabMin;
#elif defined(CADENZA_V2_TM)
                const double stabMin = double(TP::TmStabMin) / 100.0;
                const double stabMax = double(TP::TmStabMax) / 100.0;
                const double stabilityFactor =
                    stableFor == 0 ? stabMax
                  : stableFor == 1 ? (1.0 + (stabMax - 1.0) * 0.45)
                  : stableFor <= 3 ? 1.00
                  : stableFor <= 5 ? (1.0 - (1.0 - stabMin) * 0.55)
                                   : stabMin;
#else
                const double stabilityFactor = stableFor == 0 ? 1.30
                                             : stableFor == 1 ? 1.10
                                             : stableFor <= 3 ? 1.00
                                             : stableFor <= 5 ? 0.80
                                                              : 0.65;
#endif

                double scoreFactor = 1.0;
                if (scoreHistoryCount) {
                    int scoreSum = 0;
                    for (int i = 0; i < scoreHistoryCount; ++i)
                        scoreSum += int(scoreHistory[i]);
                    const double rollingMean = double(scoreSum) / scoreHistoryCount;
                    const double scoreDrop   = rollingMean - int(worker.rootMoves[0].score);
                    scoreFactor              = std::clamp(1.0 + scoreDrop / 100.0, 0.80, 1.50);
                }

                const uint64_t iterNodes = worker.nodes - iterationStartNodes;
                const double   effort =
                    iterNodes ? double(worker.rootMoves[0].effortNodes) / double(iterNodes) : 1.0;
#ifdef S1D_TM
                const double effortFactor = std::clamp(1.50 - 1.00 * effort, 0.50, 1.45);
                double       drawFactor   = 1.0;
                if (popcount(pos->pieces()) <= 10 && std::abs(int(worker.rootMoves[0].score)) <= 5
                    && worker.rootDepth >= 12)
                    drawFactor = 0.40;
                const double scaled = double(Time.optimum()) * stabilityFactor * scoreFactor
                                    * effortFactor * drawFactor;
                target = std::clamp<TimePoint>(
                    TimePoint(scaled),
                    std::max<TimePoint>(1, Time.optimum() * 25 / 100),
                    Time.maximum());
#elif defined(CADENZA_V2_TM)
                const double effortFactor =
                    std::clamp(double(TP::TmEffortBase) / 100.0
                                   - (double(TP::TmEffortMul) / 100.0) * effort,
                               0.72, 1.50);
                double shuffleFactor = 1.0;
                if (pos->rule50_count() >= 50 && stableFor >= 3 && scoreFactor <= 1.05)
                    shuffleFactor = 0.60;
                const double scaled =
                    double(Time.optimum()) * stabilityFactor * scoreFactor * effortFactor * shuffleFactor;
                target = std::clamp<TimePoint>(
                    TimePoint(scaled),
                    std::max<TimePoint>(1, Time.optimum() * TP::TmMinFloor / 100),
                    Time.maximum());
#else
                const double effortFactor = std::clamp(1.65 - 1.15 * effort, 0.55, 1.55);

                const double scaled =
                    double(Time.optimum()) * stabilityFactor * scoreFactor * effortFactor;
                target = std::clamp<TimePoint>(TimePoint(scaled),
                                               std::max<TimePoint>(1, Time.optimum() * 2 / 5),
                                               Time.maximum());
#endif
            } else {
                double    scale     = 1.0;
                const int stableFor = worker.rootDepth - lastBestMoveDepth;
                if (stableFor >= 4)
                    scale *= 0.65;
                else if (stableFor == 0)
                    scale *= 1.35;
                if (previousBest != VALUE_NONE && bestValue + 20 < previousBest)
                    scale *= 1.4;
                target = std::min<TimePoint>(TimePoint(double(Time.optimum()) * scale),
                                             Time.maximum());
            }

            const bool targetExpired = elapsed > target;
#ifdef S1D_TM
            const TimePoint predNext = elapsed + lastIteration * 160 / 100;
            const bool      nextTooLate =
                AdaptiveTime && multiPV == 1 && (predNext > target || predNext > Time.maximum());
#elif defined(CADENZA_V2_TM)
            const TimePoint predNext = elapsed + lastIteration * TP::TmNextPred / 100;
            const bool      nextTooLate =
                AdaptiveTime && multiPV == 1 && (predNext > target || predNext > Time.maximum());
#else
            const bool nextTooLate   = AdaptiveTime && multiPV == 1
                                    && (elapsed + TimePoint(1.5 * double(lastIteration)) > target
                                        || elapsed + TimePoint(1.5 * double(lastIteration))
                                               > Time.maximum());
#endif

            if (targetExpired || nextTooLate) {
                if (Pondering.load(std::memory_order_relaxed))
                    StopOnPonderHit.store(true, std::memory_order_relaxed);
                else
                    break;
            }
        }

        const Value completedScore = worker.rootMoves[0].score;
        if (!is_decisive(completedScore)) {
            scoreHistory[scoreHistoryNext] = completedScore;
            scoreHistoryNext               = (scoreHistoryNext + 1) % 3;
            scoreHistoryCount              = std::min(scoreHistoryCount + 1, 3);
#ifdef C4_OPTIMISM
            if (worker.rootDepth >= 2) {
                const int sc  = std::clamp(int(completedScore), -1500, 1500);
                const int opt = (120 * sc) / (std::abs(sc) + 220);
                worker.optimism[worker.rootColor]  = opt;
                worker.optimism[~worker.rootColor] = -opt;
            }
#endif
        }
        previousBest = bestValue;
    }

    worker.atomicNodes.store(worker.nodes, std::memory_order_relaxed);
    if (!isMain)
        return;

#ifndef FORGE_EMBED_SPSA
    // Stop and join all Lazy SMP helpers before choosing bestmove or printing output.
    if (!HelperThreads.empty()) {
        Stopped.store(true, std::memory_order_relaxed);
        join_helpers();
    }
#endif

    if (worker.silent)
        return;

    wait_for_output_permission();

    const RootMove* chosen = worker.completedRootMoves.empty() ? &legalFallback
                                                               : &worker.completedRootMoves[0];
#ifndef FORGE_EMBED_SPSA
    if (Search::Threads > 1 && multiPV == 1 && !worker.restrictedRoot) {
        Worker* bestW = select_best_worker();
        if (bestW && !bestW->completedRootMoves.empty()) {
            chosen = &bestW->completedRootMoves[0];
            if (bestW != Workers[0].get())
                std::cout << format_pv_line(*chosen, bestW->completedDepth, Time.elapsed(), 0)
                          << std::endl;
        }
    }
#endif

    std::cout << "bestmove " << UCI::move(chosen->pv[0]);
    if (Search::Ponder.load(std::memory_order_relaxed) && chosen->pv.size() > 1)
        std::cout << " ponder " << UCI::move(chosen->pv[1]);
    std::cout << std::endl;
}

}  // namespace

// ---------------------------------------------------------------- public

void Search::init() {
#ifndef FORGE_EMBED_SPSA
    ensure_workers(Search::Threads);
#endif
    const double qBase = double(TP::LmrQuietBase) / 100.0;
    const double qDiv  = double(TP::LmrQuietDiv) / 100.0;
    const double nBase = double(TP::LmrNoisyBase) / 100.0;
    const double nDiv  = double(TP::LmrNoisyDiv) / 100.0;
    for (int d = 1; d < 64; ++d)
        for (int m = 1; m < 64; ++m) {
            LMR[0][d][m] = int(1024.0 * (qBase + std::log(double(d)) * std::log(double(m)) / qDiv));
            LMR[1][d][m] = int(1024.0 * (nBase + std::log(double(d)) * std::log(double(m)) / nDiv));
        }
}

void Search::set_threads(int n) {
    wait();
    Search::Threads = std::clamp(n, 1, 256);
#ifndef FORGE_EMBED_SPSA
    ensure_workers(Search::Threads);
#endif
}

#ifdef FORGE_TUNE
void Search::print_tune_options() {
#define FORGE_PRINT_OPT(Name, Default, MinV, MaxV)                                                 \
    std::cout << "option name " #Name " type spin default " << Default << " min " << MinV          \
              << " max " << MaxV << "\n";
    FORGE_ALL_TUNE_PARAMS(FORGE_PRINT_OPT)
#undef FORGE_PRINT_OPT
}

bool Search::set_tune_param(const std::string& name, int value) {
#define FORGE_SET_OPT(Name, Default, MinV, MaxV)                                                   \
    if (name == #Name) {                                                                           \
        TP::Name = std::clamp(value, MinV, MaxV);                                                  \
        if (name == "LmrQuietBase" || name == "LmrQuietDiv" || name == "LmrNoisyBase"              \
            || name == "LmrNoisyDiv")                                                              \
            Search::init();                                                                        \
        return true;                                                                               \
    }
    FORGE_ALL_TUNE_PARAMS(FORGE_SET_OPT)
#undef FORGE_SET_OPT
    return false;
}
#endif

void Search::clear() {
    wait();
    TT.clear();
#ifdef FORGE_EMBED_SPSA
    worker.clear();
#else
    ensure_workers(Search::Threads);
    for (auto& w : Workers)
        if (w)
            w->clear();
#endif
}

void Search::start(Position& pos, const LimitsType& limits) {
    wait();
#ifndef FORGE_EMBED_SPSA
    ensure_workers(Search::Threads);
#endif
    {
        std::lock_guard<std::mutex> lock(OutputMutex);
        ExplicitStop = false;
    }
    Pondering.store(limits.ponder, std::memory_order_relaxed);
    StopOnPonderHit.store(false, std::memory_order_relaxed);
    Stopped.store(false, std::memory_order_relaxed);

    Limits = limits;
#ifdef CADENZA_V2_TM
    Time.init(Limits, pos.side_to_move(), pos.game_ply(), Search::MoveOverhead,
              TimeManager::Config{TP::TmMtg, TP::TmIncPct, TP::TmMaxMul, TP::TmRampBase});
#else
    Time.init(Limits, pos.side_to_move(), pos.game_ply(), Search::MoveOverhead);
#endif

    std::vector<RootMove> baseRootMoves;
    size_t                legalTotal = 0;
    for (const ExtMove& m : MoveList<LEGAL>(pos)) {
        ++legalTotal;
        if (Limits.searchmoves.empty()
            || std::find(Limits.searchmoves.begin(), Limits.searchmoves.end(), Move(m))
                   != Limits.searchmoves.end())
            baseRootMoves.emplace_back(Move(m));
    }
    const bool restricted = !Limits.searchmoves.empty() && baseRootMoves.size() < legalTotal;

    const int nThreads = std::clamp(Search::Threads, 1, 256);
#ifndef FORGE_EMBED_SPSA
    for (int t = 0; t < nThreads; ++t) {
        Worker& w        = *Workers[t];
        w.threadIdx      = t;
        w.nodes          = 0;
        w.evalCount      = 0;
        w.atomicNodes.store(0, std::memory_order_relaxed);
        w.rootDepth      = 0;
        w.completedDepth = 0;
        w.selDepth       = 0;
        w.pvIdx          = 0;
        w.nmpMinPly      = 0;
        w.silent         = (t != 0);
        w.restrictedRoot = restricted;
        w.rootMoves      = baseRootMoves;
        w.completedRootMoves.clear();
    }
#endif

    struct HelperPos {
        std::vector<StateInfo> states;
        Position               pos;
    };
    std::shared_ptr<std::deque<HelperPos>> helperPositions;
    if (nThreads > 1 && !baseRootMoves.empty()) {
        helperPositions = std::make_shared<std::deque<HelperPos>>();
        for (int t = 1; t < nThreads; ++t) {
            helperPositions->emplace_back();
            pos.clone_into(helperPositions->back().pos, helperPositions->back().states);
        }
    }

    Syzygy::reset_hits();
    TT.new_search();
    Running.store(true, std::memory_order_relaxed);

    SearchThread = std::thread([&pos, nThreads, helperPositions] {
#ifndef FORGE_EMBED_SPSA
        CurrentWorker = Workers[0].get();
        if (Syzygy::is_loaded() && !Workers[0]->rootMoves.empty() && Search::MultiPV == 1
            && !Limits.mate && !Limits.infinite && !Pondering.load(std::memory_order_relaxed)) {
            std::vector<Move> allowed;
            allowed.reserve(Workers[0]->rootMoves.size());
            for (const auto& rm : Workers[0]->rootMoves)
                allowed.push_back(rm.pv[0]);
            Syzygy::RootResult tb;
            if (Syzygy::root(pos, allowed, tb)) {
                const TimePoint elapsed = std::max<TimePoint>(1, Time.elapsed());
                std::cout << "info depth 1 seldepth 1 multipv 1 score " << UCI::value(tb.value)
                          << " nodes 1 nps 1000 hashfull " << TT.hashfull() << " tbhits "
                          << Syzygy::hits() << " time " << elapsed << " pv " << UCI::move(tb.move)
                          << std::endl;
                wait_for_output_permission();
                std::cout << "bestmove " << UCI::move(tb.move) << std::endl;
                Running.store(false, std::memory_order_release);
                return;
            }
        }
        HelperThreads.clear();
        if (nThreads > 1 && helperPositions) {
            HelperThreads.reserve(size_t(nThreads - 1));
            for (int t = 1; t < nThreads; ++t) {
                HelperThreads.emplace_back([helperPositions, t] {
                    CurrentWorker = Workers[t].get();
                    iterative_deepening(&(*helperPositions)[size_t(t - 1)].pos);
                });
            }
        }
        CurrentWorker = Workers[0].get();
#endif
        iterative_deepening(&pos);
        Running.store(false, std::memory_order_release);
    });
}

Search::BenchResult Search::search_sync(Position& pos, int maxDepth) {
    wait();
#ifndef FORGE_EMBED_SPSA
    ensure_workers(Search::Threads);
#endif
    Pondering.store(false, std::memory_order_relaxed);
    StopOnPonderHit.store(false, std::memory_order_relaxed);
    Stopped.store(false, std::memory_order_relaxed);

    Limits           = LimitsType{};
    Limits.startTime = now_ms();
    Limits.depth     = maxDepth;
    Time.init(Limits, pos.side_to_move(), pos.game_ply(), 0);

    std::vector<RootMove> baseRootMoves;
    for (const ExtMove& m : MoveList<LEGAL>(pos))
        baseRootMoves.emplace_back(Move(m));

    const int nThreads = std::clamp(Search::Threads, 1, 256);
#ifndef FORGE_EMBED_SPSA
    for (int t = 0; t < nThreads; ++t) {
        Worker& w        = *Workers[t];
        w.threadIdx      = t;
        w.nodes          = 0;
        w.evalCount      = 0;
        w.atomicNodes.store(0, std::memory_order_relaxed);
        w.rootDepth      = 0;
        w.completedDepth = 0;
        w.selDepth       = 0;
        w.pvIdx          = 0;
        w.nmpMinPly      = 0;
        w.silent         = true;
        w.restrictedRoot = false;
        w.rootMoves      = baseRootMoves;
        w.completedRootMoves.clear();
    }

    struct HelperPos {
        std::vector<StateInfo> states;
        Position               pos;
    };
    std::deque<HelperPos> helperPositions;
    HelperThreads.clear();
    if (nThreads > 1 && !baseRootMoves.empty()) {
        for (int t = 1; t < nThreads; ++t) {
            helperPositions.emplace_back();
            pos.clone_into(helperPositions.back().pos, helperPositions.back().states);
        }
        HelperThreads.reserve(size_t(nThreads - 1));
        for (int t = 1; t < nThreads; ++t) {
            HelperThreads.emplace_back([&helperPositions, t] {
                CurrentWorker = Workers[t].get();
                iterative_deepening(&helperPositions[size_t(t - 1)].pos);
            });
        }
    }
    CurrentWorker = Workers[0].get();
#endif

    TT.new_search();
    iterative_deepening(&pos);

    BenchResult res;
#ifndef FORGE_EMBED_SPSA
    Worker* chosenW = (nThreads > 1) ? select_best_worker() : Workers[0].get();
    if (chosenW && !chosenW->completedRootMoves.empty()) {
        res.bestMove = chosenW->completedRootMoves[0].pv[0];
        res.score    = chosenW->completedRootMoves[0].uciScore;
        res.depth    = chosenW->completedDepth;
    } else if (!Workers[0]->rootMoves.empty()) {
        res.bestMove = Workers[0]->rootMoves[0].pv[0];
        res.score    = Workers[0]->rootMoves[0].uciScore;
        res.depth    = Workers[0]->completedDepth;
    }
    res.nodes = total_nodes();
#else
    if (!worker.rootMoves.empty()) {
        res.bestMove = worker.rootMoves[0].pv[0];
        res.score    = worker.rootMoves[0].uciScore;
    }
    res.depth = worker.completedDepth;
    res.nodes = worker.nodes;
#endif
    return res;
}

void Search::stop() {
    {
        std::lock_guard<std::mutex> lock(OutputMutex);
        ExplicitStop = true;
        Pondering.store(false, std::memory_order_relaxed);
        Stopped.store(true, std::memory_order_relaxed);
    }
    OutputReady.notify_all();
    wait();
}

void Search::wait() {
    if (SearchThread.joinable())
        SearchThread.join();
#ifndef FORGE_EMBED_SPSA
    join_helpers();
#endif
}

void Search::ponderhit() {
    {
        std::lock_guard<std::mutex> lock(OutputMutex);
        Pondering.store(false, std::memory_order_relaxed);
        if (StopOnPonderHit.exchange(false, std::memory_order_relaxed))
            Stopped.store(true, std::memory_order_relaxed);
    }
    OutputReady.notify_all();
}

bool     Search::running() { return Running.load(std::memory_order_relaxed); }
uint64_t Search::nodes_searched() {
#ifdef FORGE_EMBED_SPSA
    return worker.nodes;
#else
    return total_nodes();
#endif
}

#ifdef FORGE_EMBED_SPSA
namespace Embed {

struct ParamMeta {
    const char* name;
    int         defVal;
    int         minVal;
    int         maxVal;
};

inline const std::vector<ParamMeta>& param_meta() {
    static const std::vector<ParamMeta> meta = {
#define FORGE_META_ITEM(Name, Default, MinV, MaxV) {#Name, Default, MinV, MaxV},
        FORGE_ALL_TUNE_PARAMS(FORGE_META_ITEM)
#undef FORGE_META_ITEM
    };
    return meta;
}

inline void load_tp_from_vec(const std::vector<int>& vals) {
    size_t idx = 0;
#define FORGE_LOAD_TP(Name, Default, MinV, MaxV) TP::Name = std::clamp(vals[idx++], MinV, MaxV);
    FORGE_ALL_TUNE_PARAMS(FORGE_LOAD_TP)
#undef FORGE_LOAD_TP
}

struct EngineSlot {
    EmbedState       state;
    std::vector<int> params;

    explicit EngineSlot(size_t hashMb = 16) {
        state.ttObj.resize(hashMb);
        const auto& meta = param_meta();
        params.resize(meta.size());
        for (size_t i = 0; i < meta.size(); ++i)
            params[i] = meta[i].defVal;
        g_embed = &state;
        load_tp_from_vec(params);
        Search::init();
    }

    void set_params(const std::vector<int>& vals) {
        params  = vals;
        g_embed = &state;
        load_tp_from_vec(params);
        Search::init();
    }

    void new_game() {
        g_embed = &state;
        state.ttObj.clear();
        state.workerObj.clear();
    }

    struct MoveResult {
        Move      bestMove  = MOVE_NONE;
        Value     score     = VALUE_ZERO;
        int       depth     = 0;
        uint64_t  nodes     = 0;
        TimePoint elapsedMs = 0;
    };

    MoveResult search_move(Position& pos, const LimitsType& lim, TimePoint overheadMs = 10) {
        g_embed = &state;
        load_tp_from_vec(params);
        state.stoppedObj.store(false, std::memory_order_relaxed);
        state.limitsObj           = lim;
        state.limitsObj.startTime = now_ms();
#ifdef CADENZA_V2_TM
        state.timeObj.init(state.limitsObj, pos.side_to_move(), pos.game_ply(), overheadMs,
                           TimeManager::Config{TP::TmMtg, TP::TmIncPct, TP::TmMaxMul,
                                               TP::TmRampBase});
#else
        state.timeObj.init(state.limitsObj, pos.side_to_move(), pos.game_ply(), overheadMs);
#endif
        Worker& w         = state.workerObj;
        w.nodes           = 0;
        w.evalCount       = 0;
        w.rootDepth       = 0;
        w.completedDepth  = 0;
        w.selDepth        = 0;
        w.pvIdx           = 0;
        w.nmpMinPly       = 0;
        w.silent          = true;
        w.restrictedRoot  = false;
        w.rootMoves.clear();
        for (const ExtMove& m : MoveList<LEGAL>(pos))
            w.rootMoves.emplace_back(Move(m));

        state.ttObj.new_search();
        iterative_deepening(&pos);

        MoveResult res;
        res.elapsedMs = std::max<TimePoint>(0, now_ms() - state.limitsObj.startTime);
        if (!w.rootMoves.empty()) {
            res.bestMove = w.rootMoves[0].pv[0];
            res.score    = w.rootMoves[0].uciScore;
        }
        res.depth = w.completedDepth;
        res.nodes = w.nodes;
        return res;
    }
};

}  // namespace Embed
#undef worker
#undef TT
#undef Time
#undef Limits
#undef LMR
#undef Stopped
#endif

}  // namespace boring
