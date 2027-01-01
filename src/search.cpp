// FORGE v2 — Phase 1b: clean, high-selectivity single-thread alpha-beta search.
// GPL-3.0-or-later.
//
// Phase 1b upgrades over Phase 1a:
//  - Threat-aware butterfly history + pawn-structure history + 6-ply contHist
//  - 6-table correction history (pawn, minor, white/black non-pawn, cont2, prevMove)
//  - 1024-scaled fractional LMR + hindsight deeper/shallower LMR re-search
//  - Two-stage IIR, tighter qsearch SEE (>= 0), capture futility + capHist SEE pruning
//  - Singular extensions from depth 5 + double/negative extensions

#include <cstdlib>
#include <new>
#if defined(__linux__)
#include <sys/mman.h>
#endif
#include "c6_eval.h"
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

#include "fortress.h"
#include "fortress_oracle.h"
#include "movegen.h"
#include "movepick.h"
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
#define FORGE_TUNE_PARAM(Name, Default, MinV, MaxV) [[maybe_unused]] constexpr int Name = Default;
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

struct FortressCertTable {
    static constexpr int MAX_CERTS = 16;
    Key               keys[MAX_CERTS]      = {};
    Bitboard          occs[MAX_CERTS]      = {};
    Color             attackers[MAX_CERTS] = {};
    std::atomic<int>  count{0};
    std::atomic<bool> allRootChildren{false};
    Color             allRootAttacker      = WHITE;
    std::mutex        writeMutex;

    void clear() {
        std::lock_guard<std::mutex> lock(writeMutex);
        count.store(0, std::memory_order_release);
        allRootChildren.store(false, std::memory_order_release);
        allRootAttacker = WHITE;
    }
    void set_all_root(Color attacker) {
        std::lock_guard<std::mutex> lock(writeMutex);
        allRootAttacker = attacker;
        allRootChildren.store(true, std::memory_order_release);
    }
    bool add(Key k, Bitboard occ, Color attacker) {
        std::lock_guard<std::mutex> lock(writeMutex);
        const int n = count.load(std::memory_order_relaxed);
        for (int i = 0; i < n; ++i)
            if (keys[i] == k && occs[i] == occ)
                return true;
        if (n >= MAX_CERTS)
            return false;
        keys[n]      = k;
        occs[n]      = occ;
        attackers[n] = attacker;
        count.store(n + 1, std::memory_order_release);
        return true;
    }
    bool any_active() const {
        return allRootChildren.load(std::memory_order_acquire)
            || count.load(std::memory_order_acquire) > 0;
    }
    bool lookup(int ply, const Position& pos, Color& outAttacker) const {
        if (ply == 1 && allRootChildren.load(std::memory_order_acquire)) {
            outAttacker = allRootAttacker;
            return true;
        }
        const int n = count.load(std::memory_order_acquire);
        if (n == 0)
            return false;
        const Key      k   = pos.key();
        const Bitboard occ = pos.pieces();
        for (int i = 0; i < n; ++i)
            if (keys[i] == k && occs[i] == occ) {
                outAttacker = attackers[i];
                return true;
            }
        return false;
    }
};

struct alignas(64) Worker {
    // The move-ordering tables are read at every node: keep them on 2 MB pages, like the hash table and the net
    static constexpr size_t HUGE_PAGE = size_t(2) << 20;
    static void* operator new(size_t n, std::align_val_t) {
        n = (n + HUGE_PAGE - 1) & ~(HUGE_PAGE - 1);
        void* p = std::aligned_alloc(HUGE_PAGE, n);
        if (!p) throw std::bad_alloc();
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        madvise(p, n, MADV_HUGEPAGE);
#endif
        return p;
    }
    static void operator delete(void* p, std::align_val_t) { std::free(p); }
    ButterflyHistory    mainHistory;
    LowPlyHistory       lowPlyHistory;
    PawnHistory         pawnHistory;
    CaptureHistory      captureHistory;
    ContinuationHistory continuationHistory;
    CorrectionHistory   corrHistory;
    PieceToHistory      sentinelContinuation;
    C6::Stack           c6;   // accumulators of the evaluation, one entry per ply
    Key                 fortressChecked[64] = {};
    int                 fortressCheckedCnt  = 0;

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

    void clear() {
        mainHistory.clear();
        lowPlyHistory.clear();
        pawnHistory.clear();
        captureHistory.clear();
        continuationHistory.clear();
        corrHistory.clear();
        sentinelContinuation = PieceToHistory{};
        fortressCheckedCnt = 0;
        rootMoves.clear();
        completedRootMoves.clear();
        nodes = evalCount = 0;
        atomicNodes.store(0, std::memory_order_relaxed);
        rootDepth = completedDepth = selDepth = pvIdx = nmpMinPly = 0;
    }
};

#ifdef FORGE_EMBED_SPSA
struct EmbedState {
    Worker             workerObj;
    TranspositionTable ttObj;
    TimeManager        timeObj;
    LimitsType         limitsObj;
    FortressCertTable  fortressCertsObj;
    int                lmrObj[2][64][64]{};
    std::atomic<bool>  stoppedObj{false};
};

thread_local EmbedState* g_embed = nullptr;

#define worker              (g_embed->workerObj)
#define TT                  (g_embed->ttObj)
#define Time                (g_embed->timeObj)
#define Limits              (g_embed->limitsObj)
#define SharedFortressCerts (g_embed->fortressCertsObj)
#define LMR                 (g_embed->lmrObj)
#define Stopped             (g_embed->stoppedObj)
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
FortressCertTable                      SharedFortressCerts;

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

inline Key tt_key(const Position& pos) {
    return pos.key();
}

inline Value eval_raw(const Position& pos) {
    const Value v = worker.c6.evaluate(pos);
    ++worker.evalCount;
    assert((worker.evalCount & 7) || v == C6::Stack::from_scratch(pos));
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
    if (is_mate_win(v))
        return Value(std::min<int>(int(v) + ply, int(VALUE_MATE)));
    if (is_mate_loss(v))
        return Value(std::max<int>(int(v) - ply, -int(VALUE_MATE)));
    if (is_win(v))
        return Value(std::min<int>(int(v) + ply, int(VALUE_TB)));
    if (is_loss(v))
        return Value(std::max<int>(int(v) - ply, -int(VALUE_TB)));
    return v;
}

inline Value value_from_tt(Value v, int ply, int rule50) {
    if (v == VALUE_NONE)
        return VALUE_NONE;
    if (is_mate_win(v)) {
        if (VALUE_MATE - v > 100 - rule50)
            return VALUE_NONE;
        return Value(std::clamp(int(v) - ply, int(VALUE_MATE_IN_MAX_PLY), int(VALUE_MATE)));
    }
    if (is_mate_loss(v)) {
        if (VALUE_MATE + v > 100 - rule50)
            return VALUE_NONE;
        return Value(std::clamp(int(v) + ply, -int(VALUE_MATE), int(VALUE_MATED_IN_MAX_PLY)));
    }
    if (is_win(v))
        return Value(std::clamp(int(v) - ply, int(VALUE_TB_WIN_IN_MAX_PLY), int(VALUE_TB)));
    if (is_loss(v))
        return Value(std::clamp(int(v) + ply, -int(VALUE_TB), int(VALUE_TB_LOSS_IN_MAX_PLY)));
    return v;
}

inline void update_pv(Move* pv, Move move, const Move* childPv) {
    *pv++ = move;
    if (childPv)
        while (*childPv != MOVE_NONE)
            *pv++ = *childPv++;
    *pv = MOVE_NONE;
}

// How much likelier (in log odds x 1024) a late move is to matter than its depth, number and usual reduction already say: fitted to 2.9 million
// reduced searches of Cadenza 6, tested on positions it had not seen (research/c6_search_lab). Rows: expected-all and expected-cut nodes.
constexpr int LEARNED_LMR[2][15] = {
    {-544, 1286, 408, 168, 113, 716, 340, -2780, 475, -138, 38, -125, -110, -132, -5},
    {349, 526, 772, 100, 112, 549, 450, -2720, 488, 37, 194, -75, -96, -126, 433}};

inline Value draw_value(const Position& pos) {
    if (Search::Contempt == 0)
        return VALUE_DRAW;
    return pos.side_to_move() == worker.rootColor ? Value(-Search::Contempt)
                                                  : Value(Search::Contempt);
}

// ------------------------------------------------------ correction history

inline bool cont2_key(const Position& pos, const Stack* ss, Key& out) {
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
}


inline int scale_raw_eval(const Position& pos, Value raw) {
    const int mat    = int(pos.non_pawn_material()) + 100 * pos.count<PAWN>();
    const int scale  = 768 + mat / 34;  // ~0.75x empty board, ~0.80x endgame, ~1.00x startpos
    const int scaled = (int(raw) * scale) / 1024;
    return scaled * (200 - std::min(pos.rule50_count(), 100)) / 200;
}

Value corrected_eval(const Position& pos, Stack* ss, Value raw) {
    ss->corrDelta = 0;
    if (raw == VALUE_NONE || is_decisive(raw))
        return raw;

    const int dampened = scale_raw_eval(pos, raw);
    if (Fortress::is_proven_fortress(pos, raw))
        return Value(std::clamp(dampened / 16,
                                int(-VALUE_TB_WIN_IN_MAX_PLY + 1),
                                int(VALUE_TB_WIN_IN_MAX_PLY - 1)));

    const Color us = pos.side_to_move();
    int64_t sum = 0;
    sum += int64_t(TP::CwPawn) * worker.corrHistory.pawn[us][CorrectionHistory::index(pos.pawn_key())].v;
    sum += int64_t(TP::CwMinor) * worker.corrHistory.minor[us][CorrectionHistory::index(pos.minor_piece_key())].v;
    sum += int64_t(TP::CwMajor) * worker.corrHistory.major[us][CorrectionHistory::index(pos.major_piece_key())].v;
    sum += int64_t(TP::CwNonPawn) * worker.corrHistory.nonPawn[us][WHITE][CorrectionHistory::index(pos.non_pawn_key(WHITE))].v;
    sum += int64_t(TP::CwNonPawn) * worker.corrHistory.nonPawn[us][BLACK][CorrectionHistory::index(pos.non_pawn_key(BLACK))].v;
    Key ck = 0;
    if (cont2_key(pos, ss, ck))
        sum += int64_t(TP::CwCont) * worker.corrHistory.cont2[us][CorrectionHistory::index(ck)].v;
    const Stack* prev1 = ss - 1;
    if (prev1->currentMove != MOVE_NONE && prev1->currentMove != MOVE_NULL
        && prev1->movedPiece != NO_PIECE)
        sum += int64_t(TP::CwPrev) * worker.corrHistory.prevMove[us][prev1->movedPiece][to_sq(prev1->currentMove)].v;

    const int corr = std::clamp(int((sum * TP::CorrScale) / (48LL * 512LL * CORR_SCALE)), -400, 400);
    ss->corrDelta  = std::abs(corr);
    return Value(std::clamp(dampened + corr,
                            int(-VALUE_TB_WIN_IN_MAX_PLY + 1),
                            int(VALUE_TB_WIN_IN_MAX_PLY - 1)));
}

void update_correction(const Position& pos, const Stack* ss, Value raw, Value searched, int depth) {
    if (raw == VALUE_NONE || is_decisive(raw) || is_decisive(searched) || pos.rule50_count() >= 85)
        return;

    if (Fortress::is_proven_fortress(pos, raw))
        return;

    const Color us = pos.side_to_move();
    const int dampened = scale_raw_eval(pos, raw);
    const int diff     = int(searched) - dampened;
    worker.corrHistory.pawn[us][CorrectionHistory::index(pos.pawn_key())].update(diff, depth);
    worker.corrHistory.minor[us][CorrectionHistory::index(pos.minor_piece_key())].update(diff, depth);
    worker.corrHistory.major[us][CorrectionHistory::index(pos.major_piece_key())].update(diff, depth);
    worker.corrHistory.nonPawn[us][WHITE][CorrectionHistory::index(pos.non_pawn_key(WHITE))].update(diff, depth);
    worker.corrHistory.nonPawn[us][BLACK][CorrectionHistory::index(pos.non_pawn_key(BLACK))].update(diff, depth);
    Key ck = 0;
    if (cont2_key(pos, ss, ck))
        worker.corrHistory.cont2[us][CorrectionHistory::index(ck)].update(diff, depth);
    const Stack* prev1 = ss - 1;
    if (prev1->currentMove != MOVE_NONE && prev1->currentMove != MOVE_NULL
        && prev1->movedPiece != NO_PIECE)
        worker.corrHistory.prevMove[us][prev1->movedPiece][to_sq(prev1->currentMove)].update(diff, depth);
}

// ------------------------------------------------------ history updates

inline int hist_bonus(int d) { return std::min(TP::HbQuad * d * d + TP::HbLin * d - 60, int(TP::HbMax)); }
inline int hist_malus(int d) { return std::min(TP::HmQuad * d * d + TP::HmLin * d - 60, int(TP::HmMax)); }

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
    if (ss->ply < LOW_PLY_HISTORY_SIZE)
        worker.lowPlyHistory(ss->ply, move).update(bonus);
    worker.pawnHistory(pos.pawn_key(), moved, to).update(bonus);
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
    const int bonus = hist_bonus(depth);
    const int malus = -hist_malus(depth);

    if (!pos.capture_stage(bestMove)) {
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
    const uint64_t mask = (Time.maximum() && Time.maximum() < 150) ? 511ULL : 1023ULL;
    if ((worker.nodes & mask) == 0)
        check_time();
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
    if (TP::NextRep && alpha < draw_value(pos) && pos.upcoming_repetition(ss->ply)) {
        alpha = draw_value(pos);
        if (alpha >= beta)
            return alpha;
    }
    if (ss->ply >= MAX_PLY)
        return ss->inCheck ? (!has_legal_move(pos) ? mated_in(ss->ply) : draw_value(pos))
                           : eval_raw(pos);

    if (PvNode && worker.selDepth < ss->ply + 1)
        worker.selDepth = ss->ply + 1;

    const int ttDepth = DEPTH_QS;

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
            if (TP::SoftQs && !is_decisive(bestValue) && !is_decisive(beta))
                bestValue = Value(int(bestValue) - (int(bestValue) - int(beta)) * TP::SoftQs / 64);
            if (!ttHit)
                TT.save(tte, posKey, value_to_tt(bestValue, ss->ply), false, BOUND_LOWER,
                        DEPTH_NONE, MOVE_NONE, rawStaticEval, TT.generation());
            return bestValue;
        }

        if (bestValue > alpha)
            alpha = bestValue;

        futilityBase = bestValue + TP::QsFut;
    }

    const PieceToHistory* contHist[] = {(ss - 1)->continuationHistory,
                                        (ss - 2)->continuationHistory};
    MovePicker mp(pos, ttMove, &worker.mainHistory, &worker.captureHistory, contHist);

    Move bestMove = MOVE_NONE;
    Move move     = MOVE_NONE;

    while ((move = mp.next_move()) != MOVE_NONE) {
        assert(is_ok(move));
        if (!pos.legal(move))
            continue;
        TT.prefetch(pos.key_after(move));

        const bool givesCheck = pos.gives_check(move);

        if (bestValue > VALUE_MATED_IN_MAX_PLY && !ss->inCheck
            && pos.non_pawn_material(pos.side_to_move())) {

            if (!givesCheck && type_of(move) != PROMOTION) {
                const Value victimVal =
                    type_of(move) == CASTLING ? VALUE_ZERO
                                              : SEE_PIECE_VALUE[pos.captured_piece_type(move)];
                const Value futilityValue = futilityBase + victimVal;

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

        pos.do_move(move, st, givesCheck);
        worker.c6.push(pos);
        ++worker.nodes;

        maybe_check_time();

        const Value value = -qsearch<nodeType>(pos, ss + 1, -beta, -alpha, depth - 1);

        worker.c6.pop();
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
                            .update(hist_bonus(1));
                    break;
                }
                alpha = value;
            }
        }
    }

    if (ss->inCheck && bestValue == -VALUE_INFINITE)
        return mated_in(ss->ply);

    if (TP::SoftQs && bestValue > beta && !is_decisive(bestValue) && !is_decisive(beta))
        bestValue = Value(int(bestValue) - (int(bestValue) - int(beta)) * TP::SoftQs / 64);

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

    Value       alphaOriginal = alpha;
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

    Value minValue   = -VALUE_INFINITE;
    Value maxValue   = VALUE_INFINITE;
    bool  certBound  = false;

    if (!rootNode) {
        if (Stopped.load(std::memory_order_relaxed))
            return VALUE_ZERO;

        if (pos.is_draw(ss->ply))
            return draw_value(pos);
        if (TP::NextRep && alpha < draw_value(pos) && pos.upcoming_repetition(ss->ply)) {
            alpha = alphaOriginal = draw_value(pos);
            if (alpha >= beta)
                return alpha;
        }
        if (ss->ply <= 2 && SharedFortressCerts.any_active()) [[unlikely]] {
            Color certAttacker = WHITE;
            if (SharedFortressCerts.lookup(ss->ply, pos, certAttacker)) {
                const Value dv = draw_value(pos);
                certBound      = true;
                if (pos.side_to_move() == certAttacker) {
                    maxValue = std::min(maxValue, dv);
                    if (maxValue <= alpha)
                        return maxValue;
                    if (maxValue < beta)
                        beta = maxValue;
                } else {
                    minValue = std::max(minValue, dv);
                    if (minValue >= beta)
                        return minValue;
                    if (minValue > alpha)
                        alpha = minValue;
                }
            }
        }
        if (ss->ply >= MAX_PLY)
            return ss->inCheck ? (!has_legal_move(pos) ? mated_in(ss->ply) : draw_value(pos))
                               : eval_raw(pos);

        alpha = std::max(mated_in(ss->ply), alpha);
        beta  = std::min(mate_in(ss->ply + 1), beta);
        if (alpha >= beta)
            return alpha;
    }

    (ss + 1)->excludedMove = MOVE_NONE;
    (ss + 2)->cutoffCnt    = 0;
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

    if (!PvNode && !excludedMove && !certBound && ttHit && pos.rule50_count() < 90
        && ttData.depth() > depth - (ttValue <= beta) && ttValue != VALUE_NONE
        && (depth > TP::TtCutDepth || cutNode == (ttValue >= beta))
        && (ttData.bound() & (ttValue >= beta ? BOUND_LOWER : BOUND_UPPER))) {
        if (ttMove != MOVE_NONE && ttValue >= beta && pos.pseudo_legal(ttMove)
            && !pos.capture_stage(ttMove)) {
            const ThreatInfo thr = compute_threats(pos);
            update_quiet_stats(pos, ss, ttMove, thr, hist_bonus(depth));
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
                return std::clamp(tbVal, minValue, maxValue);
            }
            if (PvNode && bound == BOUND_LOWER && tbVal > minValue) {
                minValue = tbVal;
                if (minValue > alpha)
                    alpha = minValue;
            }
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
        if (cutNode) TT.prefetch(tt_key(pos) ^ Zobrist::SIDE);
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
        if ((ss - 1)->reduction >= 3 && evalSum < -TP::HsDeep)
            depth = std::min(depth + 1, MAX_PLY - 1);
        else if (!PvNode && depth >= 2 && (ss - 1)->reduction >= 1 && evalSum > TP::HsShallow)
            --depth;
    }

    // Static-eval difference feeds the opponent's prior quiet move history.
    if (!excludedMove && (ss - 1)->currentMove != MOVE_NONE && (ss - 1)->currentMove != MOVE_NULL
        && (ss - 1)->staticEval != VALUE_NONE && !pos.captured_piece()
        && type_of((ss - 1)->currentMove) != PROMOTION) {
        const int gain = -(int(ss->staticEval) + int((ss - 1)->staticEval)) + 30;
        worker.mainHistory(~us, (ss - 1)->currentMove, (ss - 1)->fromThr, (ss - 1)->toThr)
            .update(std::clamp(gain * TP::EvalHistMul, -800, 800));
    }

    // --- 3. Forward Pruning (Non-PV, not in check, not singular verification) ---
    if (!PvNode && !excludedMove && !certBound) {
        // 3a. Razoring
        if (depth <= 3 && eval < alpha - TP::RazorBase - TP::RazorQuad * depth * depth) {
            const Value qv = qsearch<NonPV>(pos, ss, alpha - 1, alpha, 0);
            if (Stopped.load(std::memory_order_relaxed))
                return VALUE_ZERO;
            if (qv < alpha)
                return qv;
        }

        // 3b. Reverse Futility Pruning (RFP) — fail-medium return
        const int rfpMargin = TP::RfpMargin * depth - TP::RfpImp * int(improving)
                            + (ss->corrDelta * TP::RfpCorrMul) / 64;
        if (!ss->ttPv && depth <= 8 && eval >= beta && !is_decisive(eval) && !is_loss(beta)
            && eval - rfpMargin >= beta)
            return Value((eval + beta) / 2);

        // 3c. Null Move Pruning (NMP)
        if (cutNode && (ss - 1)->currentMove != MOVE_NULL && eval >= beta
            && ss->staticEval >= beta - TP::NmpSeMul * depth + TP::NmpSeBase && pos.non_pawn_material(us)
            && ss->ply >= worker.nmpMinPly && !is_loss(beta)
        ) {

            const int R = (TP::NmpBase + 64 * depth) / 192 + std::min(int(eval - beta) / TP::NmpEvalDiv, 3);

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

                if (worker.nmpMinPly || depth < 16)
                    return nullValue;

                const int verifDepth = std::max(1, depth - R);
                worker.nmpMinPly     = ss->ply + std::max(1, 3 * verifDepth / 4);
                const Value v        = search<NonPV>(pos, ss, beta - 1, beta, verifDepth, false);
                worker.nmpMinPly = 0;

                if (Stopped.load(std::memory_order_relaxed))
                    return VALUE_ZERO;
                if (v >= beta)
                    return nullValue;
            }
        }

        // 3d. ProbCut
        const Value probCutBeta = Value(beta + TP::ProbcutMargin - TP::ProbcutImp * int(improving));
        if (depth >= 5 && std::abs(int(beta)) < VALUE_TB_WIN_IN_MAX_PLY - 500
            && !(ttHit && ttData.depth() >= depth - 3 && ttValue != VALUE_NONE
                 && ttValue < probCutBeta)) {

            const int  seeThreshold = std::max(0, int(probCutBeta - ss->staticEval));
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
                worker.c6.push(pos);
                ++worker.nodes;
                maybe_check_time();

                Value v = -qsearch<NonPV>(pos, ss + 1, -probCutBeta, -probCutBeta + 1, 0);
                if (v >= probCutBeta)
                    v = -search<NonPV>(pos, ss + 1, -probCutBeta, -probCutBeta + 1, depth - 4,
                                       !cutNode);

                worker.c6.pop();
                pos.undo_move(pcMove);

                if (Stopped.load(std::memory_order_relaxed))
                    return VALUE_ZERO;

                if (v >= probCutBeta) {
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
        nullptr,                       (ss - 4)->continuationHistory,
        nullptr,                       (ss - 6)->continuationHistory};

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
                  &worker.captureHistory, contHist, &worker.lowPlyHistory, ss->ply,
                  &threats, &threatsReady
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
        TT.prefetch(pos.key_after(move));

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
                      + (*contHist[5])(movedPiece, to) / 2
                      ;
        } else {
            capHist = worker.captureHistory(movedPiece, to, pos.captured_piece_type(move));
        }

        // --- 5. Smooth 1024-Scaled Late Move Reduction (separate quiet/noisy tables) ---
        int r1024 = LMR[int(capture)][std::min(depth, 63)][std::min(moveCount, 63)];
        r1024 -= int(PvNode) * TP::LmrPv;
        r1024 -= int(ss->ttPv) * TP::LmrTtPv;
        if (ss->ttPv && ttHit && ttValue != VALUE_NONE && ttValue <= alpha)
            r1024 += TP::LmrFail;
        r1024 += int(!improving) * TP::LmrNotImp;
        r1024 += int(!PvNode && cutNode) * (capture ? TP::LmrCutNoisy : TP::LmrCutQuiet);
        r1024 += int(!capture && ttCapture) * TP::LmrTtCap;
        r1024 -= int(givesCheck) * TP::LmrCheck;
        r1024 -= std::min((ss->corrDelta * TP::LmrCorrMul) / 16, 1024);
        if ((ss + 1)->cutoffCnt > 3)
            r1024 += TP::LmrCutoff;
        if (!capture) {
            if (fromThr && !toThr)
                r1024 -= 512;
            else if (!fromThr && toThr)
                r1024 += 512;
            r1024 -= std::clamp(quietHist * 1024 / TP::LmrHistDiv, -2560, 2560);
        } else {
            r1024 -= std::clamp(capHist * 1024 / 10000, -1536, 1536);
        }

        const int rPrune       = (r1024 >= 0) ? (r1024 / 1024) : -((-r1024) / 1024);
        const int newDepthBase = depth - 1;
        const int lmrDepth     = std::max(newDepthBase - std::max(0, rPrune), 0);
        int r                  = (r1024 >= 0) ? (r1024 / 1024) : -((-r1024) / 1024);

        // --- 6. Move-Loop Pruning (Non-root, non-losing) ---
        if (!rootNode && pos.non_pawn_material(us) && bestValue > VALUE_MATED_IN_MAX_PLY) {
            const int lmpLimit = (48 + TP::LmpMul * depth * depth) / (16 * (2 - int(improving)));
            moveCountPruning   = (moveCount >= lmpLimit);

            if (capture) {
                // Capture futility pruning at shallow lmrDepth (non-checking captures only).
                if (!ss->inCheck && !givesCheck && type_of(move) != PROMOTION && lmrDepth <= 6) {
                    const Value victimVal = SEE_PIECE_VALUE[pos.captured_piece_type(move)];
                    if (ss->staticEval + TP::CapFutBase + TP::CapFutMul * lmrDepth + victimVal
                        <= alpha)
                        continue;
                }

                // Capture-history-adjusted SEE pruning (capped depth & non-PV).
                if (!PvNode && depth <= 8
                    && !pos.see_ge(move, -TP::SeeNoisyMul * depth - capHist / 48))
                    continue;
            } else if (!givesCheck) {
                // History pruning.
                if (lmrDepth <= 5 && quietHist < -TP::HistPruneMul * depth)
                    continue;

                // Futility pruning.
                if (!ss->inCheck && lmrDepth <= 10
                    && ss->staticEval + TP::FutBase + TP::FutMul * lmrDepth <= alpha)
                    continue;

                // Quiet SEE pruning (capped depth & non-PV).
                if (!PvNode && lmrDepth <= 8
                    && !pos.see_ge(move, -TP::SeeQuietMul * lmrDepth * lmrDepth))
                    continue;
            }
        }

        // --- 7. Extensions (Singular, Double, Negative, Safe Checks, 7th-Rank Pawns) ---
        int extension        = 0;
        ss->doubleExtensions = (ss - 1)->doubleExtensions;

        if (ss->ply < worker.rootDepth * 2) {
            if (!rootNode && depth >= 5 && move == ttMove && !excludedMove && ttHit
                && std::abs(int(ttValue)) < VALUE_TB_WIN_IN_MAX_PLY - 500
                && (ttData.bound() & BOUND_LOWER)
                && ttData.depth() >= depth - 3) {

                const Value singularBeta = Value(
                    std::max(int(ttValue) - (TP::SeBetaMul * depth) / 16, -int(VALUE_MATE) + 2));
                const int   singularDepth = (depth - 1) / 2;

                ss->excludedMove = move;
                const Value sv =
                    search<NonPV>(pos, ss, singularBeta - 1, singularBeta, singularDepth, cutNode);
                ss->excludedMove = MOVE_NONE;

                if (Stopped.load(std::memory_order_relaxed))
                    return VALUE_ZERO;

                if (sv < singularBeta) {
                    extension = 1;
                    const int dblMargin = TP::SeDoubleMargin + std::abs(int(ttValue)) / 8;
                    if (!PvNode && sv < singularBeta - dblMargin && ss->doubleExtensions < 6) {
                        extension = 2;
                        ++ss->doubleExtensions;
                    }
                } else if (singularBeta >= beta) {
                    return singularBeta;
                } else if (ttValue >= beta) {
                    extension = -2;
                } else if (cutNode) {
                    extension = -1;
                }
            } else if ((givesCheck && depth >= 6 && pos.see_ge(move, 0))
                       || (pt == PAWN && relative_rank(us, to) == RANK_7 && pos.see_ge(move, 0))) {
                extension = 1;
            }
        }

        const int newDepth = std::clamp(newDepthBase + extension, 0, MAX_PLY - 1);

        ss->currentMove         = move;
        ss->movedPiece          = movedPiece;
        ss->fromThr             = fromThr;
        ss->toThr               = toThr;
        ss->continuationHistory = &worker.continuationHistory(movedPiece, to);

        if (TP::LmrLearn && !PvNode && depth >= 2 && moveCount > 1) {
            const int* w = LEARNED_LMR[cutNode];
            const int  g = ss->inCheck ? 0 : std::clamp(int(ss->staticEval) - int(alpha), -200, 200);
            int        e = w[g < 0 ? 1 : 2] * g / 100 + w[3] * std::min(int((ss + 1)->cutoffCnt), 6) + w[4] * improving + w[5] * givesCheck
                  + w[6] * fromThr + w[7] * toThr - w[0];
            if (!capture)
                e += (w[8] * worker.mainHistory(us, move, fromThr, toThr) + w[9] * worker.pawnHistory(pawnKey, movedPiece, to)
                      + w[10] * (*contHist[0])(movedPiece, to) + w[11] * (*contHist[1])(movedPiece, to)
                      + w[12] * (*contHist[3])(movedPiece, to) + w[13] * (*contHist[5])(movedPiece, to)) / 8192;
            else
                e += w[14] * capHist / 8192;
            r1024 -= std::clamp(e * TP::LmrLearn / 64, -1536, 1536);
            r = (r1024 >= 0) ? (r1024 / 1024) : -((-r1024) / 1024);
        }

        const uint64_t nodesBeforeMove = worker.nodes;
        pos.do_move(move, st, givesCheck);
        worker.c6.push(pos);
        ++worker.nodes;

        maybe_check_time();

        // --- 8. PVS + LMR + Hindsight Deeper/Shallower Re-Search ---
        Value value = VALUE_ZERO;

        if (depth >= 2 && moveCount > 1 + int(rootNode) && r > 0) {
            const int d   = std::clamp(newDepth - r, 1, newDepth);
            ss->reduction = newDepth - d;
            value         = -search<NonPV>(pos, ss + 1, -(alpha + 1), -alpha, d, true);
            ss->reduction = 0;

            if (value > alpha && d < newDepth) {
                const bool doDeeper =
                    value > (bestValue + TP::DeepBase + 2 * newDepth) && ss->ply < worker.rootDepth * 2;
                const bool doShallower = value < (bestValue + newDepth);
                const int  reDepth     =
                    std::clamp(newDepth + int(doDeeper) - int(doShallower), 1, MAX_PLY - 1);

                if (reDepth > d)
                    value = -search<NonPV>(pos, ss + 1, -(alpha + 1), -alpha, reDepth, !cutNode);

                if (!capture && !Stopped.load(std::memory_order_relaxed)
                    && (value <= alpha || value >= beta)) {
                    const int b = hist_bonus(newDepth) / 2;
                    update_continuation_histories(ss, movedPiece, to, value >= beta ? b : -b);
                }
            }
        } else if (!PvNode || moveCount > 1) {
            const int d = (depth >= 2 && moveCount > 1 + int(rootNode) && r < 0 && extension == 0
                           && ss->ply < worker.rootDepth * 2)
                            ? std::min(newDepth + 1, MAX_PLY - 1)
                            : newDepth;
            value = -search<NonPV>(pos, ss + 1, -(alpha + 1), -alpha, d, !cutNode);
        }

        if (PvNode && (moveCount == 1 || value > alpha)) {
            (ss + 1)->pv    = pv;
            (ss + 1)->pv[0] = MOVE_NONE;
            value           = -search<PV>(pos, ss + 1, -beta, -alpha, newDepth, false);
        }

        worker.c6.pop();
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

    if (TP::SoftMain && moveCount && bestValue > beta && !is_decisive(bestValue) && !is_decisive(beta))
        bestValue = Value(int(bestValue) - (int(bestValue) - int(beta)) * TP::SoftMain / (64 * (depth + 1)));

    // --- 9. Terminal & Statistics Updates ---
    if (moveCount == 0) {
        bestValue = excludedMove ? alpha : (ss->inCheck ? mated_in(ss->ply) : draw_value(pos));
    } else if (bestMove != MOVE_NONE) {
        const int statDepth =
            (bestValue >= beta
             && ((!ss->inCheck && ss->staticEval != VALUE_NONE && ss->staticEval <= alphaOriginal)
                 ))
                ? (depth + 1)
                : depth;
        const ThreatInfo& thrForStats = !pos.capture_stage(bestMove) ? ensure_threats() : threats;
        update_all_stats(pos, ss, bestMove, quietsSearched, quietCount, capturesSearched,
                         captureCount, thrForStats, statDepth);
    } else if (depth >= 3 && (ss - 1)->currentMove != MOVE_NONE
               && (ss - 1)->currentMove != MOVE_NULL && !pos.captured_piece()) {
        // Prior move led to an all-node fail-low: reward opponent's previous quiet move slightly.
        const Stack* prev1 = ss - 1;
        if (prev1->movedPiece != NO_PIECE) {
            update_continuation_histories(ss - 1, prev1->movedPiece, to_sq(prev1->currentMove),
                                          hist_bonus(depth) / 2);
        }
    }

    bool clampedToMin = false;
    if (bestValue < minValue) {
        bestValue    = minValue;
        clampedToMin = true;
    } else if (bestValue > maxValue) {
        bestValue = maxValue;
    }

    if (!(rootNode && worker.restrictedRoot) && !excludedMove && !certBound && !ss->inCheck
        && depth >= 1 && rawStaticEval != VALUE_NONE && ss->staticEval != VALUE_NONE
        && (bestMove == MOVE_NONE || !pos.capture_stage(bestMove))) {
        const bool informative =
            bestValue >= betaOriginal ? bestValue > ss->staticEval
                                      : (bestValue <= alphaOriginal ? bestValue < ss->staticEval
                                                                    : true);
        if (informative)
            update_correction(pos, ss, rawStaticEval, bestValue, depth);
    }

    if (!excludedMove && !certBound && !(rootNode && (worker.pvIdx || worker.restrictedRoot))) {
        const Bound bound = (clampedToMin || bestValue >= beta) ? BOUND_LOWER
                          : (PvNode && bestMove)                ? BOUND_EXACT
                                                                : BOUND_UPPER;
        TT.save(tte, posKey, value_to_tt(bestValue, ss->ply), ss->ttPv, bound, depth, bestMove,
                rawStaticEval, TT.generation());
    }

    assert(bestValue > -VALUE_INFINITE && bestValue < VALUE_INFINITE);
    return bestValue;
}

// ------------------------------------------------------ iterative deepening

std::string format_pv_line(const RootMove& rm, int depth, TimePoint elapsed, int pvIdx,
                           bool chess960) {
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
        ss << ' ' << UCI::move(m, chess960);
    return ss.str();
}

#ifndef FORGE_EMBED_SPSA
Worker* select_best_worker() {
    Worker* best = Workers[0].get();
    if (Workers.size() <= 1 || SharedFortressCerts.any_active())
        return best;

    best = nullptr;
    for (const auto& w : Workers) {
        if (w && w->completedDepth > 0 && !w->completedRootMoves.empty()) {
            best = w.get();
            break;
        }
    }
    if (!best)
        return Workers[0].get();

    Value minScore = VALUE_INFINITE;
    for (const auto& w : Workers) {
        if (w && w->completedDepth > 0 && !w->completedRootMoves.empty()) {
            const Value s = w->completedRootMoves[0].score;
            if (!is_decisive(s))
                minScore = std::min(minScore, s);
        }
    }
    if (minScore == VALUE_INFINITE)
        minScore = VALUE_ZERO;

    auto vote_for = [&](Move m) {
        int64_t v = 0;
        for (const auto& w : Workers) {
            if (!w || w->completedDepth <= 0 || w->completedRootMoves.empty())
                continue;
            const Value s = w->completedRootMoves[0].score;
            if (is_loss(s))
                continue;
            if (w->completedRootMoves[0].pv[0] == m) {
                const int64_t clamped = std::min<int64_t>(s, VALUE_TB_WIN_IN_MAX_PLY - 1);
                v += std::max<int64_t>(1, clamped - int64_t(minScore) + 14) * w->completedDepth;
            }
        }
        return v;
    };

    for (const auto& w : Workers) {
        Worker* cand = w.get();
        if (!cand || cand == best || cand->completedDepth <= 0 || cand->completedRootMoves.empty())
            continue;

        const Value bestScore = best->completedRootMoves[0].score;
        const Value candScore = cand->completedRootMoves[0].score;

        if (is_win(bestScore)) {
            if (candScore > bestScore && cand->completedDepth >= best->completedDepth)
                best = cand;
        } else if (is_win(candScore)) {
            if (cand->completedDepth >= best->completedDepth)
                best = cand;
        } else if (is_loss(bestScore)) {
            if (candScore > bestScore && cand->completedDepth >= best->completedDepth)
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

[[gnu::noinline, gnu::cold]] bool maybe_run_fortress_oracle(Position* pos, Value topScore,
                                                             const Value scoreHistory[3],
                                                             int scoreHistoryCount, int rootDepth) {
    if (is_decisive(topScore) || std::abs(int(topScore)) < 100 || rootDepth < 8)
        return false;
    if (SharedFortressCerts.allRootChildren.load(std::memory_order_acquire))
        return false;
    if (Time.maximum() && Time.maximum() - Time.elapsed() < 40)
        return false;
    if (Limits.nodes && Limits.nodes < 50000)
        return false;

    const auto already_checked = [](Key k) {
        for (int i = 0; i < worker.fortressCheckedCnt; ++i)
            if (worker.fortressChecked[i] == k)
                return true;
        return false;
    };
    const auto mark_checked = [](Key k) {
        if (worker.fortressCheckedCnt < 64)
            worker.fortressChecked[worker.fortressCheckedCnt++] = k;
    };

    const TimePoint        eff = Time.optimum() ? Time.optimum() : Time.maximum();
    FortressOracle::Budget budget{};
    if (eff == 0 || eff >= 400) {
        budget.maxStates = 12000;
        budget.maxEdges  = 240000;
        budget.maxRadius = 2;
    } else if (eff >= 100) {
        budget.maxStates = 6000;
        budget.maxEdges  = 120000;
        budget.maxRadius = 1;
    } else {
        budget.maxStates = 2048;
        budget.maxEdges  = 40000;
        budget.maxRadius = 1;
    }
    if (Time.maximum())
        budget.deadlineMs =
            Limits.startTime + std::max<TimePoint>(Time.elapsed() + 20, Time.maximum() - 30);

    const Color us       = pos->side_to_move();
    const Color attacker = (topScore > 0) ? us : ~us;
    const int   nPieces  = popcount(pos->pieces());
    const int   lockedP  = popcount(pos->pieces(WHITE, PAWN) & (pos->pieces(BLACK, PAWN) >> 8));
    bool        added    = false;

    // Trigger A: Root stagnation / endgame fortress check (cached once per root key).
    const bool rootEligible = (nPieces <= 10 || lockedP >= 4);
    if (rootEligible && !already_checked(pos->key())) {
        bool stagnant = false;
        if (scoreHistoryCount >= 3) {
            int mn = int(topScore), mx = int(topScore);
            for (int i = 0; i < 3; ++i) {
                mn = std::min(mn, int(scoreHistory[i]));
                mx = std::max(mx, int(scoreHistory[i]));
            }
            if (mx - mn <= 30 && (pos->rule50_count() >= 6 || rootDepth >= 11))
                stagnant = true;
        }
        // Also check low-piece / locked-wall endgames right at d10+ even when rule50 == 0 (studies!).
        if (!stagnant && rootDepth >= 10 && (nPieces <= 8 || lockedP >= 4))
            stagnant = true;

        if (stagnant) {
            mark_checked(pos->key());
            const auto res = FortressOracle::analyze(*pos, attacker, budget);
            if (res.verdict == FortressOracle::Verdict::ProvenFortress) {
                if (us == attacker) {
                    SharedFortressCerts.set_all_root(attacker);
                    added = true;
                } else if (res.safeCount > 0) {
                    StateInfo stTmp;
                    for (int i = 0; i < res.safeCount; ++i) {
                        const Move sm = res.safeMoves[i];
                        if (pos->pseudo_legal(sm) && pos->legal(sm)) {
                            pos->do_move(sm, stTmp);
                            if (SharedFortressCerts.add(pos->key(), pos->pieces(), attacker))
                                added = true;
                            pos->undo_move(sm);
                        }
                    }
                }
                if (added && !worker.silent) {
                    UCI::send("info string fortress proven (states=" + std::to_string(res.states)
                              + " edges=" + std::to_string(res.edges) + ")");
                }
            }
        }
    }

    // Trigger B: Dvoretsky 1-Ply Fortress-Trap Avoidance (Attacker to move, tempting simplification).
    if (!added && us == attacker && topScore >= 150 && !worker.rootMoves.empty()) {
        const Move bm = worker.rootMoves[0].pv[0];
        if (bm != MOVE_NONE && pos->pseudo_legal(bm) && pos->legal(bm)
            && (pos->capture(bm) || type_of(pos->moved_piece(bm)) == PAWN)) {
            StateInfo stTmp;
            pos->do_move(bm, stTmp);
            const Key      cKey    = pos->key();
            const Bitboard cOcc    = pos->pieces();
            const int      cPieces = popcount(cOcc);
            const int      cLocked = popcount(pos->pieces(WHITE, PAWN) & (pos->pieces(BLACK, PAWN) >> 8));
            if ((cPieces <= 9 || cLocked >= 4) && !already_checked(cKey)) {
                mark_checked(cKey);
                FortressOracle::Budget bChild = budget;
                bChild.maxRadius              = 1;
                const auto res                = FortressOracle::analyze(*pos, attacker, bChild);
                if (res.verdict == FortressOracle::Verdict::ProvenFortress
                    && SharedFortressCerts.add(cKey, cOcc, attacker)) {
                    added = true;
                    if (!worker.silent) {
                        UCI::send("info string fortress trap avoided ("
                                  + UCI::move(bm, pos->is_chess960())
                                  + ", states=" + std::to_string(res.states) + ")");
                    }
                }
            }
            pos->undo_move(bm);
        }
    }

    return added;
}

void iterative_deepening(Position* pos) {
#if defined(FORGE_TUNE) || defined(FORGE_EMBED_SPSA)
    QW = QuietWeights{TP::QMain, TP::QPawn, TP::QC1, TP::QC2, TP::QC4, TP::QC6, TP::QLow, TP::QEsc, TP::QInto};
#endif
    const bool isMain = (worker.threadIdx == 0);
    if (worker.rootMoves.empty()) {
        if (isMain && !worker.silent) {
            UCI::send("info depth 0 score "
                      + UCI::value(pos->checkers() ? -VALUE_MATE : VALUE_DRAW));
            wait_for_output_permission();
            UCI::send("bestmove 0000");
        }
        return;
    }

    worker.c6.reset(*pos);
    worker.rootColor = pos->side_to_move();
    worker.lowPlyHistory.clear();
    worker.fortressCheckedCnt = 0;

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
    Value          lastMateScore     = VALUE_NONE;
    int            mateStreak        = 0;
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

            if (worker.rootDepth >= 4
                && std::abs(int(worker.rootMoves[worker.pvIdx].previousScore))
                       < VALUE_TB_WIN_IN_MAX_PLY) {
                const Value prev = worker.rootMoves[worker.pvIdx].previousScore;
                delta            = Value(TP::AspDelta + std::abs(prev) / 64
                                         + (isMain ? 0 : (worker.threadIdx & 3) * 2));
                alpha            = std::max(Value(prev - delta), -VALUE_INFINITE);
                beta             = std::min(Value(prev + delta), VALUE_INFINITE);
            }

            int  failHighCount     = 0;
            bool failedLowThisIter = false;

            while (true) {
                const int adjustedDepth =
                    std::max(1, worker.rootDepth - std::min(failHighCount, 3));
                bestValue = search<Root>(*pos, ss, alpha, beta, adjustedDepth, false);

                std::stable_sort(worker.rootMoves.begin() + worker.pvIdx, worker.rootMoves.end());

                if (Stopped.load(std::memory_order_relaxed))
                    break;

                if (bestValue <= alpha) {
                    failedLowThisIter = true;
                    beta              = Value((alpha + beta) / 2);
                    alpha             = std::max(Value(bestValue - delta), -VALUE_INFINITE);
                    failHighCount     = 0;
                    if (delta > 500 || is_decisive(bestValue))
                        alpha = -VALUE_INFINITE;
                } else if (bestValue >= beta) {
                    beta = std::min(Value(bestValue + delta), VALUE_INFINITE);
                    if (!is_decisive(bestValue))
                        ++failHighCount;
                    if (delta > 500 || is_decisive(bestValue))
                        beta = VALUE_INFINITE;
                } else {
                    break;
                }

                delta = Value(delta + delta / 3);
            }

            std::stable_sort(worker.rootMoves.begin(), worker.rootMoves.begin() + worker.pvIdx + 1);

            if (Stopped.load(std::memory_order_relaxed) && multiPV == 1
                && !worker.completedRootMoves.empty() && !worker.rootMoves.empty()
                && worker.rootMoves[0].score > -VALUE_INFINITE
                && worker.rootMoves[0].pv[0] != worker.completedRootMoves[0].pv[0]) {
                const Move oldMove = worker.completedRootMoves[0].pv[0];
                const auto itOld =
                    std::find(worker.rootMoves.begin(), worker.rootMoves.end(), oldMove);
                const bool strictlyBetter =
                    worker.rootMoves[0].score > worker.completedRootMoves[0].score;
                const bool failLowRescue = failedLowThisIter && itOld != worker.rootMoves.end()
                                        && itOld->score > -VALUE_INFINITE
                                        && worker.rootMoves[0].score > itOld->score;
                if (strictlyBetter || failLowRescue)
                    worker.completedRootMoves[0] = worker.rootMoves[0];
            }
        }

        worker.atomicNodes.store(worker.nodes, std::memory_order_relaxed);

        if (!Stopped.load(std::memory_order_relaxed)) {
            worker.completedDepth     = worker.rootDepth;
            worker.completedRootMoves = worker.rootMoves;

            if (isMain && !worker.silent)
                for (int i = 0; i < multiPV; ++i)
                    UCI::send(format_pv_line(worker.rootMoves[i], worker.rootDepth, Time.elapsed(),
                                             i, pos->is_chess960()));
        }

        if (!isMain)
            continue;

        // Root-only Co-Inductive Fortress Oracle (J177): zero hot-path overhead, cached once/key.
        const bool alreadyAllRootFortress =
            SharedFortressCerts.allRootChildren.load(std::memory_order_acquire);
        bool justCertifiedFortress = false;
        if (multiPV == 1 && !Limits.mate && !Stopped.load(std::memory_order_relaxed)
            && !worker.rootMoves.empty()) {
            if (maybe_run_fortress_oracle(pos, worker.rootMoves[0].score, scoreHistory,
                                          scoreHistoryCount, worker.rootDepth)) {
                justCertifiedFortress = true;
                const Value dv        = draw_value(*pos);
                if (SharedFortressCerts.allRootChildren.load(std::memory_order_acquire)) {
                    for (RootMove& rm : worker.rootMoves)
                        rm.score = dv;
                } else {
                    StateInfo stTmp;
                    Color     dummyAtt = WHITE;
                    for (RootMove& rm : worker.rootMoves) {
                        const Move m = rm.pv[0];
                        if (m != MOVE_NONE && pos->pseudo_legal(m) && pos->legal(m)) {
                            pos->do_move(m, stTmp);
                            if (SharedFortressCerts.lookup(1, *pos, dummyAtt))
                                rm.score = dv;
                            pos->undo_move(m);
                        }
                    }
                }
            }
        }

        const Value topValue = worker.rootMoves[0].score;

        const Move prevBestMoveForMate = lastBestMove;
        if (worker.rootMoves[0].pv[0] != lastBestMove) {
            lastBestMove      = worker.rootMoves[0].pv[0];
            lastBestMoveDepth = worker.rootDepth;
        }

        if (Limits.mate && is_mate_win(topValue) && VALUE_MATE - topValue <= 2 * Limits.mate)
            break;

        if ((Time.optimum() || Time.maximum()) && !Stopped.load(std::memory_order_relaxed)
            && !Pondering.load(std::memory_order_relaxed)) {
            // Stop early once an Attacker root fortress has been certified and confirmed <= draw.
            if (alreadyAllRootFortress && topValue <= draw_value(*pos))
                break;
        }

        if (Time.optimum() && !Stopped.load(std::memory_order_relaxed)
            && !Pondering.load(std::memory_order_relaxed)) {
            // Instant exit on a single legal move (just enough depth to populate TT/eval).
            if (worker.rootMoves.size() == 1 && worker.rootDepth >= 4)
                break;

            // Stop early on confirmed forced winning mates (never resign early on depth 6-7 loss mirages!).
            if (!Limits.mate && multiPV == 1 && is_mate_win(topValue) && worker.rootDepth >= 6) {
                if (topValue == lastMateScore && worker.rootMoves[0].pv[0] == prevBestMoveForMate)
                    ++mateStreak;
                else {
                    lastMateScore = topValue;
                    mateStreak    = 1;
                }
                if (mateStreak >= 2)
                    break;
            } else {
                mateStreak    = 0;
                lastMateScore = VALUE_NONE;
            }
        }

        if (Time.optimum() && !Stopped.load(std::memory_order_relaxed)) {
            const TimePoint elapsed       = Time.elapsed();
            const TimePoint lastIteration = elapsed - iterationStartTime;
            TimePoint       target        = Time.optimum();

            if (AdaptiveTime && multiPV == 1) {
                const int stableFor = worker.rootDepth - lastBestMoveDepth;
                const double stabMin = double(TP::TmStabMin) / 100.0;
                const double stabMax = double(TP::TmStabMax) / 100.0;
                const double stabilityFactor =
                    stableFor == 0 ? stabMax
                  : stableFor == 1 ? (1.0 + (stabMax - 1.0) * 0.45)
                  : stableFor <= 3 ? 1.00
                  : stableFor <= 5 ? (1.0 - (1.0 - stabMin) * 0.55)
                                   : stabMin;

                double scoreFactor = 1.0;
                if (scoreHistoryCount) {
                    int scoreSum = 0;
                    for (int i = 0; i < scoreHistoryCount; ++i)
                        scoreSum += int(scoreHistory[i]);
                    const double rollingMean = double(scoreSum) / scoreHistoryCount;
                    const double scoreDrop   = rollingMean - int(topValue);
                    scoreFactor              = std::clamp(1.0 + scoreDrop / 100.0, 0.80, 1.50);
                }

                const uint64_t iterNodes = worker.nodes - iterationStartNodes;
                const double   effort =
                    iterNodes ? double(worker.rootMoves[0].effortNodes) / double(iterNodes) : 1.0;
                const double effortFactor =
                    std::clamp(double(TP::TmEffortBase) / 100.0
                                   - (double(TP::TmEffortMul) / 100.0) * effort,
                               0.72, 1.50);
                double shuffleFactor = 1.0;
                if (pos->rule50_count() >= 50 && stableFor >= 3 && scoreFactor <= 1.05)
                    shuffleFactor = 0.60;
                const double scaled =
                    double(Time.optimum()) * stabilityFactor * scoreFactor * effortFactor * shuffleFactor;
                const TimePoint lo =
                    std::min(Time.maximum(),
                             std::max<TimePoint>(1, Time.optimum() * TP::TmMinFloor / 100));
                target = std::clamp<TimePoint>(TimePoint(scaled), lo, Time.maximum());
            } else {
                double    scale     = 1.0;
                const int stableFor = worker.rootDepth - lastBestMoveDepth;
                if (stableFor >= 4)
                    scale *= 0.65;
                else if (stableFor == 0)
                    scale *= 1.35;
                if (previousBest != VALUE_NONE && topValue + 20 < previousBest)
                    scale *= 1.4;
                target = std::min<TimePoint>(TimePoint(double(Time.optimum()) * scale),
                                             Time.maximum());
            }

            const bool targetExpired = elapsed > target;
            const TimePoint predNext = elapsed + lastIteration * TP::TmNextPred / 100;
            const bool      nextTooLate =
                AdaptiveTime && multiPV == 1 && (predNext > target || predNext > Time.maximum());

            if ((targetExpired || nextTooLate) && (!justCertifiedFortress || elapsed >= Time.maximum())) {
                bool stopNow = false;
                {
                    std::lock_guard<std::mutex> lock(OutputMutex);
                    if (Pondering.load(std::memory_order_relaxed))
                        StopOnPonderHit.store(true, std::memory_order_relaxed);
                    else
                        stopNow = true;
                }
                if (stopNow)
                    break;
            }
        }

        if (!is_decisive(topValue)) {
            scoreHistory[scoreHistoryNext] = topValue;
            scoreHistoryNext               = (scoreHistoryNext + 1) % 3;
            scoreHistoryCount              = std::min(scoreHistoryCount + 1, 3);
        }
        previousBest = topValue;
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
                UCI::send(format_pv_line(*chosen, bestW->completedDepth, Time.elapsed(), 0,
                                         pos->is_chess960()));
        }
    }
#endif

    std::string bestLine = "bestmove " + UCI::move(chosen->pv[0], pos->is_chess960());
    if (Search::Ponder.load(std::memory_order_relaxed) && chosen->pv.size() > 1)
        bestLine += " ponder " + UCI::move(chosen->pv[1], pos->is_chess960());
    UCI::send(bestLine);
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
    SharedFortressCerts.clear();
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
    Time.init(Limits, pos.side_to_move(), pos.game_ply(), Search::MoveOverhead,
              TimeManager::Config{TP::TmMtg, TP::TmIncPct, TP::TmMaxMul, TP::TmRampBase});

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
    const int  nThreads   = std::clamp(Search::Threads, 1, 256);
    (void) restricted;
    (void) nThreads;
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
    SharedFortressCerts.clear();
    TT.new_search();
    Running.store(true, std::memory_order_release);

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
                const TimePoint    elapsed = std::max<TimePoint>(1, Time.elapsed());
                std::ostringstream ss;
                ss << "info depth 1 seldepth 1 multipv 1 score " << UCI::value(tb.value)
                   << " nodes 1 nps 1000 hashfull " << TT.hashfull() << " tbhits " << Syzygy::hits()
                   << " time " << elapsed << " pv " << UCI::move(tb.move, pos.is_chess960());
                UCI::send(ss.str());
                wait_for_output_permission();
                UCI::send("bestmove " + UCI::move(tb.move, pos.is_chess960()));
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
    (void) nThreads;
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

    SharedFortressCerts.clear();
    TT.new_search();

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
#else
    SharedFortressCerts.clear();
    TT.new_search();
#endif

    iterative_deepening(&pos);

    BenchResult res;
#ifndef FORGE_EMBED_SPSA
    Worker* chosenW =
        (nThreads > 1 && Search::MultiPV == 1) ? select_best_worker() : Workers[0].get();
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
    if (!worker.completedRootMoves.empty()) {
        res.bestMove = worker.completedRootMoves[0].pv[0];
        res.score    = worker.completedRootMoves[0].uciScore;
    } else if (!worker.rootMoves.empty()) {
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

bool     Search::running() { return Running.load(std::memory_order_acquire); }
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
        state.timeObj.init(state.limitsObj, pos.side_to_move(), pos.game_ply(), overheadMs,
                           TimeManager::Config{TP::TmMtg, TP::TmIncPct, TP::TmMaxMul,
                                               TP::TmRampBase});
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

        state.fortressCertsObj.clear();
        state.ttObj.new_search();
        iterative_deepening(&pos);

        MoveResult res;
        res.elapsedMs = std::max<TimePoint>(0, now_ms() - state.limitsObj.startTime);
        if (!w.completedRootMoves.empty()) {
            res.bestMove = w.completedRootMoves[0].pv[0];
            res.score    = w.completedRootMoves[0].uciScore;
        } else if (!w.rootMoves.empty()) {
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
#undef SharedFortressCerts
#undef LMR
#undef Stopped
#endif

}  // namespace boring
