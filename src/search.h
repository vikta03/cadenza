// FORGE v2 — clean single-thread chess engine (GPL-3.0-or-later).
// search.h — public search interface and configuration.

#ifndef BORING_SEARCH_H
#define BORING_SEARCH_H

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

#include "history.h"
#include "position.h"
#include "timeman.h"
#include "types.h"

namespace boring::Search {

struct Stack {
    Move*                 pv                  = nullptr;
    const PieceToHistory* continuationHistory = nullptr;
    int                   ply                 = 0;
    Move                  currentMove         = MOVE_NONE;
    Piece                 movedPiece          = NO_PIECE;
    Move                  excludedMove        = MOVE_NONE;
    Move                  killers[2]          = {MOVE_NONE, MOVE_NONE};
    Value                 staticEval          = VALUE_NONE;
    int                   moveCount           = 0;
    int                   cutoffCnt           = 0;
    bool                  inCheck             = false;
    bool                  ttPv                = false;
    bool                  fromThr             = false;
    bool                  toThr               = false;
    int                   doubleExtensions    = 0;
    int                   corrDelta           = 0;
    int                   reduction           = 0;
};

struct RootMove {
    explicit RootMove(Move m) : pv(1, m) {}

    bool operator==(Move m) const { return pv[0] == m; }
    bool operator<(const RootMove& o) const {
        return o.score != score ? o.score < score : o.previousScore < previousScore;
    }

    Value             score         = -VALUE_INFINITE;
    Value             previousScore = -VALUE_INFINITE;
    Value             uciScore      = -VALUE_INFINITE;
    int               selDepth      = 0;
    uint64_t          effortNodes   = 0;
    std::vector<Move> pv;
};

void init();
void clear();
void set_threads(int n);
void start(Position& pos, const LimitsType& limits);
void stop();
void wait();
void ponderhit();
bool running();

uint64_t nodes_searched();

// Synchronous helper for bench / self-tests (prints no UCI info lines).
struct BenchResult {
    Move     bestMove = MOVE_NONE;
    Value    score    = VALUE_NONE;
    int      depth    = 0;
    uint64_t nodes    = 0;
};
BenchResult search_sync(Position& pos, int maxDepth);

// UCI-configurable options.
extern int               Threads;
extern int               MoveOverhead;
extern int               MultiPV;
extern std::atomic<bool> Ponder;
extern bool              AdaptiveTime;
extern int               Contempt;

#ifdef FORGE_TUNE
void print_tune_options();
bool set_tune_param(const std::string& name, int value);
#endif

}  // namespace boring::Search

#endif  // BORING_SEARCH_H
