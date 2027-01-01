// FORGE v2 — clean single-thread chess engine (GPL-3.0-or-later).
// movepick.h — staged move picker with threat-aware and pawn-structure histories.

#ifndef BORING_MOVEPICK_H
#define BORING_MOVEPICK_H

#include "history.h"
#include "movegen.h"
#include "position.h"
#include "types.h"

namespace boring {

// Weights of the quiet move score in sixteenths, threat terms in 64ths. Every search thread copies them from the tuned values when it starts.
struct QuietWeights { int main = 32, pawn = 16, c1 = 32, c2 = 16, c4 = 16, c6 = 8, low = 64, esc = 64, into = 64; };
#if defined(FORGE_TUNE) || defined(FORGE_EMBED_SPSA)
extern thread_local QuietWeights QW;
#endif

class MovePicker {
   public:
    // Full main search picker.
    MovePicker(const Position&         pos,
               Move                    ttMove,
               int                     depth,
               const ButterflyHistory* mainHistory,
               const PawnHistory*      pawnHistory,
               const CaptureHistory*   captureHistory,
               const PieceToHistory**  continuationHistory,
               const LowPlyHistory*    lowPlyHistory,
               int                     ply,
               ThreatInfo*             threats,
               bool*                   threatsReady
    );

    // Quiescence picker (captures + queen promotions, or evasions if in check).
    MovePicker(const Position&         pos,
               Move                    ttMove,
               const ButterflyHistory* mainHistory,
               const CaptureHistory*   captureHistory,
               const PieceToHistory**  continuationHistory);

    // ProbCut picker (only captures passing a SEE threshold).
    MovePicker(const Position&       pos,
               Move                  ttMove,
               int                   threshold,
               const CaptureHistory* captureHistory);

    Move next_move(bool skipQuiets = false);

   private:
    template<GenType>
    void score();

    ExtMove* begin() { return cur; }
    ExtMove* end() { return endMoves; }

    const Position&         pos;
    const ButterflyHistory* mainHistory;
    const PawnHistory*      pawnHistory         = nullptr;
    const CaptureHistory*   captureHistory;
    const PieceToHistory**  continuationHistory;
    const LowPlyHistory*    lowPlyHistory = nullptr;
    ThreatInfo*             threats       = nullptr;
    bool*                   threatsReady  = nullptr;

    Move ttMove;
    int  depth;
    int  ply       = 0;
    int  stage;
    int  threshold = 0;

    ExtMove* cur            = nullptr;
    ExtMove* endMoves       = nullptr;
    ExtMove* endBadCaptures = nullptr;
    ExtMove  moves[MAX_MOVES];
};

}  // namespace boring

#endif  // BORING_MOVEPICK_H
