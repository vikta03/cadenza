// FORGE v2 — clean single-thread chess engine (GPL-3.0-or-later).
// movepick.h — staged move picker with threat-aware and pawn-structure histories.

#ifndef BORING_MOVEPICK_H
#define BORING_MOVEPICK_H

#include "history.h"
#include "movegen.h"
#include "position.h"
#include "types.h"

namespace boring {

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
               const Move*             killers,
               Move                    countermove,
               ThreatInfo*             threats,
               bool*                   threatsReady
#ifdef S1C_MOD
               ,
               const LowPlyHistory*    lowPlyHistory = nullptr,
               int                     ply           = 0
#endif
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
    ThreatInfo*             threats      = nullptr;
    bool*                   threatsReady = nullptr;
#ifdef S1C_MOD
    const LowPlyHistory*    lowPlyHistory = nullptr;
    int                     ply           = 0;
#endif

    Move    ttMove;
    ExtMove refutations[3];
    int     depth;
    int     stage;
    int     threshold = 0;

    ExtMove* cur            = nullptr;
    ExtMove* endMoves       = nullptr;
    ExtMove* endBadCaptures = nullptr;
    ExtMove  moves[MAX_MOVES];
};

}  // namespace boring

#endif  // BORING_MOVEPICK_H
