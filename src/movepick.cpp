// FORGE v2 — clean single-thread chess engine (GPL-3.0-or-later).
// movepick.cpp — staged move generation and threat/history-guided ordering.

#include "movepick.h"

#include <algorithm>
#include <limits>

namespace boring {

#if defined(FORGE_TUNE) || defined(FORGE_EMBED_SPSA)
thread_local QuietWeights QW;
#else
#include FORGE_TUNE_HEADER
namespace Tuned {
#define C6_FIXED(Name, Value, Min, Max) [[maybe_unused]] constexpr int Name = Value;
FORGE_TUNE_PARAMS(C6_FIXED)
#undef C6_FIXED
}  // namespace Tuned
constexpr QuietWeights QW{Tuned::QMain, Tuned::QPawn, Tuned::QC1, Tuned::QC2, Tuned::QC4, Tuned::QC6, Tuned::QLow, Tuned::QEsc, Tuned::QInto};
#endif

namespace {

enum Stage {
    MAIN_TT,
    CAPTURE_INIT,
    GOOD_CAPTURE,
    QUIET_INIT,
    QUIET,
    BAD_CAPTURE,

    EVASION_TT,
    EVASION_INIT,
    EVASION,

    QSEARCH_TT,
    QCAPTURE_INIT,
    QCAPTURE,

    PROBCUT_TT,
    PROBCUT_INIT,
    PROBCUT
};

constexpr int GOOD_CAPTURE_BASE = -55;

void partial_insertion_sort(ExtMove* begin, ExtMove* end, int limit) {
    for (ExtMove *sortedEnd = begin, *p = begin + 1; p < end; ++p)
        if (p->value >= limit) {
            const ExtMove tmp = *p;
            *p                = *++sortedEnd;

            ExtMove* q = sortedEnd;
            for (; q != begin && *(q - 1) < tmp; --q)
                *q = *(q - 1);
            *q = tmp;
        }
}

}  // namespace

MovePicker::MovePicker(const Position&         p,
                       Move                    ttm,
                       int                     d,
                       const ButterflyHistory* mh,
                       const PawnHistory*      ph,
                       const CaptureHistory*   ch,
                       const PieceToHistory**  continuation,
                       const LowPlyHistory*    lph,
                       int                     pl,
                       ThreatInfo*             thr,
                       bool*                   thrReady
)
    : pos(p),
      mainHistory(mh),
      pawnHistory(ph),
      captureHistory(ch),
      continuationHistory(continuation),
      lowPlyHistory(lph),
      threats(thr),
      threatsReady(thrReady),
      ttMove(ttm),
      depth(d),
      ply(pl) {
    assert(d > 0);
    stage = (pos.checkers() ? EVASION_TT : MAIN_TT) + !(ttm && pos.pseudo_legal(ttm));
}

MovePicker::MovePicker(const Position&         p,
                       Move                    ttm,
                       const ButterflyHistory* mh,
                       const CaptureHistory*   ch,
                       const PieceToHistory**  continuation)
    : pos(p),
      mainHistory(mh),
      captureHistory(ch),
      continuationHistory(continuation),
      ttMove(ttm),
      depth(0) {
    stage = (pos.checkers() ? EVASION_TT : QSEARCH_TT) + !(ttm && pos.pseudo_legal(ttm));
}

MovePicker::MovePicker(const Position& p, Move ttm, int th, const CaptureHistory* ch)
    : pos(p),
      mainHistory(nullptr),
      captureHistory(ch),
      continuationHistory(nullptr),
      ttMove(ttm),
      depth(0),
      threshold(th) {
    assert(!pos.checkers());
    stage = PROBCUT_TT
          + !(ttm && pos.pseudo_legal(ttm) && pos.capture_stage(ttm)
              && pos.see_ge(ttm, threshold));
}

template<>
void MovePicker::score<CAPTURES>() {
    for (ExtMove& m : *this) {
        const Piece     moved    = pos.moved_piece(m);
        const PieceType captured = pos.captured_piece_type(m);
        const int       promo    = type_of(m) == PROMOTION
                                     ? SEE_PIECE_VALUE[promotion_type(m)] - SEE_PIECE_VALUE[PAWN]
                                     : 0;
        m.value = 7 * (SEE_PIECE_VALUE[captured] + promo)
                + (*captureHistory)(moved, to_sq(m), captured);
    }
}

template<>
void MovePicker::score<QUIETS>() {
    const Color us      = pos.side_to_move();
    const Key   pawnKey = pos.pawn_key();

    for (ExtMove& m : *this) {
        const Piece     moved   = pos.moved_piece(m);
        const PieceType pt      = type_of(moved);
        const Square    from    = from_sq(m);
        const Square    to      = to_sq(m);
        const bool      fromThr = threats->threatened(pt, from);
        const bool      toThr   = threats->threatened(pt, to);

        const QuietWeights& w = QW;
        int v = w.main * (*mainHistory)(us, m, fromThr, toThr) / 16;

        if (pawnHistory)
            v += w.pawn * (*pawnHistory)(pawnKey, moved, to) / 16;

        if (lowPlyHistory && ply < LOW_PLY_HISTORY_SIZE)
            v += w.low * (*lowPlyHistory)(ply, m) / 16 / (1 + ply);

        if (continuationHistory) {
            v += w.c1 * (*continuationHistory[0])(moved, to) / 16;
            v += w.c2 * (*continuationHistory[1])(moved, to) / 16;
            v += w.c4 * (*continuationHistory[3])(moved, to) / 16;
            v += w.c6 * (*continuationHistory[5])(moved, to) / 16;
        }

        // Strong chess prior: escaping a lesser-piece threat is urgent;
        // walking into one is usually bad (unless delivering a direct check).
        if (fromThr && !toThr)
            v += (pt == QUEEN ? 9000 : pt == ROOK ? 6000 : 3500) * w.esc / 64;
        else if (toThr && !fromThr && !(pos.check_squares(pt) & to))
            v -= (pt == QUEEN ? 9000 : pt == ROOK ? 6000 : 4000) * w.into / 64;

        m.value = v;
    }
}

template<>
void MovePicker::score<EVASIONS>() {
    const Color us = pos.side_to_move();

    for (ExtMove& m : *this) {
        if (pos.capture(m))
            m.value = (1 << 28) + SEE_PIECE_VALUE[pos.captured_piece_type(m)]
                    - int(type_of(pos.moved_piece(m)));
        else {
            m.value = (*mainHistory)(us, m, false, false);
            if (continuationHistory)
                m.value += (*continuationHistory[0])(pos.moved_piece(m), to_sq(m));
        }
    }
}

Move MovePicker::next_move(bool skipQuiets) {
    switch (stage) {

    case MAIN_TT:
    case EVASION_TT:
    case QSEARCH_TT:
    case PROBCUT_TT:
        ++stage;
        return ttMove;

    case CAPTURE_INIT:
    case QCAPTURE_INIT:
        cur = endBadCaptures = moves;
        endMoves             = generate<CAPTURES>(pos, cur);

        score<CAPTURES>();
        partial_insertion_sort(cur, endMoves, std::numeric_limits<int>::min());

        ++stage;
        return next_move(skipQuiets);

    case GOOD_CAPTURE:
        while (cur < endMoves) {
            const Move m = *cur++;
            if (m == ttMove)
                continue;

            const int capHist =
                (*captureHistory)(pos.moved_piece(m), to_sq(m), pos.captured_piece_type(m));
            if (pos.see_ge(m, GOOD_CAPTURE_BASE - capHist / 64))
                return m;

            *endBadCaptures++ = m;
        }

        ++stage;
        [[fallthrough]];

    case QUIET_INIT:
        if (!skipQuiets) {
            if (threatsReady && !*threatsReady) {
                *threats      = compute_threats(pos);
                *threatsReady = true;
            }
            cur      = endBadCaptures;
            endMoves = generate<QUIETS>(pos, cur);

            score<QUIETS>();
            partial_insertion_sort(cur, endMoves, -3000 * depth);
        }

        ++stage;
        [[fallthrough]];

    case QUIET:
        if (!skipQuiets)
            while (cur < endMoves) {
                const Move m = *cur++;
                if (m != ttMove)
                    return m;
            }

        cur      = moves;
        endMoves = endBadCaptures;

        ++stage;
        [[fallthrough]];

    case BAD_CAPTURE:
        while (cur < endMoves) {
            const Move m = *cur++;
            if (m != ttMove)
                return m;
        }
        return MOVE_NONE;

    case EVASION_INIT:
        cur      = moves;
        endMoves = generate<EVASIONS>(pos, cur);

        score<EVASIONS>();
        partial_insertion_sort(cur, endMoves, std::numeric_limits<int>::min());

        ++stage;
        [[fallthrough]];

    case EVASION:
    case QCAPTURE:
        while (cur < endMoves) {
            const Move m = *cur++;
            if (m != ttMove)
                return m;
        }
        return MOVE_NONE;

    case PROBCUT_INIT:
        cur      = moves;
        endMoves = generate<CAPTURES>(pos, cur);

        score<CAPTURES>();
        partial_insertion_sort(cur, endMoves, std::numeric_limits<int>::min());

        ++stage;
        [[fallthrough]];

    case PROBCUT:
        while (cur < endMoves) {
            const Move m = *cur++;
            if (m != ttMove && pos.see_ge(m, threshold))
                return m;
        }
        return MOVE_NONE;
    }

    assert(false);
    return MOVE_NONE;
}

}  // namespace boring
