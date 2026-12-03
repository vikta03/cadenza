// FORGE v2 — clean single-thread chess engine (GPL-3.0-or-later).
// history.h — threat-aware butterfly history, pawn-structure history, capture
// history, continuation history, countermoves, and multi-table correction history.

#ifndef BORING_HISTORY_H
#define BORING_HISTORY_H

#include <algorithm>
#include <cstdlib>
#include <cstring>

#include "position.h"
#include "types.h"

namespace boring {

// Tiered enemy attack masks (squares attacked by enemy pieces of lesser value).
struct ThreatInfo {
    Bitboard byPawn  = 0;  // threatens N, B, R, Q
    Bitboard byMinor = 0;  // byPawn | enemy N, B (threatens R, Q)
    Bitboard byRook  = 0;  // byMinor | enemy R (threatens Q)

    Bitboard for_piece(PieceType pt) const {
        if (pt <= PAWN)
            return 0;
        if (pt <= BISHOP)
            return byPawn;
        if (pt == ROOK)
            return byMinor;
        if (pt == QUEEN)
            return byRook;
        return 0;
    }

    bool threatened(PieceType pt, Square sq) const { return bool(for_piece(pt) & sq); }
};

inline ThreatInfo compute_threats(const Position& pos) {
    ThreatInfo     t;
    const Color    them = ~pos.side_to_move();
    const Bitboard occ  = pos.pieces();

    t.byPawn  = pawn_attacks_bb(them, pos.pieces(them, PAWN));
    t.byMinor = t.byPawn;

    for (Bitboard b = pos.pieces(them, KNIGHT); b;)
        t.byMinor |= attacks_bb<KNIGHT>(pop_lsb(b));
    for (Bitboard b = pos.pieces(them, BISHOP); b;)
        t.byMinor |= attacks_bb<BISHOP>(pop_lsb(b), occ);

    t.byRook = t.byMinor;
    for (Bitboard b = pos.pieces(them, ROOK); b;)
        t.byRook |= attacks_bb<ROOK>(pop_lsb(b), occ);

    return t;
}

// Saturating gravity counter in [-D, +D].
template<int D>
struct StatsEntry {
    int16_t v = 0;

    operator int() const { return v; }
    void operator=(int x) { v = int16_t(x); }

    void update(int bonus) {
        bonus = std::clamp(bonus, -D, D);
        v += int16_t(bonus - v * std::abs(bonus) / D);
    }
};

constexpr int MAIN_HISTORY_LIMIT         = 8192;
constexpr int PAWN_HISTORY_LIMIT         = 8192;
constexpr int CAPTURE_HISTORY_LIMIT      = 12000;
constexpr int CONTINUATION_HISTORY_LIMIT = 24000;

// Quiet history indexed by (color, from_to, fromThreatened, toThreatened).
struct ButterflyHistory {
    StatsEntry<MAIN_HISTORY_LIMIT> table[COLOR_NB][int(SQUARE_NB) * int(SQUARE_NB)][2][2];

    StatsEntry<MAIN_HISTORY_LIMIT>& operator()(Color c, Move m, bool fromThr, bool toThr) {
        return table[c][from_to(m)][fromThr][toThr];
    }
    int operator()(Color c, Move m, bool fromThr, bool toThr) const {
        return table[c][from_to(m)][fromThr][toThr];
    }

    void clear() { std::memset(table, 0, sizeof(table)); }
};

// Pawn-structure quiet history: "in this pawn skeleton, how good is (piece -> to)?"
#ifdef S1C_MOD
constexpr int PAWN_HISTORY_SIZE = 512;
#else
constexpr int PAWN_HISTORY_SIZE = 256;
#endif
constexpr int PAWN_HISTORY_MASK = PAWN_HISTORY_SIZE - 1;

struct PawnHistory {
    StatsEntry<PAWN_HISTORY_LIMIT> table[PAWN_HISTORY_SIZE][PIECE_NB][SQUARE_NB];

    static size_t index(Key pawnKey) { return size_t((pawnKey ^ (pawnKey >> 32)) & PAWN_HISTORY_MASK); }

    StatsEntry<PAWN_HISTORY_LIMIT>& operator()(Key pawnKey, Piece pc, Square to) {
        return table[index(pawnKey)][pc][to];
    }
    int operator()(Key pawnKey, Piece pc, Square to) const {
        return table[index(pawnKey)][pc][to];
    }

    void clear() { std::memset(table, 0, sizeof(table)); }
};

struct CaptureHistory {
    StatsEntry<CAPTURE_HISTORY_LIMIT> table[PIECE_NB][SQUARE_NB][PIECE_TYPE_NB];

    StatsEntry<CAPTURE_HISTORY_LIMIT>& operator()(Piece pc, Square to, PieceType captured) {
        return table[pc][to][captured];
    }
    int operator()(Piece pc, Square to, PieceType captured) const {
        return table[pc][to][captured];
    }

    void clear() { std::memset(table, 0, sizeof(table)); }
};

struct PieceToHistory {
    StatsEntry<CONTINUATION_HISTORY_LIMIT> table[PIECE_NB][SQUARE_NB];

    StatsEntry<CONTINUATION_HISTORY_LIMIT>& operator()(Piece pc, Square to) {
        return table[pc][to];
    }
    int operator()(Piece pc, Square to) const { return table[pc][to]; }
};

struct ContinuationHistory {
    PieceToHistory table[PIECE_NB][SQUARE_NB];

    PieceToHistory& operator()(Piece pc, Square to) { return table[pc][to]; }
    void            clear() { std::memset(table, 0, sizeof(table)); }
};

struct CounterMoveHistory {
    Move table[PIECE_NB][SQUARE_NB] = {};

    Move& operator()(Piece pc, Square to) { return table[pc][to]; }
    Move  operator()(Piece pc, Square to) const { return table[pc][to]; }
    void  clear() { std::memset(table, 0, sizeof(table)); }
};

#ifdef S1C_MOD
constexpr int LOW_PLY_HIST_PLIES = 4;
struct LowPlyHistory {
    StatsEntry<MAIN_HISTORY_LIMIT> table[LOW_PLY_HIST_PLIES][int(SQUARE_NB) * int(SQUARE_NB)];

    StatsEntry<MAIN_HISTORY_LIMIT>& operator()(int ply, Move m) {
        return table[ply][from_to(m)];
    }
    int operator()(int ply, Move m) const { return table[ply][from_to(m)]; }
    void clear() { std::memset(table, 0, sizeof(table)); }
};
#endif

// Multi-table static-evaluation correction history (scaled by 256 internally).
constexpr int CORR_SIZE  = 1 << 14;
constexpr int CORR_MASK  = CORR_SIZE - 1;
constexpr int CORR_SCALE = 64;
constexpr int CORR_LIMIT = 400 * 64;

struct CorrectionEntry {
    int16_t v = 0;

    void update(int diff, int depth) {
        const int scaledTarget = std::clamp(diff * CORR_SCALE, -CORR_LIMIT, CORR_LIMIT);
        const int weight       = std::min(16, depth + 1);
        v = int16_t(std::clamp((int(v) * (128 - weight) + scaledTarget * weight) / 128, -CORR_LIMIT, CORR_LIMIT));
    }
};

struct CorrectionHistory {
    CorrectionEntry pawn[COLOR_NB][CORR_SIZE]{};
    CorrectionEntry minor[COLOR_NB][CORR_SIZE]{};
    CorrectionEntry nonPawn[COLOR_NB][COLOR_NB][CORR_SIZE]{};
    CorrectionEntry cont2[COLOR_NB][CORR_SIZE]{};
    CorrectionEntry prevMove[COLOR_NB][PIECE_NB][SQUARE_NB]{};
#ifdef S1B_CORRHIST
    CorrectionEntry major[COLOR_NB][CORR_SIZE]{};
#endif
#ifdef C4_CORRHIST_V3
    CorrectionEntry cont4[COLOR_NB][CORR_SIZE]{};
#endif

    static size_t index(Key k) { return size_t((k ^ (k >> 32)) & CORR_MASK); }

    void clear() {
        std::memset(pawn, 0, sizeof(pawn));
        std::memset(minor, 0, sizeof(minor));
        std::memset(nonPawn, 0, sizeof(nonPawn));
        std::memset(cont2, 0, sizeof(cont2));
        std::memset(prevMove, 0, sizeof(prevMove));
#ifdef S1B_CORRHIST
        std::memset(major, 0, sizeof(major));
#endif
#ifdef C4_CORRHIST_V3
        std::memset(cont4, 0, sizeof(cont4));
#endif
    }
};

inline int history_bonus(int depth) { return std::min(16 * depth * depth + 120 * depth - 60, 2200); }
inline int history_malus(int depth) { return std::min(22 * depth * depth + 180 * depth - 60, 2400); }

}  // namespace boring

#endif  // BORING_HISTORY_H
