// ============================================================================
// CADENZA 4.1 — Complete Standalone Single-File C++20 Lazy SMP Chess Engine
// ============================================================================
// Single-layer pairwise quantized NNUE (1280 L1, 32 king buckets, 16 output
// buckets, AVX-VNNI / AVX2 / scalar fallback, Finny-table incremental refresh)
// paired with Lazy SMP multi-threading (Threads 1..256), lock-free XOR-verified
// TT, best-thread voting, S1A/S1B CorrHist alpha-beta search, C4_TM_SAFE time
// management, M2 SPSA-tuned search parameters, and full Chess960 support.
//
// Author: Remmy Victor (GPL-3.0-or-later)
//
// Compile (recommended native / Haswell+AVX-VNNI):
//   g++ -std=c++20 -O3 -DNDEBUG -flto -march=native -pthread cadenza41.cpp -o cadenza
//
// Compile (portable x86-64 / ARM / Windows MinGW):
//   g++ -std=c++20 -O3 -DNDEBUG -pthread cadenza41.cpp -o cadenza
//
// Usage (auto-discovers cadenza40.fgn2 in the executable's directory, or pass --model):
//   ./cadenza --model /path/to/cadenza40.fgn2
//   ./cadenza --model /path/to/cadenza40.fgn2 bench 10 [threads]
//   ./cadenza --model /path/to/cadenza40.fgn2 selftest
// ============================================================================

#ifndef CADENZA_ID_NAME
#define CADENZA_ID_NAME "Cadenza 4.1"
#endif
#ifndef CADENZA_V2_TM
#define CADENZA_V2_TM 1
#endif
#ifndef C4_TM_SAFE
#define C4_TM_SAFE 1
#endif
#ifndef OPT_NNUE_FAST_INC
#define OPT_NNUE_FAST_INC 1
#endif
#ifndef OPT_ALIGNED_FT
#define OPT_ALIGNED_FT 1
#endif
#ifndef C4_FAST_SIMD
#define C4_FAST_SIMD 1
#endif
#if defined(__BMI2__) && !defined(OPT_PEXT)
#define OPT_PEXT 1
#endif
#ifndef S1A_BUGFIX
#define S1A_BUGFIX 1
#endif
#ifndef S1A_TUNE
#define S1A_TUNE 1
#endif
#ifndef S1B_CORRHIST
#define S1B_CORRHIST 1
#endif
#ifndef S1B_V2
#define S1B_V2 1
#endif
#ifndef CADENZA_L1
#define CADENZA_L1 1280
#endif
#ifndef CADENZA_KING_BUCKETS
#define CADENZA_KING_BUCKETS 32
#endif
#ifndef CADENZA_OUTPUT_BUCKETS
#define CADENZA_OUTPUT_BUCKETS 16
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cassert>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iosfwd>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>
#if defined(__linux__)
#include <sys/mman.h>
#endif
#if defined(_WIN32)
#include <malloc.h>
#endif
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <immintrin.h>
#include <xmmintrin.h>
#endif

// ============================================================================
// SECTION: types.h
// ============================================================================
// FORGE v2 — clean single-thread chess engine (GPL-3.0-or-later).
// Board/movegen primitives adapted from Boring/FORGE Wide192.
//
// types.h — core vocabulary: colors, pieces, squares, moves, values, and
// incremental move deltas for neural accumulators.

#ifndef BORING_TYPES_H
#define BORING_TYPES_H


namespace boring {

using Bitboard = uint64_t;
using Key      = uint64_t;

// Maximum legal moves in any chess position is 218; 256 leaves safe headroom.
constexpr int MAX_MOVES = 256;
constexpr int MAX_PLY   = 246;

// ------------------------------------------------------------------ colors

enum Color : int { WHITE, BLACK, COLOR_NB = 2 };

constexpr Color operator~(Color c) { return Color(int(c) ^ 1); }

// ------------------------------------------------------------------- pieces

enum PieceType : int {
    NO_PIECE_TYPE,
    PAWN,
    KNIGHT,
    BISHOP,
    ROOK,
    QUEEN,
    KING,
    ALL_PIECES    = 0,
    PIECE_TYPE_NB = 8
};

enum Piece : int {
    NO_PIECE,
    W_PAWN = PAWN,
    W_KNIGHT,
    W_BISHOP,
    W_ROOK,
    W_QUEEN,
    W_KING,
    B_PAWN = PAWN + 8,
    B_KNIGHT,
    B_BISHOP,
    B_ROOK,
    B_QUEEN,
    B_KING,
    PIECE_NB = 16
};

constexpr Piece     make_piece(Color c, PieceType pt) { return Piece((int(c) << 3) + int(pt)); }
constexpr PieceType type_of(Piece pc)                 { return PieceType(int(pc) & 7); }

constexpr Color color_of(Piece pc) {
    assert(pc != NO_PIECE);
    return Color(int(pc) >> 3);
}

// ------------------------------------------------------------------ squares

enum Square : int {
    SQ_A1, SQ_B1, SQ_C1, SQ_D1, SQ_E1, SQ_F1, SQ_G1, SQ_H1,
    SQ_A2, SQ_B2, SQ_C2, SQ_D2, SQ_E2, SQ_F2, SQ_G2, SQ_H2,
    SQ_A3, SQ_B3, SQ_C3, SQ_D3, SQ_E3, SQ_F3, SQ_G3, SQ_H3,
    SQ_A4, SQ_B4, SQ_C4, SQ_D4, SQ_E4, SQ_F4, SQ_G4, SQ_H4,
    SQ_A5, SQ_B5, SQ_C5, SQ_D5, SQ_E5, SQ_F5, SQ_G5, SQ_H5,
    SQ_A6, SQ_B6, SQ_C6, SQ_D6, SQ_E6, SQ_F6, SQ_G6, SQ_H6,
    SQ_A7, SQ_B7, SQ_C7, SQ_D7, SQ_E7, SQ_F7, SQ_G7, SQ_H7,
    SQ_A8, SQ_B8, SQ_C8, SQ_D8, SQ_E8, SQ_F8, SQ_G8, SQ_H8,
    SQ_NONE,

    SQUARE_ZERO = 0,
    SQUARE_NB   = 64
};

enum File : int { FILE_A, FILE_B, FILE_C, FILE_D, FILE_E, FILE_F, FILE_G, FILE_H, FILE_NB };
enum Rank : int { RANK_1, RANK_2, RANK_3, RANK_4, RANK_5, RANK_6, RANK_7, RANK_8, RANK_NB };

enum Direction : int {
    NORTH = 8,
    EAST  = 1,
    SOUTH = -NORTH,
    WEST  = -EAST,

    NORTH_EAST = NORTH + EAST,
    SOUTH_EAST = SOUTH + EAST,
    SOUTH_WEST = SOUTH + WEST,
    NORTH_WEST = NORTH + WEST
};

constexpr Square make_square(File f, Rank r) { return Square((int(r) << 3) + int(f)); }
constexpr File   file_of(Square s)           { return File(int(s) & 7); }
constexpr Rank   rank_of(Square s)           { return Rank(int(s) >> 3); }
constexpr bool   is_ok(Square s)             { return s >= SQ_A1 && s <= SQ_H8; }

constexpr Square flip_rank(Square s) { return Square(int(s) ^ SQ_A8); }
constexpr Square flip_file(Square s) { return Square(int(s) ^ SQ_H1); }

constexpr Square relative_square(Color c, Square s) { return Square(int(s) ^ (int(c) * 56)); }
constexpr Rank   relative_rank(Color c, Rank r)     { return Rank(int(r) ^ (int(c) * 7)); }
constexpr Rank   relative_rank(Color c, Square s)   { return relative_rank(c, rank_of(s)); }

constexpr Direction pawn_push(Color c) { return c == WHITE ? NORTH : SOUTH; }

#define ENABLE_INCR_OPERATORS_ON(T)                                            \
    inline T& operator++(T& d) { return d = T(int(d) + 1); }                   \
    inline T& operator--(T& d) { return d = T(int(d) - 1); }

ENABLE_INCR_OPERATORS_ON(PieceType)
ENABLE_INCR_OPERATORS_ON(Piece)
ENABLE_INCR_OPERATORS_ON(Square)
ENABLE_INCR_OPERATORS_ON(File)
ENABLE_INCR_OPERATORS_ON(Rank)

#undef ENABLE_INCR_OPERATORS_ON

constexpr Square operator+(Square s, Direction d) { return Square(int(s) + int(d)); }
constexpr Square operator-(Square s, Direction d) { return Square(int(s) - int(d)); }
inline Square&   operator+=(Square& s, Direction d) { return s = s + d; }
inline Square&   operator-=(Square& s, Direction d) { return s = s - d; }

constexpr Direction operator+(Direction a, Direction b) { return Direction(int(a) + int(b)); }
constexpr Direction operator*(int i, Direction d)       { return Direction(i * int(d)); }
constexpr Direction operator-(Direction d)              { return Direction(-int(d)); }

// --------------------------------------------------------- castling rights

enum CastlingRights : int {
    NO_CASTLING,
    WHITE_OO  = 1,
    WHITE_OOO = 2,
    BLACK_OO  = 4,
    BLACK_OOO = 8,

    KING_SIDE      = WHITE_OO | BLACK_OO,
    QUEEN_SIDE     = WHITE_OOO | BLACK_OOO,
    WHITE_CASTLING = WHITE_OO | WHITE_OOO,
    BLACK_CASTLING = BLACK_OO | BLACK_OOO,
    ANY_CASTLING   = WHITE_CASTLING | BLACK_CASTLING,

    CASTLING_RIGHTS_NB = 16
};

constexpr CastlingRights operator&(Color c, CastlingRights cr) {
    return CastlingRights((c == WHITE ? WHITE_CASTLING : BLACK_CASTLING) & cr);
}

// ------------------------------------------------------------------- values

using Value = int;

constexpr Value VALUE_ZERO     = 0;
constexpr Value VALUE_DRAW     = 0;
constexpr Value VALUE_NONE     = 32002;
constexpr Value VALUE_INFINITE = 32001;
constexpr Value VALUE_MATE     = 32000;

constexpr Value VALUE_MATE_IN_MAX_PLY  = VALUE_MATE - MAX_PLY;
constexpr Value VALUE_MATED_IN_MAX_PLY = -VALUE_MATE_IN_MAX_PLY;

constexpr Value mate_in(int ply)  { return VALUE_MATE - ply; }
constexpr Value mated_in(int ply) { return -VALUE_MATE + ply; }

constexpr bool is_win(Value v)      { return v >= VALUE_MATE_IN_MAX_PLY && v <= VALUE_MATE; }
constexpr bool is_loss(Value v)     { return v <= VALUE_MATED_IN_MAX_PLY && v >= -VALUE_MATE; }
constexpr bool is_decisive(Value v) { return is_win(v) || is_loss(v); }

// Material scalars for SEE, MVV-LVA, and non-pawn material checks.
constexpr Value SEE_PIECE_VALUE[PIECE_TYPE_NB] = {0, 100, 350, 370, 550, 1100, 0, 0};

// Game phase (0..24) used as Wide192's metadata input #1.
constexpr int PHASE_VALUE[PIECE_TYPE_NB] = {0, 0, 1, 1, 2, 4, 0, 0};

// -------------------------------------------------------------------- moves

enum MoveType : int {
    NORMAL     = 0,
    PROMOTION  = 1 << 14,
    EN_PASSANT = 2 << 14,
    CASTLING   = 3 << 14
};

enum Move : int {
    MOVE_NONE = 0,
    MOVE_NULL = 65  // b1b1: from == to, nonzero sentinel
};

constexpr Square   from_sq(Move m)  { return Square((int(m) >> 6) & 0x3F); }
constexpr Square   to_sq(Move m)    { return Square(int(m) & 0x3F); }
constexpr MoveType type_of(Move m)  { return MoveType(int(m) & (3 << 14)); }

constexpr PieceType promotion_type(Move m) { return PieceType(((int(m) >> 12) & 3) + KNIGHT); }
constexpr int       from_to(Move m)        { return int(m) & 0xFFF; }
constexpr bool      is_ok(Move m)          { return from_sq(m) != to_sq(m); }

constexpr Move make_move(Square from, Square to) {
    return Move((int(from) << 6) + int(to));
}

template<MoveType T>
constexpr Move make_move(Square from, Square to, PieceType pt = KNIGHT) {
    return Move(T + ((int(pt) - KNIGHT) << 12) + (int(from) << 6) + int(to));
}

// Incremental board changes recorded on each StateInfo for lazy NNUE updates.
// Every legal chess move removes at most 2 pieces and adds at most 2 pieces.
struct DirtyPieces {
    uint8_t remCount = 0;
    uint8_t addCount = 0;
    Piece   remPiece[2] = {NO_PIECE, NO_PIECE};
    Square  remSq[2]    = {SQ_NONE, SQ_NONE};
    Piece   addPiece[2] = {NO_PIECE, NO_PIECE};
    Square  addSq[2]    = {SQ_NONE, SQ_NONE};

    void clear() { remCount = addCount = 0; }
    void remove(Piece pc, Square sq) {
        assert(remCount < 2);
        remPiece[remCount] = pc;
        remSq[remCount]    = sq;
        ++remCount;
    }
    void add(Piece pc, Square sq) {
        assert(addCount < 2);
        addPiece[addCount] = pc;
        addSq[addCount]    = sq;
        ++addCount;
    }
};

}  // namespace boring

#endif  // BORING_TYPES_H

// ============================================================================
// SECTION: bitboard.h
// ============================================================================
// bitboard.h — 64-bit board sets, the precomputed geometry tables, and magic
// bitboard sliding attacks.
//
// Everything here is pure geometry: it depends only on square indices, never on
// a position. All tables are filled once by Bitboards::init().

#ifndef BORING_BITBOARD_H
#define BORING_BITBOARD_H

#if defined(OPT_PEXT) && defined(__BMI2__)
#endif


namespace boring {

namespace Bitboards {
void        init();
std::string pretty(Bitboard b);
}  // namespace Bitboards

constexpr Bitboard ALL_SQUARES  = ~Bitboard(0);
constexpr Bitboard DARK_SQUARES = 0xAA55AA55AA55AA55ULL;

constexpr Bitboard FILE_ABB = 0x0101010101010101ULL;
constexpr Bitboard FILE_BBB = FILE_ABB << 1;
constexpr Bitboard FILE_CBB = FILE_ABB << 2;
constexpr Bitboard FILE_DBB = FILE_ABB << 3;
constexpr Bitboard FILE_EBB = FILE_ABB << 4;
constexpr Bitboard FILE_FBB = FILE_ABB << 5;
constexpr Bitboard FILE_GBB = FILE_ABB << 6;
constexpr Bitboard FILE_HBB = FILE_ABB << 7;

constexpr Bitboard RANK_1BB = 0xFFULL;
constexpr Bitboard RANK_2BB = RANK_1BB << (8 * 1);
constexpr Bitboard RANK_3BB = RANK_1BB << (8 * 2);
constexpr Bitboard RANK_4BB = RANK_1BB << (8 * 3);
constexpr Bitboard RANK_5BB = RANK_1BB << (8 * 4);
constexpr Bitboard RANK_6BB = RANK_1BB << (8 * 5);
constexpr Bitboard RANK_7BB = RANK_1BB << (8 * 6);
constexpr Bitboard RANK_8BB = RANK_1BB << (8 * 7);

constexpr Bitboard QUEEN_SIDE_BB   = FILE_ABB | FILE_BBB | FILE_CBB | FILE_DBB;
constexpr Bitboard KING_SIDE_BB    = FILE_EBB | FILE_FBB | FILE_GBB | FILE_HBB;
constexpr Bitboard CENTER_FILES_BB = FILE_CBB | FILE_DBB | FILE_EBB | FILE_FBB;
constexpr Bitboard CENTER_BB       = (FILE_DBB | FILE_EBB) & (RANK_4BB | RANK_5BB);

// Chebyshev distance between squares, i.e. king moves.
extern uint8_t SQUARE_DISTANCE[SQUARE_NB][SQUARE_NB];

extern Bitboard BETWEEN_BB[SQUARE_NB][SQUARE_NB];   // strictly between, plus `to`
extern Bitboard LINE_BB[SQUARE_NB][SQUARE_NB];      // full line through both, if aligned
extern Bitboard PSEUDO_ATTACKS[PIECE_TYPE_NB][SQUARE_NB];
extern Bitboard PAWN_ATTACKS[COLOR_NB][SQUARE_NB];

// ---------------------------------------------------------------- accessors

constexpr Bitboard square_bb(Square s) {
    assert(is_ok(s));
    return Bitboard(1) << int(s);
}

constexpr Bitboard operator&(Bitboard b, Square s) { return b & square_bb(s); }
constexpr Bitboard operator|(Bitboard b, Square s) { return b | square_bb(s); }
constexpr Bitboard operator^(Bitboard b, Square s) { return b ^ square_bb(s); }
constexpr Bitboard& operator&=(Bitboard& b, Square s) { return b &= square_bb(s); }
constexpr Bitboard& operator|=(Bitboard& b, Square s) { return b |= square_bb(s); }
constexpr Bitboard& operator^=(Bitboard& b, Square s) { return b ^= square_bb(s); }

constexpr Bitboard operator&(Square s, Bitboard b) { return b & s; }
constexpr Bitboard operator|(Square s, Bitboard b) { return b | s; }
constexpr Bitboard operator^(Square s, Bitboard b) { return b ^ s; }

constexpr Bitboard operator|(Square s1, Square s2) { return square_bb(s1) | square_bb(s2); }

constexpr bool more_than_one(Bitboard b) { return b & (b - 1); }

constexpr Bitboard file_bb(File f)   { return FILE_ABB << int(f); }
constexpr Bitboard file_bb(Square s) { return file_bb(file_of(s)); }
constexpr Bitboard rank_bb(Rank r)   { return RANK_1BB << (8 * int(r)); }
constexpr Bitboard rank_bb(Square s) { return rank_bb(rank_of(s)); }

// The two files flanking f (one file at the board edge).
constexpr Bitboard adjacent_files_bb(File f) {
    return (f > FILE_A ? file_bb(File(int(f) - 1)) : 0)
         | (f < FILE_H ? file_bb(File(int(f) + 1)) : 0);
}
constexpr Bitboard adjacent_files_bb(Square s) { return adjacent_files_bb(file_of(s)); }

// Every rank strictly in front of r, from c's point of view.
constexpr Bitboard forward_ranks_bb(Color c, Rank r) {
    return c == WHITE ? ~RANK_1BB << (8 * int(r)) : ~RANK_8BB >> (8 * (7 - int(r)));
}
constexpr Bitboard forward_ranks_bb(Color c, Square s) { return forward_ranks_bb(c, rank_of(s)); }

// The squares in front of s on its own file.
constexpr Bitboard forward_file_bb(Color c, Square s) {
    return forward_ranks_bb(c, s) & file_bb(s);
}

// Squares a pawn on s could ever attack as it advances.
constexpr Bitboard pawn_attack_span(Color c, Square s) {
    return forward_ranks_bb(c, s) & adjacent_files_bb(s);
}

// A pawn on s is passed iff no enemy pawn stands in this mask.
constexpr Bitboard passed_pawn_span(Color c, Square s) {
    return forward_ranks_bb(c, s) & (adjacent_files_bb(s) | file_bb(s));
}

// True when the three squares are on a common rank, file or diagonal.
inline bool aligned(Square s1, Square s2, Square s3) { return LINE_BB[s1][s2] & s3; }

template<typename T = Square>
inline int distance(Square x, Square y);
template<>
inline int distance<File>(Square x, Square y) { return std::abs(int(file_of(x)) - int(file_of(y))); }
template<>
inline int distance<Rank>(Square x, Square y) { return std::abs(int(rank_of(x)) - int(rank_of(y))); }
template<>
inline int distance<Square>(Square x, Square y) { return SQUARE_DISTANCE[x][y]; }

inline int edge_distance(File f) { return std::min(int(f), int(FILE_H) - int(f)); }

// ------------------------------------------------------------------- shifts

// Shift a whole set one step in direction D, dropping anything that wraps.
template<Direction D>
constexpr Bitboard shift(Bitboard b) {
    return D == NORTH      ? b << 8
         : D == SOUTH      ? b >> 8
         : D == NORTH + NORTH ? b << 16
         : D == SOUTH + SOUTH ? b >> 16
         : D == EAST       ? (b & ~FILE_HBB) << 1
         : D == WEST       ? (b & ~FILE_ABB) >> 1
         : D == NORTH_EAST ? (b & ~FILE_HBB) << 9
         : D == NORTH_WEST ? (b & ~FILE_ABB) << 7
         : D == SOUTH_EAST ? (b & ~FILE_HBB) >> 7
         : D == SOUTH_WEST ? (b & ~FILE_ABB) >> 9
                           : 0;
}

// All squares attacked by the pawns in `b`.
template<Color C>
constexpr Bitboard pawn_attacks_bb(Bitboard b) {
    return C == WHITE ? shift<NORTH_WEST>(b) | shift<NORTH_EAST>(b)
                      : shift<SOUTH_WEST>(b) | shift<SOUTH_EAST>(b);
}

inline Bitboard pawn_attacks_bb(Color c, Bitboard b) {
    return c == WHITE ? pawn_attacks_bb<WHITE>(b) : pawn_attacks_bb<BLACK>(b);
}

inline Bitboard pawn_attacks_bb(Color c, Square s) {
    assert(is_ok(s));
    return PAWN_ATTACKS[c][s];
}

// Squares defended by two pawns of colour c.
template<Color C>
constexpr Bitboard pawn_double_attacks_bb(Bitboard b) {
    return C == WHITE ? shift<NORTH_WEST>(b) & shift<NORTH_EAST>(b)
                      : shift<SOUTH_WEST>(b) & shift<SOUTH_EAST>(b);
}

// ------------------------------------------------------------------- magics
//
// Fancy magic bitboards. For each square we keep the relevant-occupancy mask,
// a multiplier, and a pointer into one shared attack table. The multiply-shift
// maps the 2^n relevant occupancies onto a dense index.

struct Magic {
    Bitboard  mask;
#if !(defined(OPT_PEXT) && defined(__BMI2__))
    Bitboard  magic;
#endif
    Bitboard* attacks;
#if !(defined(OPT_PEXT) && defined(__BMI2__))
    unsigned  shift;
#endif

    unsigned index(Bitboard occupied) const {
#if defined(OPT_PEXT) && defined(__BMI2__)
        return unsigned(_pext_u64(occupied, mask));
#else
        return unsigned(((occupied & mask) * magic) >> shift);
#endif
    }

    Bitboard operator[](Bitboard occupied) const { return attacks[index(occupied)]; }
};

extern Magic ROOK_MAGICS[SQUARE_NB];
extern Magic BISHOP_MAGICS[SQUARE_NB];

template<PieceType Pt>
inline Bitboard attacks_bb(Square s, Bitboard occupied) {
    static_assert(Pt == BISHOP || Pt == ROOK, "attacks_bb<Pt>(s, occ) needs BISHOP or ROOK");
    assert(is_ok(s));
    return Pt == BISHOP ? BISHOP_MAGICS[s][occupied] : ROOK_MAGICS[s][occupied];
}

// Attacks of any piece type from s on a board with the given occupancy.
inline Bitboard attacks_bb(PieceType pt, Square s, Bitboard occupied) {
    assert(pt != PAWN && is_ok(s));
    switch (pt) {
    case BISHOP:
        return attacks_bb<BISHOP>(s, occupied);
    case ROOK:
        return attacks_bb<ROOK>(s, occupied);
    case QUEEN:
        return attacks_bb<BISHOP>(s, occupied) | attacks_bb<ROOK>(s, occupied);
    default:
        return PSEUDO_ATTACKS[pt][s];
    }
}

// Attacks of a leaper (knight, king) — occupancy is irrelevant.
template<PieceType Pt>
inline Bitboard attacks_bb(Square s) {
    static_assert(Pt == KNIGHT || Pt == KING, "attacks_bb<Pt>(s) needs KNIGHT or KING");
    assert(is_ok(s));
    return PSEUDO_ATTACKS[Pt][s];
}

// -------------------------------------------------------------- bit fiddling

inline int popcount(Bitboard b) { return std::popcount(b); }

inline Square lsb(Bitboard b) {
    assert(b);
    return Square(std::countr_zero(b));
}

inline Square msb(Bitboard b) {
    assert(b);
    return Square(63 ^ std::countl_zero(b));
}

inline Bitboard least_significant_square_bb(Bitboard b) {
    assert(b);
    return b & -b;
}

// Remove and return the least significant set square.
inline Square pop_lsb(Bitboard& b) {
    assert(b);
    const Square s = lsb(b);
    b &= b - 1;
    return s;
}

// The set square nearest to `c`'s own back rank.
inline Square frontmost_sq(Color c, Bitboard b) { return c == WHITE ? msb(b) : lsb(b); }

}  // namespace boring

#endif  // BORING_BITBOARD_H

// ============================================================================
// SECTION: position.h
// ============================================================================
// FORGE v2 — clean single-thread chess engine (GPL-3.0-or-later).
// position.h — board state, undo chain, attacks, SEE, and draw detection.

#ifndef BORING_POSITION_H
#define BORING_POSITION_H



namespace boring {

namespace Zobrist {
extern Key PSQ[PIECE_NB][SQUARE_NB];
extern Key EN_PASSANT[FILE_NB];
extern Key CASTLING[CASTLING_RIGHTS_NB];
extern Key SIDE;
}  // namespace Zobrist

extern const std::string StartFEN;

constexpr CastlingRights castling_right(Color us, bool kingSide) {
    return CastlingRights((us == WHITE ? WHITE_OO : BLACK_OO) << (kingSide ? 0 : 1));
}

constexpr Square castling_king_to(Color us, bool kingSide) {
    return relative_square(us, kingSide ? SQ_G1 : SQ_C1);
}
constexpr Square castling_rook_to(Color us, bool kingSide) {
    return relative_square(us, kingSide ? SQ_F1 : SQ_D1);
}

// Irreversible position state linked per ply. Dead classical eval fields
// (PSQ, materialKey) have been removed; DirtyPieces drives lazy NNUE updates.
struct StateInfo {
    // Carried forward and updated incrementally:
    Key    pawnKey;
    Key    minorPieceKey;
    Key    nonPawnKey[COLOR_NB];
    Value  nonPawnMaterial[COLOR_NB];
    int    castlingRights;
    int    rule50;
    int    pliesFromNull;
    Square epSquare;
    int    phase;  // 0..24, used by Wide192 meta input #1

    // Rebuilt on every move:
    Key         key;
    Key         repetitionKey;
    Bitboard    checkersBB;
    Bitboard    blockersForKing[COLOR_NB];
    Bitboard    pinners[COLOR_NB];
    Bitboard    checkSquares[PIECE_TYPE_NB];
    Piece       capturedPiece;
    int         repetition;
    DirtyPieces dirty;
    StateInfo*  previous;
};

class Position {
   public:
    static void init();

    Position()                           = default;
    Position(const Position&)            = delete;
    Position& operator=(const Position&) = delete;

    // Setup
    Position&   set(const std::string& fen, StateInfo* si, bool isChess960 = false);
    std::string fen() const;

    // Board queries
    Piece piece_on(Square s) const { return board[s]; }
    bool  empty(Square s) const { return board[s] == NO_PIECE; }

    Bitboard pieces(PieceType pt = ALL_PIECES) const { return byTypeBB[pt]; }
    template<typename... PieceTypes>
    Bitboard pieces(PieceType pt, PieceTypes... pts) const {
        return pieces(pt) | pieces(pts...);
    }
    Bitboard pieces(Color c) const { return byColorBB[c]; }
    template<typename... PieceTypes>
    Bitboard pieces(Color c, PieceTypes... pts) const {
        return pieces(c) & pieces(pts...);
    }

    template<PieceType Pt>
    int count(Color c) const {
        return pieceCount[make_piece(c, Pt)];
    }
    template<PieceType Pt>
    int count() const {
        return count<Pt>(WHITE) + count<Pt>(BLACK);
    }
    int count(Color c) const { return popcount(pieces(c)); }

    Square king_square(Color c) const { return lsb(pieces(c, KING)); }

    // Game state
    Color  side_to_move() const { return sideToMove; }
    int    game_ply() const { return gamePly; }
    int    rule50_count() const { return st->rule50; }
    Square ep_square() const { return st->epSquare; }
    Key    key() const { return st->key; }
    Key    repetition_key() const { return st->repetitionKey; }
    Key    key_after(Move m) const;
    Key    pawn_key() const { return st->pawnKey; }
    Key    minor_piece_key() const { return st->minorPieceKey; }
    Key    non_pawn_key(Color c) const { return st->nonPawnKey[c]; }
    Key    major_piece_key() const {
        return st->nonPawnKey[WHITE] ^ st->nonPawnKey[BLACK] ^ st->minorPieceKey;
    }
    int    phase() const { return st->phase; }
    Value  non_pawn_material(Color c) const { return st->nonPawnMaterial[c]; }
    Value  non_pawn_material() const {
        return st->nonPawnMaterial[WHITE] + st->nonPawnMaterial[BLACK];
    }
    const DirtyPieces& dirty_pieces() const { return st->dirty; }

    int    castling_rights(Color c) const {
        return st->castlingRights & (c == WHITE ? WHITE_CASTLING : BLACK_CASTLING);
    }
    bool   can_castle(CastlingRights cr) const { return st->castlingRights & cr; }
    bool   castling_impeded(CastlingRights cr) const { return pieces() & castlingPath[cr]; }
    Square castling_rook_square(CastlingRights cr) const { return castlingRookSquare[cr]; }
    bool   is_chess960() const { return chess960; }

    // Checks and pins
    Bitboard checkers() const { return st->checkersBB; }
    Bitboard blockers_for_king(Color c) const { return st->blockersForKing[c]; }
    Bitboard pinners(Color c) const { return st->pinners[c]; }
    Bitboard check_squares(PieceType pt) const { return st->checkSquares[pt]; }

    Bitboard attackers_to(Square s, Bitboard occupied) const;
    Bitboard attackers_to(Square s) const { return attackers_to(s, pieces()); }
    Bitboard slider_blockers(Bitboard sliders, Square s, Bitboard& pinners) const;

    // Move properties
    bool      legal(Move m) const;
    bool      pseudo_legal(Move m) const;
    bool      capture(Move m) const;
    bool      capture_stage(Move m) const;
    bool      gives_check(Move m) const;
    Piece     moved_piece(Move m) const { return board[from_sq(m)]; }
    PieceType captured_piece_type(Move m) const {
        return type_of(m) == EN_PASSANT ? PAWN : type_of(board[to_sq(m)]);
    }
    Piece captured_piece() const { return st->capturedPiece; }

    // Move execution
    void do_move(Move m, StateInfo& newSt);
    void do_move(Move m, StateInfo& newSt, bool givesCheck);
    void undo_move(Move m);
    void do_null_move(StateInfo& newSt);
    void undo_null_move();

    // Static exchange evaluation (handles normal, promotion, and en passant)
    bool see_ge(Move m, int threshold = 0) const;

    // Draws
    bool is_draw(int ply) const;
    bool has_repeated() const;

    // Deep copy of Position with an independent StateInfo history chain (for Lazy SMP helpers).
    void clone_into(Position& dst, std::vector<StateInfo>& storage) const;

    // Debugging / verification
    bool pos_is_ok() const;
    Key  compute_key() const;
    Key  compute_repetition_key() const;
    Key  compute_pawn_key() const;
    Key  compute_minor_piece_key() const;
    Key  compute_non_pawn_key(Color c) const;

   private:
    void set_castling_right(Color c, Square rfrom);
    void set_state() const;
    void set_check_info() const;
    void set_check_squares() const;

    void put_piece(Piece pc, Square s);
    void remove_piece(Square s);
    void move_piece(Square from, Square to);
    template<bool Do>
    void do_castling(Color us, Square from, Square& to, Square& rfrom, Square& rto);

    Piece      board[SQUARE_NB]                        = {};
    Bitboard   byTypeBB[PIECE_TYPE_NB]                 = {};
    Bitboard   byColorBB[COLOR_NB]                     = {};
    int        pieceCount[PIECE_NB]                    = {};
    int        castlingRightsMask[SQUARE_NB]           = {};
    Square     castlingRookSquare[CASTLING_RIGHTS_NB]  = {};
    Bitboard   castlingPath[CASTLING_RIGHTS_NB]        = {};
    bool       chess960                                = false;
    Color      sideToMove                              = WHITE;
    int        gamePly                                 = 0;
    StateInfo* st                                      = nullptr;
};

std::ostream& operator<<(std::ostream& os, const Position& pos);

inline bool Position::capture(Move m) const {
    assert(is_ok(m));
    return (!empty(to_sq(m)) && type_of(m) != CASTLING) || type_of(m) == EN_PASSANT;
}

inline bool Position::capture_stage(Move m) const {
    assert(is_ok(m));
    return capture(m) || (type_of(m) == PROMOTION && promotion_type(m) == QUEEN);
}

inline void Position::put_piece(Piece pc, Square s) {
    board[s] = pc;
    byTypeBB[ALL_PIECES] |= s;
    byTypeBB[type_of(pc)] |= s;
    byColorBB[color_of(pc)] |= s;
    pieceCount[pc]++;
}

inline void Position::remove_piece(Square s) {
    const Piece pc = board[s];
    byTypeBB[ALL_PIECES] ^= s;
    byTypeBB[type_of(pc)] ^= s;
    byColorBB[color_of(pc)] ^= s;
    board[s] = NO_PIECE;
    pieceCount[pc]--;
}

inline void Position::move_piece(Square from, Square to) {
    const Piece    pc     = board[from];
    const Bitboard fromTo = from | to;
    byTypeBB[ALL_PIECES] ^= fromTo;
    byTypeBB[type_of(pc)] ^= fromTo;
    byColorBB[color_of(pc)] ^= fromTo;
    board[from] = NO_PIECE;
    board[to]   = pc;
}

inline void Position::do_move(Move m, StateInfo& newSt) { do_move(m, newSt, gives_check(m)); }

}  // namespace boring

#endif  // BORING_POSITION_H

// ============================================================================
// SECTION: nnue_v2.h
// ============================================================================
// FORGE v2 — Phase 2 Modern NNUE architecture (GPL-3.0-or-later).
// nnue_v2.h — Horizontally mirrored 12-king-bucket NNUE with SCReLU / Pairwise,
// 8 material output buckets, lazy AccumStack, Finny tables, and AVX2 kernels.

#ifndef FORGE_NNUE_V2_H
#define FORGE_NNUE_V2_H

#if defined(__linux__)
#endif

#if defined(__AVX2__) || defined(__AVX512BW__)
#endif


namespace boring::NNUEv2 {

#ifndef CADENZA_KING_BUCKETS
#define CADENZA_KING_BUCKETS 12
#endif
#ifndef CADENZA_L1
#define CADENZA_L1 1024
#endif
#ifndef CADENZA_OUTPUT_BUCKETS
#define CADENZA_OUTPUT_BUCKETS 8
#endif

constexpr int NUM_KING_BUCKETS   = CADENZA_KING_BUCKETS;
constexpr int NUM_OUTPUT_BUCKETS = CADENZA_OUTPUT_BUCKETS;
constexpr int FEAT_PER_BUCKET    = 768;  // 2 colors * 6 piece types * 64 squares
constexpr int TOTAL_FEATURES     = NUM_KING_BUCKETS * FEAT_PER_BUCKET;

// Quantization constants:
// QA = 181 guarantees 181 * 181 = 32761 <= 32767 (int16 overflow impossible for
// SCReLU v*v and Pairwise a*b regardless of output weight magnitude!).
constexpr int QA         = 181;
constexpr int QB         = 64;
constexpr int EVAL_SCALE = 400;

#if CADENZA_KING_BUCKETS == 32
// 32-bucket full half-board map: every mirrored king square a1..d8 gets its own unique bucket!
constexpr int KING_BUCKET_32[32] = {
     0,  1,  2,  3,   // rank 1
     4,  5,  6,  7,   // rank 2
     8,  9, 10, 11,   // rank 3
    12, 13, 14, 15,   // rank 4
    16, 17, 18, 19,   // rank 5
    20, 21, 22, 23,   // rank 6
    24, 25, 26, 27,   // rank 7
    28, 29, 30, 31    // rank 8
};
#elif CADENZA_KING_BUCKETS == 16
// 16-bucket map (exact match to cuda_nnue_v3.cu KING_BUCKET_16 — finer ranks 3-6 endgame king specialization!)
constexpr int KING_BUCKET_32[32] = {
    0,  1,  2,  3,   // rank 1
    4,  5,  6,  7,   // rank 2
    8,  8,  9,  9,   // rank 3
    10, 10, 11, 11,  // rank 4
    12, 12, 13, 13,  // rank 5
    12, 12, 13, 13,  // rank 6
    14, 14, 15, 15,  // rank 7
    14, 14, 15, 15   // rank 8
};
#else
// 12-bucket map over mirrored king squares (file 0..3 = a..d, rank 0..7 = 1..8).
constexpr int KING_BUCKET_32[32] = {
    0,  1,  2,  3,   // rank 1: a1, b1, c1, d1 (mirrored h1, g1, f1, e1)
    4,  5,  6,  7,   // rank 2: a2, b2, c2, d2 (mirrored h2, g2, f2, e2)
    8,  8,  9,  9,   // rank 3
    8,  8,  9,  9,   // rank 4
    10, 10, 11, 11,  // rank 5
    10, 10, 11, 11,  // rank 6
    10, 10, 11, 11,  // rank 7
    10, 10, 11, 11   // rank 8
};
#endif

struct KingKey {
    uint8_t bucket;  // 0..11
    uint8_t mirror;  // 0 or 1 (1 if king file >= 4, so pieces flip via sq ^ 7)
    bool operator==(const KingKey& o) const { return bucket == o.bucket && mirror == o.mirror; }
    bool operator!=(const KingKey& o) const { return !(*this == o); }
};

inline KingKey king_key(Square k, Color v) {
    const int ksq    = (v == WHITE) ? int(k) : (int(k) ^ 56);
    const int mirror = (ksq & 4) ? 1 : 0;
    const int mksq   = mirror ? (ksq ^ 7) : ksq;
    const int rank   = mksq >> 3;
    const int file   = mksq & 3;
    return KingKey{uint8_t(KING_BUCKET_32[rank * 4 + file]), uint8_t(mirror)};
}

inline int feature_index(Piece pc, Square sq, Color v, KingKey kk) {
    const int relColor = (color_of(pc) == v) ? 0 : 1;
    const int pt       = int(type_of(pc)) - 1;  // 0=P..5=K
    const int relSq    = ((v == WHITE) ? int(sq) : (int(sq) ^ 56)) ^ (kk.mirror ? 7 : 0);
    return int(kk.bucket) * FEAT_PER_BUCKET + (relColor * 6 + pt) * 64 + relSq;
}

inline int output_bucket(const Position& pos) {
    const int pc = popcount(pos.pieces());
    constexpr int DIV = (NUM_OUTPUT_BUCKETS == 16) ? 2 : 4;
    return std::clamp((pc - 2) / DIV, 0, NUM_OUTPUT_BUCKETS - 1);
}

// ------------------------------------------------------------ Weights

#ifdef OPT_ALIGNED_FT
template<typename T, size_t Align>
struct AlignedAllocator {
    using value_type = T;
    template<typename U>
    struct rebind {
        using other = AlignedAllocator<U, Align>;
    };
    AlignedAllocator() noexcept = default;
    template<typename U>
    AlignedAllocator(const AlignedAllocator<U, Align>&) noexcept {}
    T* allocate(size_t n) {
        const size_t bytes = n * sizeof(T);
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        if (bytes >= (2ULL << 20)) {
            const size_t allocBytes = (bytes + (2ULL << 20) - 1) & ~((2ULL << 20) - 1);
            void* p = std::aligned_alloc(2ULL << 20, allocBytes);
            if (p) {
                madvise(p, allocBytes, MADV_HUGEPAGE);
                return static_cast<T*>(p);
            }
        }
#endif
        return static_cast<T*>(::operator new(bytes, std::align_val_t(Align)));
    }
    void deallocate(T* p, size_t n) noexcept {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        if (n * sizeof(T) >= (2ULL << 20)) {
            std::free(p);
            return;
        }
#endif
        ::operator delete(p, std::align_val_t(Align));
    }
    template<typename U>
    bool operator==(const AlignedAllocator<U, Align>&) const noexcept { return true; }
    template<typename U>
    bool operator!=(const AlignedAllocator<U, Align>&) const noexcept { return false; }
};
#endif

template<int L1, bool PAIRWISE>
struct Weights {
    static constexpr int OUT_DIM     = PAIRWISE ? L1 : (2 * L1);
    static constexpr int DEEP_L2     = 16;
    static constexpr int DEEP_L3     = 32;
    static constexpr int DEEP_CHUNKS = L1 / 4;
    static_assert(L1 % 32 == 0, "L1 must be a multiple of 32 for AVX2");
    static_assert(!PAIRWISE || (L1 % 64 == 0), "Pairwise L1 must be a multiple of 64");

    // Feature transformer: [TOTAL_FEATURES][L1] int16_t
#ifdef OPT_ALIGNED_FT
    std::vector<int16_t, AlignedAllocator<int16_t, 64>> ftWeight;  // TOTAL_FEATURES * L1
#else
    alignas(64) std::vector<int16_t> ftWeight;  // TOTAL_FEATURES * L1
#endif
    alignas(64) int16_t              ftBias[L1]{};

    // Shallow FGN2 output layer per material bucket: [OB][OUT_DIM] int16_t
    alignas(64) int16_t outWeight[NUM_OUTPUT_BUCKETS][OUT_DIM]{};
    int32_t             outBias[NUM_OUTPUT_BUCKETS]{};

    // Optional FGN2 ver=2 direct PSQT linear bypass: [TOTAL_FEATURES][NUM_OUTPUT_BUCKETS] int32_t
    bool                hasPsqt = false;
#ifdef OPT_ALIGNED_FT
    std::vector<int32_t, AlignedAllocator<int32_t, 64>> psqtWeight;  // TOTAL_FEATURES * OB
#else
    alignas(64) std::vector<int32_t> psqtWeight;  // TOTAL_FEATURES * OB
#endif

    // Deep FGN3 head per material bucket: L1 -> 16 -> 32 -> 1
    // deepVer == 1: 2*h2[15] residual skip (legacy)
    // deepVer == 2: exact int16 linear skip outWeight[b][L1] (zero int8 skip quantization error, all 16 L2 non-linear!)
    bool                isDeep  = false;
    uint32_t            deepVer = 0;
    alignas(64) int8_t  l2Weight[NUM_OUTPUT_BUCKETS][DEEP_CHUNKS][DEEP_L2 * 4]{};
    alignas(64) int32_t l2Bias[NUM_OUTPUT_BUCKETS][DEEP_L2]{};
    alignas(64) int8_t  l3WeightT[NUM_OUTPUT_BUCKETS][DEEP_L2 / 4][DEEP_L3 * 4]{};
    alignas(64) int32_t l3Bias[NUM_OUTPUT_BUCKETS][DEEP_L3]{};
    alignas(64) int16_t deepOutWeight[NUM_OUTPUT_BUCKETS][DEEP_L3]{};
    int32_t             deepOutBias[NUM_OUTPUT_BUCKETS]{};

    int evalScale = EVAL_SCALE;

    Weights() : ftWeight(size_t(TOTAL_FEATURES) * L1, 0), psqtWeight(size_t(TOTAL_FEATURES) * NUM_OUTPUT_BUCKETS, 0) {}

    size_t byte_size(uint32_t ver = 1) const {
        return ftWeight.size() * sizeof(int16_t) + sizeof(ftBias) + sizeof(outWeight)
             + sizeof(outBias) + (ver >= 2 ? psqtWeight.size() * sizeof(int32_t) : 0);
    }

    size_t deep_byte_size(uint32_t ver = 1) const {
        return ftWeight.size() * sizeof(int16_t) + sizeof(ftBias) + sizeof(l2Weight)
             + sizeof(l2Bias) + sizeof(l3WeightT) + sizeof(l3Bias) + sizeof(deepOutWeight)
             + sizeof(deepOutBias) + (ver >= 2 ? sizeof(outWeight) : 0);
    }

    bool load_fgn2(const std::string& path, std::string& error) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) {
            error = "cannot open model file: " + path;
            return false;
        }
        const auto fileSize = f.tellg();
        if (fileSize < 36) {
            error = "model file too small";
            return false;
        }
        f.seekg(0);
        uint8_t magic[8];
        if (!f.read(reinterpret_cast<char*>(magic), 8)) {
            error = "failed to read model magic";
            return false;
        }
        static constexpr uint8_t MAGIC_FGN2[8] = {'F', 'G', 'N', '2', 'P', 'W', '0', 0};
        static constexpr uint8_t MAGIC_FGN3[8] = {'F', 'G', 'N', '3', 'D', 'H', '0', 0};

        auto read_u32 = [](const uint8_t* p, size_t off) {
            return uint32_t(p[off]) | (uint32_t(p[off + 1]) << 8)
                 | (uint32_t(p[off + 2]) << 16) | (uint32_t(p[off + 3]) << 24);
        };

        if (std::memcmp(magic, MAGIC_FGN3, 8) == 0) {
            uint8_t rest[28];
            if (!f.read(reinterpret_cast<char*>(rest), 28)) {
                error = "failed to read FGN3 header";
                return false;
            }
            const uint32_t ver    = read_u32(rest, 0);
            const uint32_t l1     = read_u32(rest, 4);
            const uint32_t l2     = read_u32(rest, 8);
            const uint32_t l3     = read_u32(rest, 12);
            const uint32_t kb     = read_u32(rest, 16);
            const uint32_t ob     = read_u32(rest, 20);
            const uint32_t eScale = read_u32(rest, 24);
            if ((ver != 1 && ver != 2) || l1 != uint32_t(L1) || l2 != uint32_t(DEEP_L2)
                || l3 != uint32_t(DEEP_L3) || kb != uint32_t(NUM_KING_BUCKETS)
                || ob != uint32_t(NUM_OUTPUT_BUCKETS) || eScale == 0 || eScale > 4000) {
                error = "incompatible FGN3 header dimensions";
                return false;
            }
            const size_t expectedSize = 36 + deep_byte_size(ver);
            if (fileSize != std::streamoff(expectedSize)) {
                error = "unexpected FGN3 file size (expected " + std::to_string(expectedSize)
                      + ", got " + std::to_string(static_cast<long long>(fileSize)) + ")";
                return false;
            }
            if (!f.read(reinterpret_cast<char*>(ftWeight.data()),
                        std::streamsize(ftWeight.size() * sizeof(int16_t)))
                || !f.read(reinterpret_cast<char*>(ftBias), sizeof(ftBias))
                || !f.read(reinterpret_cast<char*>(l2Weight), sizeof(l2Weight))
                || !f.read(reinterpret_cast<char*>(l2Bias), sizeof(l2Bias))
                || !f.read(reinterpret_cast<char*>(l3WeightT), sizeof(l3WeightT))
                || !f.read(reinterpret_cast<char*>(l3Bias), sizeof(l3Bias))
                || !f.read(reinterpret_cast<char*>(deepOutWeight), sizeof(deepOutWeight))
                || !f.read(reinterpret_cast<char*>(deepOutBias), sizeof(deepOutBias))
                || (ver >= 2 && !f.read(reinterpret_cast<char*>(outWeight), sizeof(outWeight)))) {
                error = "incomplete FGN3 payload read";
                return false;
            }
            isDeep    = true;
            deepVer   = ver;
            evalScale = int(eScale);
            error.clear();
            return true;
        }

        if (std::memcmp(magic, MAGIC_FGN2, 8) != 0) {
            error = "invalid FGN2/FGN3 magic header";
            return false;
        }
        uint8_t rest[24];
        if (!f.read(reinterpret_cast<char*>(rest), 24)) {
            error = "failed to read FGN2 header";
            return false;
        }
        const uint32_t ver    = read_u32(rest, 0);
        const uint32_t l1     = read_u32(rest, 4);
        const uint32_t pw     = read_u32(rest, 8);
        const uint32_t kb     = read_u32(rest, 12);
        const uint32_t ob     = read_u32(rest, 16);
        const uint32_t eScale = read_u32(rest, 20);
        if ((ver != 1 && ver != 2) || l1 != uint32_t(L1) || pw != uint32_t(PAIRWISE ? 1 : 0)
            || kb != uint32_t(NUM_KING_BUCKETS) || ob != uint32_t(NUM_OUTPUT_BUCKETS)
            || eScale == 0 || eScale > 4000) {
            error = "incompatible FGN2 header dimensions";
            return false;
        }
        const size_t expectedSize = 32 + byte_size(ver);
        if (fileSize != std::streamoff(expectedSize)) {
            error = "unexpected FGN2 file size (expected " + std::to_string(expectedSize)
                  + ", got " + std::to_string(static_cast<long long>(fileSize)) + ")";
            return false;
        }
        if (!f.read(reinterpret_cast<char*>(ftWeight.data()),
                    std::streamsize(ftWeight.size() * sizeof(int16_t)))
            || !f.read(reinterpret_cast<char*>(ftBias), sizeof(ftBias))
            || !f.read(reinterpret_cast<char*>(outWeight), sizeof(outWeight))
            || !f.read(reinterpret_cast<char*>(outBias), sizeof(outBias))
            || (ver >= 2
                && !f.read(reinterpret_cast<char*>(psqtWeight.data()),
                           std::streamsize(psqtWeight.size() * sizeof(int32_t))))) {
            error = "incomplete FGN2 payload read";
            return false;
        }
        isDeep    = false;
        hasPsqt   = (ver >= 2);
        if (!hasPsqt)
            std::fill(psqtWeight.begin(), psqtWeight.end(), 0);
        evalScale = int(eScale);
        error.clear();
        return true;
    }

    // Deterministic synthetic weights for speed & exactness testing.
    void init_synthetic(uint64_t seed = 0x517cc1b727220a95ULL) {
        auto next_u64 = [&]() {
            seed += 0x9e3779b97f4a7c15ULL;
            uint64_t z = seed;
            z          = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z          = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            return z ^ (z >> 31);
        };
        for (int16_t& w : ftWeight)
            w = int16_t(int(next_u64() % 65) - 32);
        for (int i = 0; i < L1; ++i)
            ftBias[i] = int16_t(int(next_u64() % 129) - 32);
        for (int b = 0; b < NUM_OUTPUT_BUCKETS; ++b) {
            for (int i = 0; i < OUT_DIM; ++i)
                outWeight[b][i] = int16_t(int(next_u64() % 129) - 64);
            outBias[b] = int32_t(int(next_u64() % 2001) - 1000);
        }
    }
};

// ------------------------------------------------------------ SIMD Kernels

#if defined(__AVX2__)
#ifdef OPT_ALIGNED_FT
#define FT_LOAD256(p) _mm256_load_si256(reinterpret_cast<const __m256i*>(p))
#else
#define FT_LOAD256(p) _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p))
#endif
#endif

template<int L1>
inline void vec_copy_add1_sub1(int16_t* __restrict dst,
                               const int16_t* __restrict src,
                               const int16_t* __restrict add0,
                               const int16_t* __restrict sub0) {
#if defined(__AVX512BW__)
    for (int i = 0; i < L1; i += 32) {
        __m512i v = _mm512_load_si512(reinterpret_cast<const void*>(src + i));
        v         = _mm512_add_epi16(v, _mm512_loadu_si512(reinterpret_cast<const void*>(add0 + i)));
        v         = _mm512_sub_epi16(v, _mm512_loadu_si512(reinterpret_cast<const void*>(sub0 + i)));
        _mm512_store_si512(reinterpret_cast<void*>(dst + i), v);
    }
#elif defined(__AVX2__)
#ifdef OPT_NNUE_FAST_INC
    for (int i = 0; i < L1; i += 64) {
        __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 0));
        __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 16));
        __m256i v2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 32));
        __m256i v3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 48));
        v0 = _mm256_add_epi16(v0, FT_LOAD256(add0 + i + 0));
        v1 = _mm256_add_epi16(v1, FT_LOAD256(add0 + i + 16));
        v2 = _mm256_add_epi16(v2, FT_LOAD256(add0 + i + 32));
        v3 = _mm256_add_epi16(v3, FT_LOAD256(add0 + i + 48));
        v0 = _mm256_sub_epi16(v0, FT_LOAD256(sub0 + i + 0));
        v1 = _mm256_sub_epi16(v1, FT_LOAD256(sub0 + i + 16));
        v2 = _mm256_sub_epi16(v2, FT_LOAD256(sub0 + i + 32));
        v3 = _mm256_sub_epi16(v3, FT_LOAD256(sub0 + i + 48));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 0), v0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 16), v1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 32), v2);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 48), v3);
    }
#else
    for (int i = 0; i < L1; i += 16) {
        __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i));
        v         = _mm256_add_epi16(v, FT_LOAD256(add0 + i));
        v         = _mm256_sub_epi16(v, FT_LOAD256(sub0 + i));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), v);
    }
#endif
#else
    for (int i = 0; i < L1; ++i)
        dst[i] = int16_t(src[i] + add0[i] - sub0[i]);
#endif
}

template<int L1>
inline void vec_copy_add1_sub2(int16_t* __restrict dst,
                               const int16_t* __restrict src,
                               const int16_t* __restrict add0,
                               const int16_t* __restrict sub0,
                               const int16_t* __restrict sub1) {
#if defined(__AVX512BW__)
    for (int i = 0; i < L1; i += 32) {
        __m512i v = _mm512_load_si512(reinterpret_cast<const void*>(src + i));
        v         = _mm512_add_epi16(v, _mm512_loadu_si512(reinterpret_cast<const void*>(add0 + i)));
        v         = _mm512_sub_epi16(v, _mm512_loadu_si512(reinterpret_cast<const void*>(sub0 + i)));
        v         = _mm512_sub_epi16(v, _mm512_loadu_si512(reinterpret_cast<const void*>(sub1 + i)));
        _mm512_store_si512(reinterpret_cast<void*>(dst + i), v);
    }
#elif defined(__AVX2__)
#ifdef OPT_NNUE_FAST_INC
    for (int i = 0; i < L1; i += 64) {
        __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 0));
        __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 16));
        __m256i v2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 32));
        __m256i v3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 48));
        v0 = _mm256_add_epi16(v0, FT_LOAD256(add0 + i + 0));
        v1 = _mm256_add_epi16(v1, FT_LOAD256(add0 + i + 16));
        v2 = _mm256_add_epi16(v2, FT_LOAD256(add0 + i + 32));
        v3 = _mm256_add_epi16(v3, FT_LOAD256(add0 + i + 48));
        v0 = _mm256_sub_epi16(v0, FT_LOAD256(sub0 + i + 0));
        v1 = _mm256_sub_epi16(v1, FT_LOAD256(sub0 + i + 16));
        v2 = _mm256_sub_epi16(v2, FT_LOAD256(sub0 + i + 32));
        v3 = _mm256_sub_epi16(v3, FT_LOAD256(sub0 + i + 48));
        v0 = _mm256_sub_epi16(v0, FT_LOAD256(sub1 + i + 0));
        v1 = _mm256_sub_epi16(v1, FT_LOAD256(sub1 + i + 16));
        v2 = _mm256_sub_epi16(v2, FT_LOAD256(sub1 + i + 32));
        v3 = _mm256_sub_epi16(v3, FT_LOAD256(sub1 + i + 48));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 0), v0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 16), v1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 32), v2);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 48), v3);
    }
#else
    for (int i = 0; i < L1; i += 16) {
        __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i));
        v         = _mm256_add_epi16(v, FT_LOAD256(add0 + i));
        v         = _mm256_sub_epi16(v, FT_LOAD256(sub0 + i));
        v         = _mm256_sub_epi16(v, FT_LOAD256(sub1 + i));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), v);
    }
#endif
#else
    for (int i = 0; i < L1; ++i)
        dst[i] = int16_t(src[i] + add0[i] - sub0[i] - sub1[i]);
#endif
}

template<int L1>
inline void vec_copy_add2_sub2(int16_t* __restrict dst,
                               const int16_t* __restrict src,
                               const int16_t* __restrict add0,
                               const int16_t* __restrict add1,
                               const int16_t* __restrict sub0,
                               const int16_t* __restrict sub1) {
#if defined(__AVX512BW__)
    for (int i = 0; i < L1; i += 32) {
        __m512i v = _mm512_load_si512(reinterpret_cast<const void*>(src + i));
        v         = _mm512_add_epi16(v, _mm512_loadu_si512(reinterpret_cast<const void*>(add0 + i)));
        v         = _mm512_add_epi16(v, _mm512_loadu_si512(reinterpret_cast<const void*>(add1 + i)));
        v         = _mm512_sub_epi16(v, _mm512_loadu_si512(reinterpret_cast<const void*>(sub0 + i)));
        v         = _mm512_sub_epi16(v, _mm512_loadu_si512(reinterpret_cast<const void*>(sub1 + i)));
        _mm512_store_si512(reinterpret_cast<void*>(dst + i), v);
    }
#elif defined(__AVX2__)
#ifdef OPT_NNUE_FAST_INC
    for (int i = 0; i < L1; i += 64) {
        __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 0));
        __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 16));
        __m256i v2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 32));
        __m256i v3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 48));
        v0 = _mm256_add_epi16(v0, FT_LOAD256(add0 + i + 0));
        v1 = _mm256_add_epi16(v1, FT_LOAD256(add0 + i + 16));
        v2 = _mm256_add_epi16(v2, FT_LOAD256(add0 + i + 32));
        v3 = _mm256_add_epi16(v3, FT_LOAD256(add0 + i + 48));
        v0 = _mm256_add_epi16(v0, FT_LOAD256(add1 + i + 0));
        v1 = _mm256_add_epi16(v1, FT_LOAD256(add1 + i + 16));
        v2 = _mm256_add_epi16(v2, FT_LOAD256(add1 + i + 32));
        v3 = _mm256_add_epi16(v3, FT_LOAD256(add1 + i + 48));
        v0 = _mm256_sub_epi16(v0, FT_LOAD256(sub0 + i + 0));
        v1 = _mm256_sub_epi16(v1, FT_LOAD256(sub0 + i + 16));
        v2 = _mm256_sub_epi16(v2, FT_LOAD256(sub0 + i + 32));
        v3 = _mm256_sub_epi16(v3, FT_LOAD256(sub0 + i + 48));
        v0 = _mm256_sub_epi16(v0, FT_LOAD256(sub1 + i + 0));
        v1 = _mm256_sub_epi16(v1, FT_LOAD256(sub1 + i + 16));
        v2 = _mm256_sub_epi16(v2, FT_LOAD256(sub1 + i + 32));
        v3 = _mm256_sub_epi16(v3, FT_LOAD256(sub1 + i + 48));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 0), v0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 16), v1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 32), v2);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 48), v3);
    }
#else
    for (int i = 0; i < L1; i += 16) {
        __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i));
        v         = _mm256_add_epi16(v, FT_LOAD256(add0 + i));
        v         = _mm256_add_epi16(v, FT_LOAD256(add1 + i));
        v         = _mm256_sub_epi16(v, FT_LOAD256(sub0 + i));
        v         = _mm256_sub_epi16(v, FT_LOAD256(sub1 + i));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), v);
    }
#endif
#else
    for (int i = 0; i < L1; ++i)
        dst[i] = int16_t(src[i] + add0[i] + add1[i] - sub0[i] - sub1[i]);
#endif
}

// Batched register-resident update for Finny refreshes (processes 256 int16s = 8 ZMM regs
// under AVX-512, or 128 int16s = 8 YMM regs under AVX2).
template<int L1>
inline void vec_batch_update(int16_t* __restrict acc,
                             const int16_t* __restrict ftBase,
                             const int* addIdx,
                             int        addCount,
                             const int* remIdx,
                             int        remCount,
                             int16_t* __restrict copyDst = nullptr) {
#if defined(__AVX512BW__)
    constexpr int CHUNK = 256;  // 8 ZMM registers
    static_assert(L1 % CHUNK == 0, "L1 must be a multiple of 256 for AVX-512 register-blocked Finny");
    for (int offset = 0; offset < L1; offset += CHUNK) {
        __m512i r0 = _mm512_load_si512(reinterpret_cast<const void*>(acc + offset + 0));
        __m512i r1 = _mm512_load_si512(reinterpret_cast<const void*>(acc + offset + 32));
        __m512i r2 = _mm512_load_si512(reinterpret_cast<const void*>(acc + offset + 64));
        __m512i r3 = _mm512_load_si512(reinterpret_cast<const void*>(acc + offset + 96));
        __m512i r4 = _mm512_load_si512(reinterpret_cast<const void*>(acc + offset + 128));
        __m512i r5 = _mm512_load_si512(reinterpret_cast<const void*>(acc + offset + 160));
        __m512i r6 = _mm512_load_si512(reinterpret_cast<const void*>(acc + offset + 192));
        __m512i r7 = _mm512_load_si512(reinterpret_cast<const void*>(acc + offset + 224));

        for (int k = 0; k < addCount; ++k) {
            const int16_t* w = ftBase + size_t(addIdx[k]) * L1 + offset;
            r0 = _mm512_add_epi16(r0, _mm512_loadu_si512(reinterpret_cast<const void*>(w + 0)));
            r1 = _mm512_add_epi16(r1, _mm512_loadu_si512(reinterpret_cast<const void*>(w + 32)));
            r2 = _mm512_add_epi16(r2, _mm512_loadu_si512(reinterpret_cast<const void*>(w + 64)));
            r3 = _mm512_add_epi16(r3, _mm512_loadu_si512(reinterpret_cast<const void*>(w + 96)));
            r4 = _mm512_add_epi16(r4, _mm512_loadu_si512(reinterpret_cast<const void*>(w + 128)));
            r5 = _mm512_add_epi16(r5, _mm512_loadu_si512(reinterpret_cast<const void*>(w + 160)));
            r6 = _mm512_add_epi16(r6, _mm512_loadu_si512(reinterpret_cast<const void*>(w + 192)));
            r7 = _mm512_add_epi16(r7, _mm512_loadu_si512(reinterpret_cast<const void*>(w + 224)));
        }
        for (int k = 0; k < remCount; ++k) {
            const int16_t* w = ftBase + size_t(remIdx[k]) * L1 + offset;
            r0 = _mm512_sub_epi16(r0, _mm512_loadu_si512(reinterpret_cast<const void*>(w + 0)));
            r1 = _mm512_sub_epi16(r1, _mm512_loadu_si512(reinterpret_cast<const void*>(w + 32)));
            r2 = _mm512_sub_epi16(r2, _mm512_loadu_si512(reinterpret_cast<const void*>(w + 64)));
            r3 = _mm512_sub_epi16(r3, _mm512_loadu_si512(reinterpret_cast<const void*>(w + 96)));
            r4 = _mm512_sub_epi16(r4, _mm512_loadu_si512(reinterpret_cast<const void*>(w + 128)));
            r5 = _mm512_sub_epi16(r5, _mm512_loadu_si512(reinterpret_cast<const void*>(w + 160)));
            r6 = _mm512_sub_epi16(r6, _mm512_loadu_si512(reinterpret_cast<const void*>(w + 192)));
            r7 = _mm512_sub_epi16(r7, _mm512_loadu_si512(reinterpret_cast<const void*>(w + 224)));
        }

        _mm512_store_si512(reinterpret_cast<void*>(acc + offset + 0), r0);
        _mm512_store_si512(reinterpret_cast<void*>(acc + offset + 32), r1);
        _mm512_store_si512(reinterpret_cast<void*>(acc + offset + 64), r2);
        _mm512_store_si512(reinterpret_cast<void*>(acc + offset + 96), r3);
        _mm512_store_si512(reinterpret_cast<void*>(acc + offset + 128), r4);
        _mm512_store_si512(reinterpret_cast<void*>(acc + offset + 160), r5);
        _mm512_store_si512(reinterpret_cast<void*>(acc + offset + 192), r6);
        _mm512_store_si512(reinterpret_cast<void*>(acc + offset + 224), r7);
    }
#elif defined(__AVX2__)
    constexpr int CHUNK = 128;  // 8 YMM registers
    static_assert(L1 % CHUNK == 0, "L1 must be a multiple of 128 for register-blocked Finny");
    for (int offset = 0; offset < L1; offset += CHUNK) {
        __m256i r0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + offset + 0));
        __m256i r1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + offset + 16));
        __m256i r2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + offset + 32));
        __m256i r3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + offset + 48));
        __m256i r4 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + offset + 64));
        __m256i r5 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + offset + 80));
        __m256i r6 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + offset + 96));
        __m256i r7 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + offset + 112));

        for (int k = 0; k < addCount; ++k) {
            if (k + 1 < addCount) {
                const char* nxt = reinterpret_cast<const char*>(ftBase + size_t(addIdx[k + 1]) * L1 + offset);
                __builtin_prefetch(nxt + 0, 0, 1);
                __builtin_prefetch(nxt + 64, 0, 1);
                __builtin_prefetch(nxt + 128, 0, 1);
                __builtin_prefetch(nxt + 192, 0, 1);
            }
            const int16_t* w = ftBase + size_t(addIdx[k]) * L1 + offset;
            r0 = _mm256_add_epi16(r0, FT_LOAD256(w + 0));
            r1 = _mm256_add_epi16(r1, FT_LOAD256(w + 16));
            r2 = _mm256_add_epi16(r2, FT_LOAD256(w + 32));
            r3 = _mm256_add_epi16(r3, FT_LOAD256(w + 48));
            r4 = _mm256_add_epi16(r4, FT_LOAD256(w + 64));
            r5 = _mm256_add_epi16(r5, FT_LOAD256(w + 80));
            r6 = _mm256_add_epi16(r6, FT_LOAD256(w + 96));
            r7 = _mm256_add_epi16(r7, FT_LOAD256(w + 112));
        }
        for (int k = 0; k < remCount; ++k) {
            if (k + 1 < remCount) {
                const char* nxt = reinterpret_cast<const char*>(ftBase + size_t(remIdx[k + 1]) * L1 + offset);
                __builtin_prefetch(nxt + 0, 0, 1);
                __builtin_prefetch(nxt + 64, 0, 1);
                __builtin_prefetch(nxt + 128, 0, 1);
                __builtin_prefetch(nxt + 192, 0, 1);
            }
            const int16_t* w = ftBase + size_t(remIdx[k]) * L1 + offset;
            r0 = _mm256_sub_epi16(r0, FT_LOAD256(w + 0));
            r1 = _mm256_sub_epi16(r1, FT_LOAD256(w + 16));
            r2 = _mm256_sub_epi16(r2, FT_LOAD256(w + 32));
            r3 = _mm256_sub_epi16(r3, FT_LOAD256(w + 48));
            r4 = _mm256_sub_epi16(r4, FT_LOAD256(w + 64));
            r5 = _mm256_sub_epi16(r5, FT_LOAD256(w + 80));
            r6 = _mm256_sub_epi16(r6, FT_LOAD256(w + 96));
            r7 = _mm256_sub_epi16(r7, FT_LOAD256(w + 112));
        }

        _mm256_store_si256(reinterpret_cast<__m256i*>(acc + offset + 0), r0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc + offset + 16), r1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc + offset + 32), r2);
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc + offset + 48), r3);
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc + offset + 64), r4);
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc + offset + 80), r5);
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc + offset + 96), r6);
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc + offset + 112), r7);
        if (copyDst) {
            _mm256_store_si256(reinterpret_cast<__m256i*>(copyDst + offset + 0), r0);
            _mm256_store_si256(reinterpret_cast<__m256i*>(copyDst + offset + 16), r1);
            _mm256_store_si256(reinterpret_cast<__m256i*>(copyDst + offset + 32), r2);
            _mm256_store_si256(reinterpret_cast<__m256i*>(copyDst + offset + 48), r3);
            _mm256_store_si256(reinterpret_cast<__m256i*>(copyDst + offset + 64), r4);
            _mm256_store_si256(reinterpret_cast<__m256i*>(copyDst + offset + 80), r5);
            _mm256_store_si256(reinterpret_cast<__m256i*>(copyDst + offset + 96), r6);
            _mm256_store_si256(reinterpret_cast<__m256i*>(copyDst + offset + 112), r7);
        }
    }
#else
    for (int k = 0; k < addCount; ++k) {
        const int16_t* w = ftBase + size_t(addIdx[k]) * L1;
        for (int i = 0; i < L1; ++i)
            acc[i] = int16_t(acc[i] + w[i]);
    }
    for (int k = 0; k < remCount; ++k) {
        const int16_t* w = ftBase + size_t(remIdx[k]) * L1;
        for (int i = 0; i < L1; ++i)
            acc[i] = int16_t(acc[i] - w[i]);
    }
    if (copyDst)
        std::memcpy(copyDst, acc, sizeof(int16_t) * L1);
#endif
}

#if defined(__AVX2__) && !defined(__AVX512BW__)
inline int32_t hsum_epi32(__m256i v) {
    __m128i lo  = _mm256_castsi256_si128(v);
    __m128i hi  = _mm256_extracti128_si256(v, 1);
    __m128i sum = _mm_add_epi32(lo, hi);
    sum         = _mm_add_epi32(sum, _mm_srli_si128(sum, 8));
    sum         = _mm_add_epi32(sum, _mm_srli_si128(sum, 4));
    return _mm_cvtsi128_si32(sum);
}
#endif

// Branchless 256-entry lookup table for 8-bit NNZ chunk mask -> offsets (0..7)
struct NnzTable {
    alignas(64) uint16_t indices[256][8]{};
    uint8_t              counts[256]{};
    NnzTable() {
        for (int m = 0; m < 256; ++m) {
            int c = 0;
            for (int b = 0; b < 8; ++b)
                if (m & (1 << b))
                    indices[m][c++] = uint16_t(b);
            counts[m] = uint8_t(c);
        }
    }
};
inline const NnzTable NNZ_LUT{};

template<int L1, bool PAIRWISE>
inline Value eval_deep_scalar(const int16_t* us,
                              const int16_t* them,
                              const Weights<L1, PAIRWISE>& W,
                              int                          b) {
    constexpr int HALF = L1 / 2;
    constexpr int L2   = Weights<L1, PAIRWISE>::DEEP_L2;
    constexpr int L3   = Weights<L1, PAIRWISE>::DEEP_L3;
    uint8_t       in[L1];
    for (int i = 0; i < HALF; ++i) {
        const int ua = std::clamp(int(us[i]), 0, 255);
        const int ub = std::clamp(int(us[HALF + i]), 0, 255);
        in[i]        = uint8_t((ua * ub) >> 9);
        const int ta = std::clamp(int(them[i]), 0, 255);
        const int tb = std::clamp(int(them[HALF + i]), 0, 255);
        in[HALF + i] = uint8_t((ta * tb) >> 9);
    }
    int32_t h2[L2];
    std::memcpy(h2, W.l2Bias[b], sizeof(h2));
    for (int c = 0; c < L1 / 4; ++c) {
        const uint8_t* x = in + c * 4;
        if ((x[0] | x[1] | x[2] | x[3]) == 0)
            continue;
        const int8_t* w = W.l2Weight[b][c];
        for (int j = 0; j < L2; ++j)
            h2[j] += int32_t(x[0]) * w[j * 4 + 0] + int32_t(x[1]) * w[j * 4 + 1]
                   + int32_t(x[2]) * w[j * 4 + 2] + int32_t(x[3]) * w[j * 4 + 3];
    }
    uint8_t a2[L2];
    for (int j = 0; j < L2; ++j) {
        const int v = std::clamp(h2[j] >> 6, 0, 127);
        a2[j]       = uint8_t((v * v) >> 7);
    }
    int32_t h3[L3];
    std::memcpy(h3, W.l3Bias[b], sizeof(h3));
    for (int c = 0; c < L2 / 4; ++c) {
        const uint8_t* x = a2 + c * 4;
        const int8_t*  w = W.l3WeightT[b][c];
        for (int o = 0; o < L3; ++o)
            h3[o] += int32_t(x[0]) * w[o * 4 + 0] + int32_t(x[1]) * w[o * 4 + 1]
                   + int32_t(x[2]) * w[o * 4 + 2] + int32_t(x[3]) * w[o * 4 + 3];
    }
    int64_t skip = 0;
    if (W.deepVer >= 2) {
        for (int i = 0; i < L1; ++i)
            skip += int64_t(in[i]) * int64_t(W.outWeight[b][i]);
    } else {
        skip = 2LL * int64_t(h2[L2 - 1]);
    }
    int64_t outRaw = int64_t(W.deepOutBias[b]) + skip;
    for (int o = 0; o < L3; ++o) {
        const int v = std::clamp(h3[o] >> 6, 0, 127);
        outRaw += int64_t((v * v) >> 7) * int64_t(W.deepOutWeight[b][o]);
    }
    const int cp = int((outRaw * W.evalScale) / (127 * 64));
    return Value(std::clamp(cp, -VALUE_MATE_IN_MAX_PLY + 1, VALUE_MATE_IN_MAX_PLY - 1));
}

template<int L1, bool PAIRWISE>
inline Value eval_deep_fast(const int16_t* __restrict us,
                            const int16_t* __restrict them,
                            const Weights<L1, PAIRWISE>& W,
                            int                          b) {
#if defined(__AVX2__)
    constexpr int        HALF = L1 / 2;
    alignas(64) uint8_t  in[L1];
    alignas(64) uint16_t nnz[L1 / 4 + 8];
    int                  nnzCount = 0;

    const __m256i zero = _mm256_setzero_si256();
    const __m256i vmax = _mm256_set1_epi16(255);

    auto pack_half = [&](const int16_t* src, uint8_t* dst, int chunkBase) {
        for (int i = 0; i < HALF; i += 32) {
            __m256i a0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(src + i)), zero), vmax);
            __m256i b0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(src + HALF + i)), zero), vmax);
            __m256i a1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 16)), zero), vmax);
            __m256i b1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(src + HALF + i + 16)), zero), vmax);

            __m256i p0     = _mm256_mulhi_epu16(_mm256_slli_epi16(a0, 7), b0);
            __m256i p1     = _mm256_mulhi_epu16(_mm256_slli_epi16(a1, 7), b1);
            __m256i packed = _mm256_permute4x64_epi64(_mm256_packus_epi16(p0, p1), 0xD8);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), packed);

            __m256i  eq0  = _mm256_cmpeq_epi32(packed, zero);
            uint32_t mask = (~uint32_t(_mm256_movemask_ps(_mm256_castsi256_ps(eq0)))) & 0xFFu;
            __m128i  base = _mm_set1_epi16(int16_t(chunkBase + (i >> 2)));
            __m128i  offs = _mm_load_si128(reinterpret_cast<const __m128i*>(NNZ_LUT.indices[mask]));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(nnz + nnzCount), _mm_add_epi16(offs, base));
            nnzCount += NNZ_LUT.counts[mask];
        }
    };
    pack_half(us, in, 0);
    pack_half(them, in + HALF, HALF / 4);

    // Layer 2: 4x-unrolled sparse vpdpbusd (saturates Alder Lake's 2x vpdpbusd/cycle!)
    __m256i acc0a = _mm256_load_si256(reinterpret_cast<const __m256i*>(W.l2Bias[b] + 0));
    __m256i acc1a = _mm256_load_si256(reinterpret_cast<const __m256i*>(W.l2Bias[b] + 8));
    __m256i acc0b = zero, acc1b = zero;
    __m256i acc0c = zero, acc1c = zero;
    __m256i acc0d = zero, acc1d = zero;
    const auto*   in32 = reinterpret_cast<const int32_t*>(in);
    const __m256i ones = _mm256_set1_epi16(1);
    (void) ones;

    auto mac = [&](int c, __m256i& a0, __m256i& a1) {
        const __m256i x  = _mm256_set1_epi32(in32[c]);
        const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(W.l2Weight[b][c] + 0));
        const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(W.l2Weight[b][c] + 32));
#if defined(__AVXVNNI__)
        a0 = _mm256_dpbusd_epi32(a0, x, w0);
        a1 = _mm256_dpbusd_epi32(a1, x, w1);
#else
        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(x, w0), ones));
        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(x, w1), ones));
#endif
    };

    int k = 0;
    for (; k + 4 <= nnzCount; k += 4) {
        mac(nnz[k + 0], acc0a, acc1a);
        mac(nnz[k + 1], acc0b, acc1b);
        mac(nnz[k + 2], acc0c, acc1c);
        mac(nnz[k + 3], acc0d, acc1d);
    }
    for (; k < nnzCount; ++k)
        mac(nnz[k], acc0a, acc1a);

    __m256i h2_0 = _mm256_add_epi32(_mm256_add_epi32(acc0a, acc0b), _mm256_add_epi32(acc0c, acc0d));
    __m256i h2_1 = _mm256_add_epi32(_mm256_add_epi32(acc1a, acc1b), _mm256_add_epi32(acc1c, acc1d));

    int64_t skip = 0;
    if (W.deepVer >= 2) {
        __m256i sk0 = zero, sk1 = zero;
        const int16_t* sw = W.outWeight[b];
        for (int i = 0; i < L1; i += 32) {
            __m256i x0 = _mm256_cvtepu8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(in + i)));
            __m256i x1 = _mm256_cvtepu8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(in + i + 16)));
            sk0 = _mm256_add_epi32(sk0, _mm256_madd_epi16(x0, _mm256_load_si256(reinterpret_cast<const __m256i*>(sw + i))));
            sk1 = _mm256_add_epi32(sk1, _mm256_madd_epi16(x1, _mm256_load_si256(reinterpret_cast<const __m256i*>(sw + i + 16))));
        }
        skip = int64_t(hsum_epi32(_mm256_add_epi32(sk0, sk1)));
    } else {
        skip = 2LL * int64_t(_mm_extract_epi32(_mm256_extracti128_si256(h2_1, 1), 3));
    }

    // Vectorized L2 SCReLU -> 16 x uint8
    const __m256i v127 = _mm256_set1_epi16(127);
    __m256i       p16  = _mm256_permute4x64_epi64(_mm256_packs_epi32(_mm256_srai_epi32(h2_0, 6),
                                                                     _mm256_srai_epi32(h2_1, 6)),
                                                  0xD8);
    p16                = _mm256_min_epi16(_mm256_max_epi16(p16, zero), v127);
    __m256i sq16       = _mm256_srli_epi16(_mm256_mullo_epi16(p16, p16), 7);
    __m128i a2v        = _mm_packus_epi16(_mm256_castsi256_si128(sq16),
                                          _mm256_extracti128_si256(sq16, 1));
    alignas(16) int32_t a2_32[4];
    _mm_store_si128(reinterpret_cast<__m128i*>(a2_32), a2v);

    // Transposed L3: 4 chunks x 32 outputs in 4 YMM accumulators (zero hsum!)
    __m256i o0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(W.l3Bias[b] + 0));
    __m256i o1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(W.l3Bias[b] + 8));
    __m256i o2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(W.l3Bias[b] + 16));
    __m256i o3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(W.l3Bias[b] + 24));

    for (int c = 0; c < 4; ++c) {
        const __m256i x = _mm256_set1_epi32(a2_32[c]);
        const int8_t* w = W.l3WeightT[b][c];
#if defined(__AVXVNNI__)
        o0 = _mm256_dpbusd_epi32(o0, x, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 0)));
        o1 = _mm256_dpbusd_epi32(o1, x, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 32)));
        o2 = _mm256_dpbusd_epi32(o2, x, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 64)));
        o3 = _mm256_dpbusd_epi32(o3, x, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 96)));
#else
        o0 = _mm256_add_epi32(o0, _mm256_madd_epi16(_mm256_maddubs_epi16(x, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 0))), ones));
        o1 = _mm256_add_epi32(o1, _mm256_madd_epi16(_mm256_maddubs_epi16(x, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 32))), ones));
        o2 = _mm256_add_epi32(o2, _mm256_madd_epi16(_mm256_maddubs_epi16(x, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 64))), ones));
        o3 = _mm256_add_epi32(o3, _mm256_madd_epi16(_mm256_maddubs_epi16(x, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 96))), ones));
#endif
    }

    // Vectorized L3 SCReLU + final dot with deepOutWeight[b][32]
    __m256i q01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(_mm256_srai_epi32(o0, 6), _mm256_srai_epi32(o1, 6)), 0xD8);
    __m256i q23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(_mm256_srai_epi32(o2, 6), _mm256_srai_epi32(o3, 6)), 0xD8);
    q01         = _mm256_min_epi16(_mm256_max_epi16(q01, zero), v127);
    q23         = _mm256_min_epi16(_mm256_max_epi16(q23, zero), v127);
    q01         = _mm256_srli_epi16(_mm256_mullo_epi16(q01, q01), 7);
    q23         = _mm256_srli_epi16(_mm256_mullo_epi16(q23, q23), 7);

    __m256i prod0 = _mm256_madd_epi16(q01, _mm256_load_si256(reinterpret_cast<const __m256i*>(W.deepOutWeight[b] + 0)));
    __m256i prod1 = _mm256_madd_epi16(q23, _mm256_load_si256(reinterpret_cast<const __m256i*>(W.deepOutWeight[b] + 16)));
    const int64_t outRaw = int64_t(W.deepOutBias[b]) + skip + int64_t(hsum_epi32(_mm256_add_epi32(prod0, prod1)));
    const int     cp     = int((outRaw * W.evalScale) / (127 * 64));
    const Value   res    = Value(std::clamp(cp, -VALUE_MATE_IN_MAX_PLY + 1, VALUE_MATE_IN_MAX_PLY - 1));
    assert((res == eval_deep_scalar<L1, PAIRWISE>(us, them, W, b)));
    return res;
#else
    return eval_deep_scalar<L1, PAIRWISE>(us, them, W, b);
#endif
}

inline void psqt_copy_add1_sub1(int32_t* __restrict dst,
                                const int32_t* __restrict src,
                                const int32_t* __restrict add0,
                                const int32_t* __restrict sub0) {
#if defined(__AVX2__)
    for (int i = 0; i < NUM_OUTPUT_BUCKETS; i += 8) {
        __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i));
        v         = _mm256_add_epi32(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(add0 + i)));
        v         = _mm256_sub_epi32(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sub0 + i)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), v);
    }
#else
    for (int i = 0; i < NUM_OUTPUT_BUCKETS; ++i)
        dst[i] = src[i] + add0[i] - sub0[i];
#endif
}

inline void psqt_copy_add1_sub2(int32_t* __restrict dst,
                                const int32_t* __restrict src,
                                const int32_t* __restrict add0,
                                const int32_t* __restrict sub0,
                                const int32_t* __restrict sub1) {
#if defined(__AVX2__)
    for (int i = 0; i < NUM_OUTPUT_BUCKETS; i += 8) {
        __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i));
        v         = _mm256_add_epi32(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(add0 + i)));
        v         = _mm256_sub_epi32(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sub0 + i)));
        v         = _mm256_sub_epi32(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sub1 + i)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), v);
    }
#else
    for (int i = 0; i < NUM_OUTPUT_BUCKETS; ++i)
        dst[i] = src[i] + add0[i] - sub0[i] - sub1[i];
#endif
}

inline void psqt_copy_add2_sub2(int32_t* __restrict dst,
                                const int32_t* __restrict src,
                                const int32_t* __restrict add0,
                                const int32_t* __restrict add1,
                                const int32_t* __restrict sub0,
                                const int32_t* __restrict sub1) {
#if defined(__AVX2__)
    for (int i = 0; i < NUM_OUTPUT_BUCKETS; i += 8) {
        __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i));
        v         = _mm256_add_epi32(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(add0 + i)));
        v         = _mm256_add_epi32(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(add1 + i)));
        v         = _mm256_sub_epi32(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sub0 + i)));
        v         = _mm256_sub_epi32(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sub1 + i)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), v);
    }
#else
    for (int i = 0; i < NUM_OUTPUT_BUCKETS; ++i)
        dst[i] = src[i] + add0[i] + add1[i] - sub0[i] - sub1[i];
#endif
}

inline void psqt_batch_update(int32_t* __restrict acc,
                              const int32_t* __restrict psqtBase,
                              const int* addIdx,
                              int        addCount,
                              const int* remIdx,
                              int        remCount,
                              int32_t* __restrict copyDst = nullptr) {
    for (int k = 0; k < addCount; ++k) {
        const int32_t* w = psqtBase + size_t(addIdx[k]) * NUM_OUTPUT_BUCKETS;
        for (int i = 0; i < NUM_OUTPUT_BUCKETS; ++i)
            acc[i] += w[i];
    }
    for (int k = 0; k < remCount; ++k) {
        const int32_t* w = psqtBase + size_t(remIdx[k]) * NUM_OUTPUT_BUCKETS;
        for (int i = 0; i < NUM_OUTPUT_BUCKETS; ++i)
            acc[i] -= w[i];
    }
    if (copyDst)
        std::memcpy(copyDst, acc, sizeof(int32_t) * NUM_OUTPUT_BUCKETS);
}

template<int L1, bool PAIRWISE>
inline Value evaluate_accumulators(const int16_t* __restrict us,
                                   const int16_t* __restrict them,
                                   const Weights<L1, PAIRWISE>& W,
                                   int                          bucket,
                                   const int32_t*               psqtUs   = nullptr,
                                   const int32_t*               psqtThem = nullptr) {
    if (W.isDeep)
        return eval_deep_fast<L1, PAIRWISE>(us, them, W, bucket);
    int32_t sum = 0;

    if constexpr (!PAIRWISE) {
        const int16_t* wUs   = W.outWeight[bucket];
        const int16_t* wThem = W.outWeight[bucket] + L1;
#if defined(__AVX512BW__)
        const __m512i zero = _mm512_setzero_si512();
        const __m512i qa   = _mm512_set1_epi16(QA);
        __m512i       acc0 = _mm512_setzero_si512();
        __m512i       acc1 = _mm512_setzero_si512();

        for (int i = 0; i < L1; i += 64) {
            __m512i u0 = _mm512_min_epi16(_mm512_max_epi16(_mm512_load_si512(reinterpret_cast<const void*>(us + i)), zero), qa);
            __m512i u1 = _mm512_min_epi16(_mm512_max_epi16(_mm512_load_si512(reinterpret_cast<const void*>(us + i + 32)), zero), qa);
            acc0       = _mm512_add_epi32(acc0, _mm512_madd_epi16(_mm512_mullo_epi16(u0, u0),
                                                                  _mm512_load_si512(reinterpret_cast<const void*>(wUs + i))));
            acc1       = _mm512_add_epi32(acc1, _mm512_madd_epi16(_mm512_mullo_epi16(u1, u1),
                                                                  _mm512_load_si512(reinterpret_cast<const void*>(wUs + i + 32))));

            __m512i t0 = _mm512_min_epi16(_mm512_max_epi16(_mm512_load_si512(reinterpret_cast<const void*>(them + i)), zero), qa);
            __m512i t1 = _mm512_min_epi16(_mm512_max_epi16(_mm512_load_si512(reinterpret_cast<const void*>(them + i + 32)), zero), qa);
            acc0       = _mm512_add_epi32(acc0, _mm512_madd_epi16(_mm512_mullo_epi16(t0, t0),
                                                                  _mm512_load_si512(reinterpret_cast<const void*>(wThem + i))));
            acc1       = _mm512_add_epi32(acc1, _mm512_madd_epi16(_mm512_mullo_epi16(t1, t1),
                                                                  _mm512_load_si512(reinterpret_cast<const void*>(wThem + i + 32))));
        }
        sum = _mm512_reduce_add_epi32(_mm512_add_epi32(acc0, acc1));
#elif defined(__AVX2__)
        const __m256i zero = _mm256_setzero_si256();
        const __m256i qa   = _mm256_set1_epi16(QA);
        __m256i       acc0 = _mm256_setzero_si256();
        __m256i       acc1 = _mm256_setzero_si256();

        for (int i = 0; i < L1; i += 32) {
            __m256i u0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(us + i)), zero), qa);
            __m256i u1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(us + i + 16)), zero), qa);
            acc0       = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_mullo_epi16(u0, u0),
                                                                  _mm256_load_si256(reinterpret_cast<const __m256i*>(wUs + i))));
            acc1       = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_mullo_epi16(u1, u1),
                                                                  _mm256_load_si256(reinterpret_cast<const __m256i*>(wUs + i + 16))));

            __m256i t0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(them + i)), zero), qa);
            __m256i t1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(them + i + 16)), zero), qa);
            acc0       = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_mullo_epi16(t0, t0),
                                                                  _mm256_load_si256(reinterpret_cast<const __m256i*>(wThem + i))));
            acc1       = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_mullo_epi16(t1, t1),
                                                                  _mm256_load_si256(reinterpret_cast<const __m256i*>(wThem + i + 16))));
        }
        sum = hsum_epi32(_mm256_add_epi32(acc0, acc1));
#else
        for (int i = 0; i < L1; ++i) {
            const int32_t u = std::clamp(int(us[i]), 0, QA);
            const int32_t t = std::clamp(int(them[i]), 0, QA);
            sum += (u * u) * int32_t(wUs[i]) + (t * t) * int32_t(wThem[i]);
        }
#endif
    } else {
        constexpr int  HALF  = L1 / 2;
        const int16_t* wUs   = W.outWeight[bucket];
        const int16_t* wThem = W.outWeight[bucket] + HALF;
#if defined(__AVX512BW__)
        const __m512i zero = _mm512_setzero_si512();
        const __m512i qa   = _mm512_set1_epi16(QA);
        __m512i       acc0 = _mm512_setzero_si512();
        __m512i       acc1 = _mm512_setzero_si512();

        for (int i = 0; i < HALF; i += 64) {
            __m512i ua0 = _mm512_min_epi16(_mm512_max_epi16(_mm512_load_si512(reinterpret_cast<const void*>(us + i)), zero), qa);
            __m512i ub0 = _mm512_min_epi16(_mm512_max_epi16(_mm512_load_si512(reinterpret_cast<const void*>(us + HALF + i)), zero), qa);
            __m512i ua1 = _mm512_min_epi16(_mm512_max_epi16(_mm512_load_si512(reinterpret_cast<const void*>(us + i + 32)), zero), qa);
            __m512i ub1 = _mm512_min_epi16(_mm512_max_epi16(_mm512_load_si512(reinterpret_cast<const void*>(us + HALF + i + 32)), zero), qa);

            acc0 = _mm512_add_epi32(acc0, _mm512_madd_epi16(_mm512_mullo_epi16(ua0, ub0),
                                                            _mm512_load_si512(reinterpret_cast<const void*>(wUs + i))));
            acc1 = _mm512_add_epi32(acc1, _mm512_madd_epi16(_mm512_mullo_epi16(ua1, ub1),
                                                            _mm512_load_si512(reinterpret_cast<const void*>(wUs + i + 32))));

            __m512i ta0 = _mm512_min_epi16(_mm512_max_epi16(_mm512_load_si512(reinterpret_cast<const void*>(them + i)), zero), qa);
            __m512i tb0 = _mm512_min_epi16(_mm512_max_epi16(_mm512_load_si512(reinterpret_cast<const void*>(them + HALF + i)), zero), qa);
            __m512i ta1 = _mm512_min_epi16(_mm512_max_epi16(_mm512_load_si512(reinterpret_cast<const void*>(them + i + 32)), zero), qa);
            __m512i tb1 = _mm512_min_epi16(_mm512_max_epi16(_mm512_load_si512(reinterpret_cast<const void*>(them + HALF + i + 32)), zero), qa);

            acc0 = _mm512_add_epi32(acc0, _mm512_madd_epi16(_mm512_mullo_epi16(ta0, tb0),
                                                            _mm512_load_si512(reinterpret_cast<const void*>(wThem + i))));
            acc1 = _mm512_add_epi32(acc1, _mm512_madd_epi16(_mm512_mullo_epi16(ta1, tb1),
                                                            _mm512_load_si512(reinterpret_cast<const void*>(wThem + i + 32))));
        }
        sum = _mm512_reduce_add_epi32(_mm512_add_epi32(acc0, acc1));
#elif defined(__AVX2__)
        const __m256i zero = _mm256_setzero_si256();
        const __m256i qa   = _mm256_set1_epi16(QA);
#ifdef C4_FAST_SIMD
        __m256i acc0 = _mm256_setzero_si256();
        __m256i acc1 = _mm256_setzero_si256();
        __m256i acc2 = _mm256_setzero_si256();
        __m256i acc3 = _mm256_setzero_si256();

        auto eval_side = [&](const int16_t* __restrict s, const int16_t* __restrict w) {
            for (int i = 0; i < HALF; i += 64) {
                __m256i a0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(s + i + 0)), zero), qa);
                __m256i b0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(s + HALF + i + 0)), zero), qa);
                __m256i a1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(s + i + 16)), zero), qa);
                __m256i b1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(s + HALF + i + 16)), zero), qa);
                __m256i a2 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(s + i + 32)), zero), qa);
                __m256i b2 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(s + HALF + i + 32)), zero), qa);
                __m256i a3 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(s + i + 48)), zero), qa);
                __m256i b3 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(s + HALF + i + 48)), zero), qa);
#if defined(__AVXVNNI__)
                acc0 = _mm256_dpwssd_epi32(acc0, _mm256_mullo_epi16(a0, b0), _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 0)));
                acc1 = _mm256_dpwssd_epi32(acc1, _mm256_mullo_epi16(a1, b1), _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 16)));
                acc2 = _mm256_dpwssd_epi32(acc2, _mm256_mullo_epi16(a2, b2), _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 32)));
                acc3 = _mm256_dpwssd_epi32(acc3, _mm256_mullo_epi16(a3, b3), _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 48)));
#else
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_mullo_epi16(a0, b0), _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 0))));
                acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_mullo_epi16(a1, b1), _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 16))));
                acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(_mm256_mullo_epi16(a2, b2), _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 32))));
                acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(_mm256_mullo_epi16(a3, b3), _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 48))));
#endif
            }
        };
        eval_side(us, wUs);
        eval_side(them, wThem);
        sum = hsum_epi32(_mm256_add_epi32(_mm256_add_epi32(acc0, acc1), _mm256_add_epi32(acc2, acc3)));
#else
        __m256i acc0 = _mm256_setzero_si256();
        __m256i acc1 = _mm256_setzero_si256();

        for (int i = 0; i < HALF; i += 32) {
            __m256i ua0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(us + i)), zero), qa);
            __m256i ub0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(us + HALF + i)), zero), qa);
            __m256i ua1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(us + i + 16)), zero), qa);
            __m256i ub1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(us + HALF + i + 16)), zero), qa);

            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_mullo_epi16(ua0, ub0),
                                                            _mm256_load_si256(reinterpret_cast<const __m256i*>(wUs + i))));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_mullo_epi16(ua1, ub1),
                                                            _mm256_load_si256(reinterpret_cast<const __m256i*>(wUs + i + 16))));

            __m256i ta0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(them + i)), zero), qa);
            __m256i tb0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(them + HALF + i)), zero), qa);
            __m256i ta1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(them + i + 16)), zero), qa);
            __m256i tb1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(them + HALF + i + 16)), zero), qa);

            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_mullo_epi16(ta0, tb0),
                                                            _mm256_load_si256(reinterpret_cast<const __m256i*>(wThem + i))));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_mullo_epi16(ta1, tb1),
                                                            _mm256_load_si256(reinterpret_cast<const __m256i*>(wThem + i + 16))));
        }
        sum = hsum_epi32(_mm256_add_epi32(acc0, acc1));
#endif
#else
        for (int i = 0; i < HALF; ++i) {
            const int32_t ua = std::clamp(int(us[i]), 0, QA);
            const int32_t ub = std::clamp(int(us[HALF + i]), 0, QA);
            const int32_t ta = std::clamp(int(them[i]), 0, QA);
            const int32_t tb = std::clamp(int(them[HALF + i]), 0, QA);
            sum += (ua * ub) * int32_t(wUs[i]) + (ta * tb) * int32_t(wThem[i]);
        }
#endif
    }

    const int64_t psqtTerm =
        (W.hasPsqt && psqtUs && psqtThem) ? (int64_t(psqtUs[bucket]) - int64_t(psqtThem[bucket])) / 2 : 0;
    const int64_t scaled = int64_t(sum / QA) + int64_t(W.outBias[bucket]) + psqtTerm;
    const int     cp     = int((scaled * W.evalScale) / (QA * QB));
    return Value(std::clamp(cp, -VALUE_MATE_IN_MAX_PLY + 1, VALUE_MATE_IN_MAX_PLY - 1));
}

// ------------------------------------------------------------ Lazy AccumStack + Finny Tables

struct Telemetry {
    uint64_t evalCalls        = 0;
    uint64_t incSinglePly     = 0;
    uint64_t incMultiPlySteps = 0;
    uint64_t finnyRefreshes   = 0;
    uint64_t finnyPieceDiffs  = 0;
};

template<int L1, bool PAIRWISE>
class AccumStack {
   public:
    static constexpr int CAPACITY = MAX_PLY + 16;

    struct Entry {
        alignas(64) int16_t values[COLOR_NB][L1];
        alignas(64) int32_t psqt[COLOR_NB][NUM_OUTPUT_BUCKETS];
        DirtyPieces dirty{};
        KingKey     kingKey[COLOR_NB]{};
        bool        computed[COLOR_NB]{};
    };

    struct FinnyEntry {
        alignas(64) int16_t values[L1];
        alignas(64) int32_t psqt[NUM_OUTPUT_BUCKETS];
        Bitboard pieces[12]{};  // [color*6 + (pt-1)]
        bool     valid = false;
    };

    const Weights<L1, PAIRWISE>* W = nullptr;
    std::vector<Entry>           stack;
    std::vector<FinnyEntry>      finny;  // [COLOR_NB * 2 * NUM_KING_BUCKETS] = 48 entries
    int                          top = 0;
    Telemetry                    stats{};

    explicit AccumStack(const Weights<L1, PAIRWISE>* weights = nullptr)
        : W(weights),
          stack(CAPACITY),
          finny(COLOR_NB * 2 * NUM_KING_BUCKETS) {}

    void set_weights(const Weights<L1, PAIRWISE>* weights) {
        if (W == weights)
            return;
        W = weights;
        reset_finny();
    }

    void reset_finny() {
        for (auto& fe : finny) {
            fe.valid = false;
            std::memset(fe.pieces, 0, sizeof(fe.pieces));
        }
    }

    void reset(const Position& pos) {
        top = 0;
        stack[0].dirty.clear();
        stack[0].kingKey[WHITE] = king_key(pos.king_square(WHITE), WHITE);
        stack[0].kingKey[BLACK] = king_key(pos.king_square(BLACK), BLACK);
        refresh_finny(pos, 0, WHITE);
        refresh_finny(pos, 0, BLACK);
    }

    void push(const Position& pos) {
        assert(top + 1 < CAPACITY);
        ++top;
        Entry& e            = stack[top];
        e.dirty             = pos.dirty_pieces();
        e.kingKey[WHITE]    = king_key(pos.king_square(WHITE), WHITE);
        e.kingKey[BLACK]    = king_key(pos.king_square(BLACK), BLACK);
        e.computed[WHITE]   = false;
        e.computed[BLACK]   = false;
    }

    void push_null() {
        assert(top + 1 < CAPACITY);
        ++top;
        Entry&       e = stack[top];
        const Entry& p = stack[top - 1];
        e.dirty.clear();
        e.kingKey[WHITE]  = p.kingKey[WHITE];
        e.kingKey[BLACK]  = p.kingKey[BLACK];
        e.computed[WHITE] = false;
        e.computed[BLACK] = false;
    }

    void pop() {
        assert(top > 0);
        --top;
    }

    Value evaluate(const Position& pos) {
        ++stats.evalCalls;
        ensure_computed(pos);
        const Color us = pos.side_to_move();
        return evaluate_accumulators<L1, PAIRWISE>(
            stack[top].values[us], stack[top].values[~us], *W, output_bucket(pos),
            W->hasPsqt ? stack[top].psqt[us] : nullptr,
            W->hasPsqt ? stack[top].psqt[~us] : nullptr);
    }

    // Independent full rebuild from scratch for exactness verification.
    Value evaluate_full(const Position& pos) const {
        alignas(64) int16_t acc[COLOR_NB][L1];
        alignas(64) int32_t psqt[COLOR_NB][NUM_OUTPUT_BUCKETS]{};
        for (Color v : {WHITE, BLACK}) {
            std::memcpy(acc[v], W->ftBias, sizeof(acc[v]));
            const KingKey kk = king_key(pos.king_square(v), v);
            int           addIdx[32];
            int           addCount = 0;
            for (Bitboard b = pos.pieces(); b;) {
                const Square sq = pop_lsb(b);
                const Piece  pc = pos.piece_on(sq);
                addIdx[addCount++] = feature_index(pc, sq, v, kk);
            }
            vec_batch_update<L1>(acc[v], W->ftWeight.data(), addIdx, addCount, nullptr, 0);
            if (W->hasPsqt)
                psqt_batch_update(psqt[v], W->psqtWeight.data(), addIdx, addCount, nullptr, 0);
        }
        const Color us = pos.side_to_move();
        return evaluate_accumulators<L1, PAIRWISE>(
            acc[us], acc[~us], *W, output_bucket(pos),
            W->hasPsqt ? psqt[us] : nullptr,
            W->hasPsqt ? psqt[~us] : nullptr);
    }

   private:
    FinnyEntry& finny_slot(Color v, KingKey kk) {
        return finny[(int(v) * 2 + int(kk.mirror)) * NUM_KING_BUCKETS + int(kk.bucket)];
    }

    void refresh_finny(const Position& pos, int idx, Color v) {
        const KingKey kk = stack[idx].kingKey[v];
        FinnyEntry&   fe = finny_slot(v, kk);
        if (!fe.valid) {
            std::memcpy(fe.values, W->ftBias, sizeof(fe.values));
            std::memset(fe.psqt, 0, sizeof(fe.psqt));
            std::memset(fe.pieces, 0, sizeof(fe.pieces));
            fe.valid = true;
        }

        int addIdx[32], remIdx[32];
        int addCount = 0, remCount = 0;

        for (int c = 0; c < 2; ++c) {
            const Color col = Color(c);
            for (int pt = PAWN; pt <= KING; ++pt) {
                const int      slot = c * 6 + (pt - 1);
                const Bitboard cur  = pos.pieces(col, PieceType(pt));
                const Bitboard old  = fe.pieces[slot];
                if (cur == old)
                    continue;
                const Piece pc = make_piece(col, PieceType(pt));
                for (Bitboard added = cur & ~old; added;) {
                    const Square sq    = pop_lsb(added);
                    addIdx[addCount++] = feature_index(pc, sq, v, kk);
                }
                for (Bitboard removed = old & ~cur; removed;) {
                    const Square sq    = pop_lsb(removed);
                    remIdx[remCount++] = feature_index(pc, sq, v, kk);
                }
                fe.pieces[slot] = cur;
            }
        }

        if (addCount || remCount) {
            vec_batch_update<L1>(fe.values, W->ftWeight.data(), addIdx, addCount, remIdx, remCount,
                                 stack[idx].values[v]);
            if (W->hasPsqt)
                psqt_batch_update(fe.psqt, W->psqtWeight.data(), addIdx, addCount, remIdx, remCount,
                                  stack[idx].psqt[v]);
        } else {
            std::memcpy(stack[idx].values[v], fe.values, sizeof(fe.values));
            if (W->hasPsqt)
                std::memcpy(stack[idx].psqt[v], fe.psqt, sizeof(fe.psqt));
        }
        stack[idx].computed[v] = true;
        ++stats.finnyRefreshes;
        stats.finnyPieceDiffs += uint64_t(addCount + remCount);
    }

    void ensure_computed(const Position& pos) {
        const int16_t* ftBase = W->ftWeight.data();

        for (Color v : {WHITE, BLACK}) {
            if (stack[top].computed[v])
                continue;

            int  p           = top;
            bool needRefresh = false;
            while (p > 0 && !stack[p].computed[v]) {
                if (stack[p].kingKey[v] != stack[p - 1].kingKey[v]) {
                    needRefresh = true;
                    break;
                }
                --p;
            }

            // If we'd have to walk > 4 plies, a Finny refresh can be cheaper; keep threshold at 6.
            if (needRefresh || !stack[p].computed[v] || (top - p) > 6) {
                refresh_finny(pos, top, v);
                continue;
            }

            if (top - p == 1)
                ++stats.incSinglePly;
            else
                stats.incMultiPlySteps += uint64_t(top - p);

            const KingKey  kk       = stack[top].kingKey[v];
            const int32_t* psqtBase = W->hasPsqt ? W->psqtWeight.data() : nullptr;
            for (int q = p + 1; q <= top; ++q) {
                const DirtyPieces& d   = stack[q].dirty;
                int16_t*           dst = stack[q].values[v];
                const int16_t*     src = stack[q - 1].values[v];

                if (d.addCount == 0 && d.remCount == 0) {
                    std::memcpy(dst, src, sizeof(stack[q].values[v]));
                    if (psqtBase)
                        std::memcpy(stack[q].psqt[v], stack[q - 1].psqt[v], sizeof(stack[q].psqt[v]));
                } else if (d.addCount == 1 && d.remCount == 1) {
                    const int a0 = feature_index(d.addPiece[0], d.addSq[0], v, kk);
                    const int r0 = feature_index(d.remPiece[0], d.remSq[0], v, kk);
                    vec_copy_add1_sub1<L1>(dst, src, ftBase + size_t(a0) * L1,
                                           ftBase + size_t(r0) * L1);
                    if (psqtBase)
                        psqt_copy_add1_sub1(stack[q].psqt[v], stack[q - 1].psqt[v],
                                            psqtBase + size_t(a0) * NUM_OUTPUT_BUCKETS,
                                            psqtBase + size_t(r0) * NUM_OUTPUT_BUCKETS);
                } else if (d.addCount == 1 && d.remCount == 2) {
                    const int a0 = feature_index(d.addPiece[0], d.addSq[0], v, kk);
                    const int r0 = feature_index(d.remPiece[0], d.remSq[0], v, kk);
                    const int r1 = feature_index(d.remPiece[1], d.remSq[1], v, kk);
                    vec_copy_add1_sub2<L1>(dst, src, ftBase + size_t(a0) * L1,
                                           ftBase + size_t(r0) * L1, ftBase + size_t(r1) * L1);
                    if (psqtBase)
                        psqt_copy_add1_sub2(stack[q].psqt[v], stack[q - 1].psqt[v],
                                            psqtBase + size_t(a0) * NUM_OUTPUT_BUCKETS,
                                            psqtBase + size_t(r0) * NUM_OUTPUT_BUCKETS,
                                            psqtBase + size_t(r1) * NUM_OUTPUT_BUCKETS);
                } else if (d.addCount == 2 && d.remCount == 2) {
                    const int a0 = feature_index(d.addPiece[0], d.addSq[0], v, kk);
                    const int a1 = feature_index(d.addPiece[1], d.addSq[1], v, kk);
                    const int r0 = feature_index(d.remPiece[0], d.remSq[0], v, kk);
                    const int r1 = feature_index(d.remPiece[1], d.remSq[1], v, kk);
                    vec_copy_add2_sub2<L1>(dst, src, ftBase + size_t(a0) * L1,
                                           ftBase + size_t(a1) * L1, ftBase + size_t(r0) * L1,
                                           ftBase + size_t(r1) * L1);
                    if (psqtBase)
                        psqt_copy_add2_sub2(stack[q].psqt[v], stack[q - 1].psqt[v],
                                            psqtBase + size_t(a0) * NUM_OUTPUT_BUCKETS,
                                            psqtBase + size_t(a1) * NUM_OUTPUT_BUCKETS,
                                            psqtBase + size_t(r0) * NUM_OUTPUT_BUCKETS,
                                            psqtBase + size_t(r1) * NUM_OUTPUT_BUCKETS);
                } else {
                    std::memcpy(dst, src, sizeof(stack[q].values[v]));
                    int addIdx[4], remIdx[4];
                    for (uint8_t i = 0; i < d.addCount; ++i)
                        addIdx[i] = feature_index(d.addPiece[i], d.addSq[i], v, kk);
                    for (uint8_t i = 0; i < d.remCount; ++i)
                        remIdx[i] = feature_index(d.remPiece[i], d.remSq[i], v, kk);
                    vec_batch_update<L1>(dst, ftBase, addIdx, d.addCount, remIdx, d.remCount);
                    if (psqtBase) {
                        std::memcpy(stack[q].psqt[v], stack[q - 1].psqt[v], sizeof(stack[q].psqt[v]));
                        psqt_batch_update(stack[q].psqt[v], psqtBase, addIdx, d.addCount, remIdx,
                                          d.remCount);
                    }
                }
                stack[q].computed[v] = true;
            }
        }
    }
};

// Active deployed Phase 2/4 architecture: (768xKB -> L1)x2 -> 1x8 (FGN2) or -> 16 -> 32 -> 1x8 (FGN3).
constexpr int  ACTIVE_L1       = CADENZA_L1;
constexpr bool ACTIVE_PAIRWISE = true;
using ActiveWeights            = Weights<ACTIVE_L1, ACTIVE_PAIRWISE>;
using ActiveStack              = AccumStack<ACTIVE_L1, ACTIVE_PAIRWISE>;

bool                 load_model(const std::string& path, std::string& error);
bool                 loaded();
const std::string&   model_path();
const ActiveWeights& weights();
Value                evaluate_full_global(const Position& pos);

}  // namespace boring::NNUEv2

#endif  // FORGE_NNUE_V2_H

// ============================================================================
// SECTION: movegen.h
// ============================================================================
// movegen.h — pseudo-legal move generation, split by the categories the search
// actually asks for.
//
// CAPTURES and QUIETS partition the move list exactly: every capture and every
// queen promotion lands in CAPTURES, every quiet move and every under-promotion
// push lands in QUIETS. That partition is what lets MovePicker walk the stages
// without ever generating a move twice or missing one.

#ifndef BORING_MOVEGEN_H
#define BORING_MOVEGEN_H



namespace boring {

class Position;

enum GenType {
    CAPTURES,      // captures + queen promotions — the quiescence set
    QUIETS,        // everything else, including under-promotion pushes
    EVASIONS,      // legal-ish replies when in check
    NON_EVASIONS,  // CAPTURES + QUIETS, for when we are not in check
    LEGAL          // fully filtered
};

// A move plus the score the picker sorts on. Implicitly converts to Move so
// call sites that do not care about the score read naturally.
struct ExtMove {
    Move move;
    int  value;

    void operator=(Move m) { move = m; }
    operator Move() const { return move; }

    // Prevent the implicit conversion from being used where a bool is wanted.
    operator float() const = delete;
};

inline bool operator<(const ExtMove& a, const ExtMove& b) { return a.value < b.value; }

template<GenType>
ExtMove* generate(const Position& pos, ExtMove* moveList);

// Exact existence check. Common non-check positions admit a cheap proof;
// otherwise use the normal generator and legality filter, including Chess960.
bool has_legal_move(const Position& pos);

// Generates on construction; iterate it directly with a range-for.
template<GenType T>
struct MoveList {
    explicit MoveList(const Position& pos) : last(generate<T>(pos, moveList)) {}

    const ExtMove* begin() const { return moveList; }
    const ExtMove* end() const { return last; }
    size_t         size() const { return size_t(last - moveList); }

    bool contains(Move m) const { return std::find(begin(), end(), m) != end(); }

   private:
    ExtMove  moveList[MAX_MOVES];
    ExtMove* last;
};

}  // namespace boring

#endif  // BORING_MOVEGEN_H

// ============================================================================
// SECTION: tt.h
// ============================================================================
// Cadenza 4.1 — Lazy SMP multi-threaded chess engine (GPL-3.0-or-later).
// tt.h — compact 10-byte lock-free XOR-verified transposition table (3 entries per 32-byte cluster).

#ifndef BORING_TT_H
#define BORING_TT_H



namespace boring {

enum Bound : uint8_t {
    BOUND_NONE  = 0,
    BOUND_UPPER = 1,
    BOUND_LOWER = 2,
    BOUND_EXACT = BOUND_UPPER | BOUND_LOWER
};

constexpr int DEPTH_ENTRY_OFFSET = -7;
constexpr int DEPTH_QS           = 0;
constexpr int DEPTH_NONE         = -6;

struct TTEntry {
    uint16_t key16;
    uint16_t move16;
    int16_t  value16;
    int16_t  eval16;
    uint8_t  depth8;
    uint8_t  genBound8;

    Move  move() const { return Move(move16); }
    Value value() const { return Value(value16); }
    Value eval() const { return Value(eval16); }
    int   depth() const { return int(depth8) + DEPTH_ENTRY_OFFSET; }
    bool  is_pv() const { return bool(genBound8 & 0x4); }
    Bound bound() const { return Bound(genBound8 & 0x3); }

    // XOR checksum over all search-critical payload fields (excludes top 5 generation bits
    // so age refresh never invalidates concurrent readers).
    static inline uint16_t payload_xor(uint16_t m, int16_t v, int16_t ev, uint8_t d, uint8_t gb) {
        return uint16_t(m ^ uint16_t(v) ^ uint16_t(ev)
                        ^ (uint16_t(d) | (uint16_t(gb & 0x07u) << 8)));
    }

    inline TTEntry load_relaxed() const {
        TTEntry out;
        out.key16     = std::atomic_ref<uint16_t>(const_cast<uint16_t&>(key16)).load(std::memory_order_relaxed);
        out.move16    = std::atomic_ref<uint16_t>(const_cast<uint16_t&>(move16)).load(std::memory_order_relaxed);
        out.value16   = std::atomic_ref<int16_t>(const_cast<int16_t&>(value16)).load(std::memory_order_relaxed);
        out.eval16    = std::atomic_ref<int16_t>(const_cast<int16_t&>(eval16)).load(std::memory_order_relaxed);
        out.depth8    = std::atomic_ref<uint8_t>(const_cast<uint8_t&>(depth8)).load(std::memory_order_relaxed);
        out.genBound8 = std::atomic_ref<uint8_t>(const_cast<uint8_t&>(genBound8)).load(std::memory_order_relaxed);
        return out;
    }

    inline uint16_t decoded_key16() const {
        return uint16_t(key16 ^ payload_xor(move16, value16, eval16, depth8, genBound8));
    }

    bool save(Key k, Value v, bool pv, Bound b, int d, Move m, Value ev, uint8_t generation);
};

class TranspositionTable {
    static constexpr int CLUSTER_SIZE = 3;

    struct Cluster {
        TTEntry entry[CLUSTER_SIZE];
        char    padding[2];
    };
    static_assert(sizeof(Cluster) == 32, "TT cluster must be 32 bytes");

   public:
    ~TranspositionTable();

    void    resize(size_t mbSize);
    void    clear();
    void    new_search() { generation8 += GENERATION_DELTA; }
    uint8_t generation() const { return generation8; }

    TTEntry* probe(Key key, bool& found, TTEntry& outData) const;
    TTEntry* probe(Key key, bool& found) const {
        TTEntry dummy;
        return probe(key, found, dummy);
    }

    void store_eval(TTEntry* entry, Value eval);
    bool save(TTEntry* entry, Key k, Value v, bool pv, Bound b, int d, Move m,
              Value ev, uint8_t generation);

    int  hashfull() const;
    void prefetch(Key key) const;

   private:
    static constexpr unsigned GENERATION_BITS  = 3;
    static constexpr int      GENERATION_DELTA = 1 << GENERATION_BITS;
    static constexpr int      GENERATION_CYCLE = 255 + GENERATION_DELTA;
    static constexpr int      GENERATION_MASK  = (0xFF << GENERATION_BITS) & 0xFF;

    Cluster* cluster_for(Key key) const;

    size_t   clusterCount = 0;
    Cluster* table        = nullptr;
    uint8_t  generation8  = 0;
};

extern TranspositionTable TT;

}  // namespace boring

#endif  // BORING_TT_H

// ============================================================================
// SECTION: history.h
// ============================================================================
// FORGE v2 — clean single-thread chess engine (GPL-3.0-or-later).
// history.h — threat-aware butterfly history, pawn-structure history, capture
// history, continuation history, countermoves, and multi-table correction history.

#ifndef BORING_HISTORY_H
#define BORING_HISTORY_H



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

// ============================================================================
// SECTION: movepick.h
// ============================================================================
// FORGE v2 — clean single-thread chess engine (GPL-3.0-or-later).
// movepick.h — staged move picker with threat-aware and pawn-structure histories.

#ifndef BORING_MOVEPICK_H
#define BORING_MOVEPICK_H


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

// ============================================================================
// SECTION: timeman.h
// ============================================================================
// FORGE v2 — clean single-thread chess engine (GPL-3.0-or-later).
// timeman.h — search limits and time allocation.

#ifndef BORING_TIMEMAN_H
#define BORING_TIMEMAN_H



namespace boring {

using TimePoint = int64_t;  // milliseconds

inline TimePoint now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

struct LimitsType {
    std::vector<Move> searchmoves;
    TimePoint         time[COLOR_NB] = {0, 0};
    TimePoint         inc[COLOR_NB]  = {0, 0};
    TimePoint         movetime       = 0;
    TimePoint         startTime      = 0;
    int               movestogo      = 0;
    int               depth          = 0;
    int               mate           = 0;
    uint64_t          nodes          = 0;
    bool              infinite       = false;
    bool              ponder         = false;
    bool              hasOwnClock    = false;

    bool use_time_management() const {
        return !movetime && !depth && !nodes && !mate && !infinite && (time[WHITE] || time[BLACK]);
    }
};

class TimeManager {
   public:
    struct Config {
        int mtg      = 28;   // nominal moves to go in sudden-death / increment
        int incPct   = 80;   // percent of increment added to optimum budget
        int maxMul10 = 50;   // maximumTime = optimumTime * maxMul10 / 10
        int rampBase = 78;   // opening ramp start % (scales up to 100% by ply 32)
    };

    void      init(const LimitsType& limits, Color us, int ply, TimePoint moveOverhead);
    void      init(const LimitsType& limits, Color us, int ply, TimePoint moveOverhead,
                   const Config& cfg);
    TimePoint optimum() const { return optimumTime; }
    TimePoint maximum() const { return maximumTime; }
    TimePoint elapsed() const { return now_ms() - startTime; }
    TimePoint remaining() const { return clockTime; }

   private:
    TimePoint startTime   = 0;
    TimePoint clockTime   = 0;
    TimePoint optimumTime = 0;
    TimePoint maximumTime = 0;
};

}  // namespace boring

#endif  // BORING_TIMEMAN_H

// ============================================================================
// SECTION: search.h
// ============================================================================
// FORGE v2 — clean single-thread chess engine (GPL-3.0-or-later).
// search.h — public search interface and configuration.

#ifndef BORING_SEARCH_H
#define BORING_SEARCH_H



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

// ============================================================================
// SECTION: uci.h
// ============================================================================
// FORGE v2 — clean single-thread chess engine (GPL-3.0-or-later).
// uci.h — UCI protocol loop and formatting utilities.

#ifndef BORING_UCI_H
#define BORING_UCI_H



namespace boring::UCI {

constexpr int DEFAULT_HASH_MB = 64;

extern bool Chess960;

void        loop();
std::string square(Square s);
std::string move(Move m);
std::string value(Value v);
Move        to_move(const Position& pos, const std::string& str);

}  // namespace boring::UCI

#endif  // BORING_UCI_H

// ============================================================================
// SECTION: bitboard.cpp
// ============================================================================
// bitboard.cpp — one-time construction of every geometry table, including the
// magic bitboard attack tables.



namespace boring {

uint8_t SQUARE_DISTANCE[SQUARE_NB][SQUARE_NB];

Bitboard BETWEEN_BB[SQUARE_NB][SQUARE_NB];
Bitboard LINE_BB[SQUARE_NB][SQUARE_NB];
Bitboard PSEUDO_ATTACKS[PIECE_TYPE_NB][SQUARE_NB];
Bitboard PAWN_ATTACKS[COLOR_NB][SQUARE_NB];

Magic ROOK_MAGICS[SQUARE_NB];
Magic BISHOP_MAGICS[SQUARE_NB];

namespace {

// Backing store shared by all 64 per-square attack tables. The sizes are the
// well-known totals for fixed-shift fancy magics.
Bitboard ROOK_TABLE[0x19000];    // 102400 entries
Bitboard BISHOP_TABLE[0x1480];   //   5248 entries

#if !(defined(OPT_PEXT) && defined(__BMI2__))
// xorshift64* — a fixed seed keeps magic generation bit-for-bit reproducible,
// so the engine's tables are identical on every run and every machine.
class BitboardPRNG {
    uint64_t s;

    uint64_t rand64() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return s * 2685821657736338717ULL;
    }

   public:
    explicit BitboardPRNG(uint64_t seed) : s(seed) { assert(seed); }

    uint64_t rand() { return rand64(); }

    // Magic multipliers need few set bits; ANDing three draws biases towards
    // roughly 8 bits set, which is where usable magics live.
    uint64_t sparse_rand() { return rand64() & rand64() & rand64(); }
};
#endif

// True when stepping from s by `step` stays on the board without wrapping
// around an edge. The distance check is what catches the wrap.
bool safe_destination(Square s, int step) {
    const Square to = Square(int(s) + step);
    return is_ok(to) && distance(s, to) <= 2;
}

// Reference implementation of a slider: walk each ray until it leaves the board
// or hits an occupied square (which is included, as it can be captured). Slow,
// but it is only used to build the magic tables.
Bitboard sliding_attack(PieceType pt, Square sq, Bitboard occupied) {
    Bitboard attacks = 0;

    const Direction rook_dirs[4]   = {NORTH, SOUTH, EAST, WEST};
    const Direction bishop_dirs[4] = {NORTH_EAST, SOUTH_EAST, SOUTH_WEST, NORTH_WEST};
    const Direction* dirs          = (pt == ROOK) ? rook_dirs : bishop_dirs;

    for (int i = 0; i < 4; ++i) {
        const Direction d = dirs[i];
        Square          s = sq;
        while (safe_destination(s, int(d))) {
            s += d;
            attacks |= s;
            if (occupied & s)
                break;
        }
    }
    return attacks;
}

// Find a magic multiplier per square such that
//     ((occupancy & mask) * magic) >> shift
// is a collision-free index into that square's slice of `table`. Collisions
// that map to the *same* attack set are fine and are accepted (constructive
// collisions), which is why we compare against `reference` rather than
// demanding distinct indices.
void init_magics(PieceType pt, Bitboard table[], Magic magics[]) {
#if defined(OPT_PEXT) && defined(__BMI2__)
    int size = 0;
    for (Square s = SQ_A1; s <= SQ_H8; ++s) {
        const Bitboard edges =
            ((RANK_1BB | RANK_8BB) & ~rank_bb(s)) | ((FILE_ABB | FILE_HBB) & ~file_bb(s));

        Magic& m  = magics[s];
        m.mask    = sliding_attack(pt, s, 0) & ~edges;
        m.attacks = (s == SQ_A1) ? table : magics[int(s) - 1].attacks + size;

        Bitboard b = 0;
        size       = 0;
        do {
            m.attacks[m.index(b)] = sliding_attack(pt, s, b);
            ++size;
            b = (b - m.mask) & m.mask;
        } while (b);
    }
#else
    // Per-rank seeds that are known to find magics quickly on 64-bit.
    static const int seeds[RANK_NB] = {728, 10316, 55013, 32803, 12281, 15100, 16645, 255};

    Bitboard occupancy[4096], reference[4096];
    int      epoch[4096] = {};
    int      cnt = 0, size = 0;

    for (Square s = SQ_A1; s <= SQ_H8; ++s) {
        // Board edges cannot block anything a slider on s could reach beyond,
        // so they are excluded from the mask — except the edge s itself is on.
        const Bitboard edges =
            ((RANK_1BB | RANK_8BB) & ~rank_bb(s)) | ((FILE_ABB | FILE_HBB) & ~file_bb(s));

        Magic& m  = magics[s];
        m.mask    = sliding_attack(pt, s, 0) & ~edges;
        m.shift   = 64 - popcount(m.mask);
        m.attacks = (s == SQ_A1) ? table : magics[int(s) - 1].attacks + size;

        // Carry-rippler: enumerate every subset of the mask exactly once.
        Bitboard b = 0;
        size       = 0;
        do {
            occupancy[size] = b;
            reference[size] = sliding_attack(pt, s, b);
            ++size;
            b = (b - m.mask) & m.mask;
        } while (b);

        BitboardPRNG rng{uint64_t(seeds[rank_of(s)])};

        for (int i = 0; i < size;) {
            // Require the magic to spread the top byte, a cheap prefilter that
            // rejects hopeless candidates before the expensive verification.
            for (m.magic = 0; popcount((m.magic * m.mask) >> 56) < 6;)
                m.magic = rng.sparse_rand();

            // `epoch` marks which slots this candidate has written, so we can
            // reuse the table without clearing it between attempts.
            for (++cnt, i = 0; i < size; ++i) {
                const unsigned idx = m.index(occupancy[i]);

                if (epoch[idx] < cnt) {
                    epoch[idx]   = cnt;
                    m.attacks[idx] = reference[i];
                } else if (m.attacks[idx] != reference[i])
                    break;  // destructive collision — try another magic
            }
        }
    }
#endif
}

}  // namespace

void Bitboards::init() {
    for (Square s1 = SQ_A1; s1 <= SQ_H8; ++s1)
        for (Square s2 = SQ_A1; s2 <= SQ_H8; ++s2)
            SQUARE_DISTANCE[s1][s2] =
                uint8_t(std::max(distance<File>(s1, s2), distance<Rank>(s1, s2)));

    init_magics(ROOK, ROOK_TABLE, ROOK_MAGICS);
    init_magics(BISHOP, BISHOP_TABLE, BISHOP_MAGICS);

    for (Square s = SQ_A1; s <= SQ_H8; ++s) {
        PAWN_ATTACKS[WHITE][s] = pawn_attacks_bb<WHITE>(square_bb(s));
        PAWN_ATTACKS[BLACK][s] = pawn_attacks_bb<BLACK>(square_bb(s));

        for (int step : {-17, -15, -10, -6, 6, 10, 15, 17})
            if (safe_destination(s, step))
                PSEUDO_ATTACKS[KNIGHT][s] |= Square(int(s) + step);

        for (int step : {-9, -8, -7, -1, 1, 7, 8, 9})
            if (safe_destination(s, step))
                PSEUDO_ATTACKS[KING][s] |= Square(int(s) + step);

        PSEUDO_ATTACKS[BISHOP][s] = attacks_bb<BISHOP>(s, 0);
        PSEUDO_ATTACKS[ROOK][s]   = attacks_bb<ROOK>(s, 0);
        PSEUDO_ATTACKS[QUEEN][s]  = PSEUDO_ATTACKS[BISHOP][s] | PSEUDO_ATTACKS[ROOK][s];

        for (PieceType pt : {BISHOP, ROOK})
            for (Square s2 = SQ_A1; s2 <= SQ_H8; ++s2) {
                if (PSEUDO_ATTACKS[pt][s] & s2) {
                    LINE_BB[s][s2] = (attacks_bb(pt, s, 0) & attacks_bb(pt, s2, 0)) | s | s2;
                    BETWEEN_BB[s][s2] =
                        attacks_bb(pt, s, square_bb(s2)) & attacks_bb(pt, s2, square_bb(s));
                }
            }

        // BETWEEN_BB always includes the destination. For an aligned pair that
        // makes it "block the ray or capture the piece on s2", which is exactly
        // the target mask a check evasion needs; for an unaligned pair it
        // degrades to just s2, which is still the correct answer there.
        for (Square s2 = SQ_A1; s2 <= SQ_H8; ++s2)
            BETWEEN_BB[s][s2] |= s2;
    }
}

std::string Bitboards::pretty(Bitboard b) {
    std::string s = "+---+---+---+---+---+---+---+---+\n";

    for (Rank r = RANK_8; r >= RANK_1; --r) {
        for (File f = FILE_A; f <= FILE_H; ++f)
            s += (b & make_square(f, r)) ? "| X " : "|   ";

        s += "| " + std::to_string(1 + int(r)) + "\n+---+---+---+---+---+---+---+---+\n";
    }
    s += "  a   b   c   d   e   f   g   h\n";

    return s;
}

}  // namespace boring

// ============================================================================
// SECTION: position.cpp
// ============================================================================
// FORGE v2 — clean single-thread chess engine (GPL-3.0-or-later).
// position.cpp — board execution, legality, SEE, and repetition tracking.




namespace boring {

const std::string StartFEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

namespace Zobrist {
Key PSQ[PIECE_NB][SQUARE_NB];
Key EN_PASSANT[FILE_NB];
Key CASTLING[CASTLING_RIGHTS_NB];
Key SIDE;
}  // namespace Zobrist

namespace {

constexpr std::string_view PIECE_TO_CHAR = " PNBRQK  pnbrqk";

class PRNG {
    uint64_t s;

   public:
    explicit PRNG(uint64_t seed) : s(seed) { assert(seed); }

    uint64_t rand() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return s * 2685821657736338717ULL;
    }
};

}  // namespace

void Position::init() {
    PRNG rng(1070372ULL);

    for (Piece pc : {W_PAWN, W_KNIGHT, W_BISHOP, W_ROOK, W_QUEEN, W_KING, B_PAWN, B_KNIGHT,
                     B_BISHOP, B_ROOK, B_QUEEN, B_KING})
        for (Square s = SQ_A1; s <= SQ_H8; ++s)
            Zobrist::PSQ[pc][s] = rng.rand();

    for (File f = FILE_A; f <= FILE_H; ++f)
        Zobrist::EN_PASSANT[f] = rng.rand();

    Key rightKey[4];
    for (int i = 0; i < 4; ++i)
        rightKey[i] = rng.rand();
    for (int cr = 0; cr < CASTLING_RIGHTS_NB; ++cr) {
        Zobrist::CASTLING[cr] = 0;
        for (int i = 0; i < 4; ++i)
            if (cr & (1 << i))
                Zobrist::CASTLING[cr] ^= rightKey[i];
    }

    Zobrist::SIDE = rng.rand();
}

// ------------------------------------------------------------------ setup

Position& Position::set(const std::string& fenStr, StateInfo* si, bool isChess960) {
    unsigned char      token;
    Square             sq = SQ_A8;
    std::istringstream ss(fenStr);

    std::memset(this, 0, sizeof(Position));
    st       = si;
    *st      = StateInfo{};
    chess960 = isChess960;

    ss >> std::noskipws;

    while ((ss >> token) && !isspace(token)) {
        if (isdigit(token))
            sq += (token - '0') * EAST;
        else if (token == '/')
            sq += 2 * SOUTH;
        else {
            const size_t idx = PIECE_TO_CHAR.find(token);
            if (idx != std::string_view::npos) {
                put_piece(Piece(idx), sq);
                ++sq;
            }
        }
    }

    ss >> token;
    sideToMove = (token == 'w' ? WHITE : BLACK);
    ss >> token;

    while ((ss >> token) && !isspace(token)) {
        const Color c    = std::islower(token) ? BLACK : WHITE;
        const Piece rook = make_piece(c, ROOK);
        const char  t    = char(std::toupper(token));

        Square rsq;
        if (t == 'K')
            for (rsq = relative_square(c, SQ_H1); piece_on(rsq) != rook; --rsq) {}
        else if (t == 'Q')
            for (rsq = relative_square(c, SQ_A1); piece_on(rsq) != rook; ++rsq) {}
        else if (t >= 'A' && t <= 'H')
            rsq = make_square(File(t - 'A'), relative_rank(c, RANK_1));
        else
            continue;

        set_castling_right(c, rsq);
    }

    st->epSquare = SQ_NONE;
    unsigned char col, row;
    if (((ss >> col) && (col >= 'a' && col <= 'h')) && ((ss >> row) && (row == '3' || row == '6'))) {
        st->epSquare = make_square(File(col - 'a'), Rank(row - '1'));

        const Color them = ~sideToMove;
        if (!(attackers_to(st->epSquare) & pieces(sideToMove, PAWN))
            || !(pieces(them, PAWN) & (st->epSquare + pawn_push(them)))
            || (pieces() & (square_bb(st->epSquare) | (st->epSquare + pawn_push(sideToMove)))))
            st->epSquare = SQ_NONE;
    }

    int halfmove = 0, fullmove = 1;
    ss >> std::skipws >> halfmove >> fullmove;
    if (ss.fail()) {
        halfmove = 0;
        fullmove = 1;
    }
    st->rule50 = halfmove;
    gamePly    = std::max(2 * (fullmove - 1), 0) + (sideToMove == BLACK);

    set_state();
    assert(pos_is_ok());
    return *this;
}

void Position::set_state() const {
    st->key = st->pawnKey = st->minorPieceKey = 0;
    st->nonPawnKey[WHITE] = st->nonPawnKey[BLACK] = 0;
    st->nonPawnMaterial[WHITE] = st->nonPawnMaterial[BLACK] = VALUE_ZERO;
    st->checkersBB    = attackers_to(king_square(sideToMove)) & pieces(~sideToMove);
    st->repetition    = 0;
    st->pliesFromNull = 0;
    st->previous      = nullptr;
    st->capturedPiece = NO_PIECE;
    st->dirty.clear();

    set_check_info();

    for (Bitboard b = pieces(); b;) {
        const Square s  = pop_lsb(b);
        const Piece  pc = piece_on(s);

        st->key ^= Zobrist::PSQ[pc][s];

        if (type_of(pc) == PAWN)
            st->pawnKey ^= Zobrist::PSQ[pc][s];
        else {
            st->nonPawnKey[color_of(pc)] ^= Zobrist::PSQ[pc][s];
            if (type_of(pc) == KNIGHT || type_of(pc) == BISHOP)
                st->minorPieceKey ^= Zobrist::PSQ[pc][s];
            if (type_of(pc) != KING)
                st->nonPawnMaterial[color_of(pc)] += SEE_PIECE_VALUE[type_of(pc)];
        }
    }

    if (st->epSquare != SQ_NONE)
        st->key ^= Zobrist::EN_PASSANT[file_of(st->epSquare)];

    if (sideToMove == BLACK)
        st->key ^= Zobrist::SIDE;

    st->key ^= Zobrist::CASTLING[st->castlingRights];
    st->repetitionKey = compute_repetition_key();
}

void Position::set_castling_right(Color c, Square rfrom) {
    const Square         kfrom = king_square(c);
    const CastlingRights cr    = c & (kfrom < rfrom ? KING_SIDE : QUEEN_SIDE);

    st->castlingRights |= cr;
    castlingRightsMask[kfrom] |= cr;
    castlingRightsMask[rfrom] |= cr;
    castlingRookSquare[cr] = rfrom;

    const Square kto = castling_king_to(c, cr & KING_SIDE);
    const Square rto = castling_rook_to(c, cr & KING_SIDE);

    castlingPath[cr] = (BETWEEN_BB[rfrom][rto] | BETWEEN_BB[kfrom][kto])
                     & ~(square_bb(kfrom) | square_bb(rfrom));
}

std::string Position::fen() const {
    std::ostringstream ss;

    for (Rank r = RANK_8; r >= RANK_1; --r) {
        for (File f = FILE_A; f <= FILE_H; ++f) {
            int emptyCnt = 0;
            while (f <= FILE_H && empty(make_square(f, r))) {
                ++emptyCnt;
                ++f;
            }
            if (emptyCnt)
                ss << emptyCnt;
            if (f <= FILE_H)
                ss << PIECE_TO_CHAR[piece_on(make_square(f, r))];
        }
        if (r > RANK_1)
            ss << '/';
    }

    ss << (sideToMove == WHITE ? " w " : " b ");

    if (can_castle(WHITE_OO))
        ss << (chess960 ? char('A' + file_of(castling_rook_square(WHITE_OO))) : 'K');
    if (can_castle(WHITE_OOO))
        ss << (chess960 ? char('A' + file_of(castling_rook_square(WHITE_OOO))) : 'Q');
    if (can_castle(BLACK_OO))
        ss << (chess960 ? char('a' + file_of(castling_rook_square(BLACK_OO))) : 'k');
    if (can_castle(BLACK_OOO))
        ss << (chess960 ? char('a' + file_of(castling_rook_square(BLACK_OOO))) : 'q');
    if (!st->castlingRights)
        ss << '-';

    ss << ' ';
    if (st->epSquare == SQ_NONE)
        ss << '-';
    else
        ss << char('a' + file_of(st->epSquare)) << char('1' + rank_of(st->epSquare));

    ss << ' ' << st->rule50 << ' ' << (1 + (gamePly - (sideToMove == BLACK)) / 2);
    return ss.str();
}

// ------------------------------------------------------- attacks and pins

Bitboard Position::attackers_to(Square s, Bitboard occupied) const {
    return (pawn_attacks_bb(BLACK, s) & pieces(WHITE, PAWN))
         | (pawn_attacks_bb(WHITE, s) & pieces(BLACK, PAWN))
         | (attacks_bb<KNIGHT>(s) & pieces(KNIGHT))
         | (attacks_bb<ROOK>(s, occupied) & pieces(ROOK, QUEEN))
         | (attacks_bb<BISHOP>(s, occupied) & pieces(BISHOP, QUEEN))
         | (attacks_bb<KING>(s) & pieces(KING));
}

Bitboard Position::slider_blockers(Bitboard sliders, Square s, Bitboard& pinners) const {
    Bitboard blockers = 0;
    pinners           = 0;

    Bitboard snipers = ((attacks_bb<ROOK>(s, 0) & pieces(QUEEN, ROOK))
                        | (attacks_bb<BISHOP>(s, 0) & pieces(QUEEN, BISHOP)))
                     & sliders;
    const Bitboard occupancy = pieces() ^ snipers;

    while (snipers) {
        const Square   sniperSq = pop_lsb(snipers);
        const Bitboard b        = BETWEEN_BB[s][sniperSq] & occupancy;

        if (b && !more_than_one(b)) {
            blockers |= b;
            if (b & pieces(color_of(piece_on(s))))
                pinners |= sniperSq;
        }
    }
    return blockers;
}

void Position::set_check_squares() const {
    const Square ksq = king_square(~sideToMove);

    st->checkSquares[PAWN]   = pawn_attacks_bb(~sideToMove, ksq);
    st->checkSquares[KNIGHT] = attacks_bb<KNIGHT>(ksq);
    st->checkSquares[BISHOP] = attacks_bb<BISHOP>(ksq, pieces());
    st->checkSquares[ROOK]   = attacks_bb<ROOK>(ksq, pieces());
    st->checkSquares[QUEEN]  = st->checkSquares[BISHOP] | st->checkSquares[ROOK];
    st->checkSquares[KING]   = 0;
}

void Position::set_check_info() const {
    st->blockersForKing[WHITE] =
        slider_blockers(pieces(BLACK), king_square(WHITE), st->pinners[BLACK]);
    st->blockersForKing[BLACK] =
        slider_blockers(pieces(WHITE), king_square(BLACK), st->pinners[WHITE]);
    set_check_squares();
}

// ------------------------------------------------------- move properties

bool Position::legal(Move m) const {
    assert(is_ok(m));

    const Color  us   = sideToMove;
    const Square from = from_sq(m);
    const Square to   = to_sq(m);

    assert(color_of(moved_piece(m)) == us);
    assert(piece_on(king_square(us)) == make_piece(us, KING));

    if (type_of(m) == EN_PASSANT) {
        const Square   ksq      = king_square(us);
        const Square   capsq    = to - pawn_push(us);
        const Bitboard occupied = (pieces() ^ from ^ capsq) | to;

        return !(attacks_bb<ROOK>(ksq, occupied) & pieces(~us, QUEEN, ROOK))
            && !(attacks_bb<BISHOP>(ksq, occupied) & pieces(~us, QUEEN, BISHOP));
    }

    if (type_of(m) == CASTLING) {
        const Square    kto  = castling_king_to(us, to > from);
        const Direction step = (kto > from) ? WEST : EAST;

        for (Square s = kto; s != from; s += step)
            if (attackers_to(s) & pieces(~us))
                return false;

        return !chess960 || !(blockers_for_king(us) & to);
    }

    if (type_of(piece_on(from)) == KING)
        return !(attackers_to(to, pieces() ^ from) & pieces(~us));

    return !(blockers_for_king(us) & from) || aligned(from, to, king_square(us));
}

bool Position::pseudo_legal(Move m) const {
    const Color  us   = sideToMove;
    const Square from = from_sq(m);
    const Square to   = to_sq(m);
    const Piece  pc   = moved_piece(m);

    if (!is_ok(m))
        return false;

    if (type_of(m) != NORMAL)
        return MoveList<LEGAL>(*this).contains(m);

    if (pc == NO_PIECE || color_of(pc) != us)
        return false;

    if (pieces(us) & to)
        return false;

    if (type_of(pc) == PAWN) {
        if ((RANK_8BB | RANK_1BB) & to)
            return false;

        const Direction up = pawn_push(us);

        const bool isCapture  = bool(pawn_attacks_bb(us, from) & pieces(~us) & to);
        const bool single     = (from + up == to) && empty(to);
        const bool doublePush = (from + up + up == to) && relative_rank(us, from) == RANK_2
                             && empty(to) && empty(from + up);

        if (!isCapture && !single && !doublePush)
            return false;
    } else if (!(attacks_bb(type_of(pc), from, pieces()) & to))
        return false;

    if (checkers()) {
        if (type_of(pc) != KING) {
            if (more_than_one(checkers()))
                return false;
            if (!(BETWEEN_BB[king_square(us)][lsb(checkers())] & to))
                return false;
        } else if (attackers_to(to, pieces() ^ from) & pieces(~us))
            return false;
    }

    return true;
}

bool Position::gives_check(Move m) const {
    assert(is_ok(m));
    assert(color_of(moved_piece(m)) == sideToMove);

    const Square from = from_sq(m);
    const Square to   = to_sq(m);
    const Square ksq  = king_square(~sideToMove);

    if (check_squares(type_of(piece_on(from))) & to)
        return true;

    if ((blockers_for_king(~sideToMove) & from) && !aligned(from, to, ksq))
        return true;

    switch (type_of(m)) {
    case NORMAL:
        return false;

    case PROMOTION:
        return bool(attacks_bb(promotion_type(m), to, pieces() ^ from) & ksq);

    case EN_PASSANT: {
        const Square   capsq    = make_square(file_of(to), rank_of(from));
        const Bitboard occupied = (pieces() ^ from ^ capsq) | to;

        return bool((attacks_bb<ROOK>(ksq, occupied) & pieces(sideToMove, QUEEN, ROOK))
                    | (attacks_bb<BISHOP>(ksq, occupied) & pieces(sideToMove, QUEEN, BISHOP)));
    }

    default: {
        const bool     kingSide = to > from;
        const Square   rto      = castling_rook_to(sideToMove, kingSide);
        const Square   kto      = castling_king_to(sideToMove, kingSide);
        const Bitboard occupied = (pieces() ^ from ^ to) | rto | kto;

        return bool(attacks_bb<ROOK>(rto, occupied) & ksq);
    }
    }
}

// ------------------------------------------------------ doing and undoing

template<bool Do>
void Position::do_castling(Color us, Square from, Square& to, Square& rfrom, Square& rto) {
    const bool kingSide = to > from;

    rfrom = to;
    rto   = castling_rook_to(us, kingSide);
    to    = castling_king_to(us, kingSide);

    remove_piece(Do ? from : to);
    remove_piece(Do ? rfrom : rto);

    put_piece(make_piece(us, KING), Do ? to : from);
    put_piece(make_piece(us, ROOK), Do ? rto : rfrom);
}

Key Position::key_after(Move m) const {
    const Square from     = from_sq(m), to = to_sq(m);
    const Piece  pc       = piece_on(from);
    const bool   ep       = type_of(m) == EN_PASSANT;
    const Square capsq    = ep ? Square(to - pawn_push(sideToMove)) : to;
    const Piece  captured = ep ? make_piece(~sideToMove, PAWN) : piece_on(capsq);

    Key k = st->key ^ Zobrist::SIDE;
    if (captured != NO_PIECE)
        k ^= Zobrist::PSQ[captured][capsq];
    return k ^ Zobrist::PSQ[pc][to] ^ Zobrist::PSQ[pc][from];
}

void Position::do_move(Move m, StateInfo& newSt, bool givesCheck) {
    assert(is_ok(m));
    assert(&newSt != st);

    Key k = st->key ^ Zobrist::SIDE;

    newSt.pawnKey                = st->pawnKey;
    newSt.minorPieceKey          = st->minorPieceKey;
    newSt.nonPawnKey[WHITE]      = st->nonPawnKey[WHITE];
    newSt.nonPawnKey[BLACK]      = st->nonPawnKey[BLACK];
    newSt.nonPawnMaterial[WHITE] = st->nonPawnMaterial[WHITE];
    newSt.nonPawnMaterial[BLACK] = st->nonPawnMaterial[BLACK];
    newSt.castlingRights         = st->castlingRights;
    newSt.rule50                 = st->rule50;
    newSt.pliesFromNull          = st->pliesFromNull;
    newSt.epSquare               = st->epSquare;
    newSt.dirty.clear();

    newSt.previous = st;
    st             = &newSt;

    ++gamePly;
    ++st->rule50;
    ++st->pliesFromNull;

    const Color  us   = sideToMove;
    const Color  them = ~us;
    const Square from = from_sq(m);
    Square       to   = to_sq(m);

    const Piece pc       = piece_on(from);
    Piece       captured = (type_of(m) == EN_PASSANT) ? make_piece(them, PAWN) : piece_on(to);

    assert(color_of(pc) == us);
    assert(captured == NO_PIECE || color_of(captured) == them || type_of(m) == CASTLING);

    if (type_of(m) == CASTLING) {
        Square      rfrom, rto;
        const Piece rook = make_piece(us, ROOK);

        do_castling<true>(us, from, to, rfrom, rto);

        st->dirty.remove(pc, from);
        st->dirty.remove(rook, rfrom);
        st->dirty.add(pc, to);
        st->dirty.add(rook, rto);

        k ^= Zobrist::PSQ[rook][rfrom] ^ Zobrist::PSQ[rook][rto];
        st->nonPawnKey[us] ^= Zobrist::PSQ[rook][rfrom] ^ Zobrist::PSQ[rook][rto];

        captured = NO_PIECE;
    }

    if (captured) {
        Square capsq = to;

        if (type_of(captured) == PAWN) {
            if (type_of(m) == EN_PASSANT)
                capsq -= pawn_push(us);
            st->pawnKey ^= Zobrist::PSQ[captured][capsq];
        } else {
            st->nonPawnKey[them] ^= Zobrist::PSQ[captured][capsq];
            if (type_of(captured) == KNIGHT || type_of(captured) == BISHOP)
                st->minorPieceKey ^= Zobrist::PSQ[captured][capsq];
            st->nonPawnMaterial[them] -= SEE_PIECE_VALUE[type_of(captured)];
        }

        st->dirty.remove(captured, capsq);
        remove_piece(capsq);

        k ^= Zobrist::PSQ[captured][capsq];
        st->rule50 = 0;
    }

    k ^= Zobrist::PSQ[pc][from] ^ Zobrist::PSQ[pc][to];
    if (type_of(pc) != PAWN) {
        st->nonPawnKey[us] ^= Zobrist::PSQ[pc][from] ^ Zobrist::PSQ[pc][to];
        if (type_of(pc) == KNIGHT || type_of(pc) == BISHOP)
            st->minorPieceKey ^= Zobrist::PSQ[pc][from] ^ Zobrist::PSQ[pc][to];
    }

    if (st->epSquare != SQ_NONE) {
        k ^= Zobrist::EN_PASSANT[file_of(st->epSquare)];
        st->epSquare = SQ_NONE;
    }

    if (st->castlingRights && (castlingRightsMask[from] | castlingRightsMask[to])) {
        k ^= Zobrist::CASTLING[st->castlingRights];
        st->castlingRights &= ~(castlingRightsMask[from] | castlingRightsMask[to]);
        k ^= Zobrist::CASTLING[st->castlingRights];
    }

    if (type_of(m) != CASTLING) {
        move_piece(from, to);
        st->dirty.remove(pc, from);
        if (type_of(m) != PROMOTION)
            st->dirty.add(pc, to);
    }

    if (type_of(pc) == PAWN) {
        if ((int(to) ^ int(from)) == 16
            && (pawn_attacks_bb(us, to - pawn_push(us)) & pieces(them, PAWN))) {
            st->epSquare = to - pawn_push(us);
            k ^= Zobrist::EN_PASSANT[file_of(st->epSquare)];
        } else if (type_of(m) == PROMOTION) {
            const PieceType promo      = promotion_type(m);
            const Piece     promoPiece = make_piece(us, promo);

            remove_piece(to);
            put_piece(promoPiece, to);
            st->dirty.add(promoPiece, to);

            k ^= Zobrist::PSQ[pc][to] ^ Zobrist::PSQ[promoPiece][to];
            st->pawnKey ^= Zobrist::PSQ[pc][to];
            st->nonPawnMaterial[us] += SEE_PIECE_VALUE[promo];
            st->nonPawnKey[us] ^= Zobrist::PSQ[promoPiece][to];
            if (promo == KNIGHT || promo == BISHOP)
                st->minorPieceKey ^= Zobrist::PSQ[promoPiece][to];
        }

        st->pawnKey ^= Zobrist::PSQ[pc][from] ^ Zobrist::PSQ[pc][to];
        st->rule50 = 0;
    }

    st->capturedPiece = captured;
    st->key           = k;

    sideToMove = ~sideToMove;
    set_check_info();
    st->checkersBB =
        givesCheck ? attackers_to(king_square(sideToMove)) & pieces(~sideToMove) : Bitboard(0);
    st->repetitionKey = compute_repetition_key();

    st->repetition = 0;
    const int end  = std::min(st->rule50, st->pliesFromNull);
    if (end >= 4) {
        StateInfo* stp = st->previous->previous;
        for (int i = 4; i <= end; i += 2) {
            stp = stp->previous->previous;
            if (stp->repetitionKey == st->repetitionKey) {
                st->repetition = stp->repetition ? -i : i;
                break;
            }
        }
    }

    assert(pos_is_ok());
}

void Position::undo_move(Move m) {
    assert(is_ok(m));

    sideToMove = ~sideToMove;

    const Color  us   = sideToMove;
    const Square from = from_sq(m);
    Square       to   = to_sq(m);

    if (type_of(m) == PROMOTION) {
        remove_piece(to);
        put_piece(make_piece(us, PAWN), to);
    }

    if (type_of(m) == CASTLING) {
        Square rfrom, rto;
        do_castling<false>(us, from, to, rfrom, rto);
    } else {
        move_piece(to, from);

        if (st->capturedPiece) {
            Square capsq = to;
            if (type_of(m) == EN_PASSANT)
                capsq -= pawn_push(us);
            put_piece(st->capturedPiece, capsq);
        }
    }

    st = st->previous;
    --gamePly;

    assert(pos_is_ok());
}

void Position::do_null_move(StateInfo& newSt) {
    assert(!checkers());
    assert(&newSt != st);

    newSt          = *st;
    newSt.previous = st;
    newSt.dirty.clear();
    st             = &newSt;

    if (st->epSquare != SQ_NONE) {
        st->key ^= Zobrist::EN_PASSANT[file_of(st->epSquare)];
        st->epSquare = SQ_NONE;
    }

    st->key ^= Zobrist::SIDE;
    ++st->rule50;
    st->pliesFromNull = 0;

    sideToMove = ~sideToMove;
    set_check_squares();

    st->repetition    = 0;
    st->repetitionKey = st->key;

    assert(pos_is_ok());
}

void Position::undo_null_move() {
    assert(!checkers());
    st         = st->previous;
    sideToMove = ~sideToMove;
}

// ------------------------------------------------ static exchange evaluation

bool Position::see_ge(Move m, int threshold) const {
    assert(is_ok(m));

    const MoveType moveType = type_of(m);
    const Square   from     = from_sq(m);
    const Square   to       = to_sq(m);

    int      swap;
    Bitboard occupied;

    if (moveType == NORMAL) {
        swap = SEE_PIECE_VALUE[type_of(piece_on(to))] - threshold;
        if (swap < 0)
            return false;
        swap = SEE_PIECE_VALUE[type_of(piece_on(from))] - swap;
        if (swap <= 0)
            return true;
        occupied = (pieces() ^ from) | to;
    } else {
        if (moveType == CASTLING)
            return VALUE_ZERO >= threshold;

        const PieceType victim   = moveType == EN_PASSANT ? PAWN : type_of(piece_on(to));
        const PieceType occupant = moveType == PROMOTION ? promotion_type(m)
                                                         : type_of(piece_on(from));
        int gain = SEE_PIECE_VALUE[victim];
        if (moveType == PROMOTION)
            gain += SEE_PIECE_VALUE[occupant] - SEE_PIECE_VALUE[PAWN];
        swap = gain - threshold;
        if (swap < 0)
            return false;
        swap = SEE_PIECE_VALUE[occupant] - swap;
        if (swap <= 0)
            return true;
        occupied = pieces() ^ from;
        if (moveType == EN_PASSANT)
            occupied ^= to - pawn_push(sideToMove);
        occupied |= to;
    }

    Color    stm       = sideToMove;
    Bitboard attackers = attackers_to(to, occupied);
    Bitboard stmAttackers, bb;
    int      res = 1;

    while (true) {
        stm = ~stm;
        attackers &= occupied;

        if (!(stmAttackers = attackers & pieces(stm)))
            break;

        if (pinners(~stm) & occupied) {
            stmAttackers &= ~blockers_for_king(stm);
            if (!stmAttackers)
                break;
        }

        res ^= 1;

        if ((bb = stmAttackers & pieces(PAWN))) {
            if ((swap = SEE_PIECE_VALUE[PAWN] - swap) < res)
                break;
            occupied ^= least_significant_square_bb(bb);
            attackers |= attacks_bb<BISHOP>(to, occupied) & pieces(BISHOP, QUEEN);
        } else if ((bb = stmAttackers & pieces(KNIGHT))) {
            if ((swap = SEE_PIECE_VALUE[KNIGHT] - swap) < res)
                break;
            occupied ^= least_significant_square_bb(bb);
        } else if ((bb = stmAttackers & pieces(BISHOP))) {
            if ((swap = SEE_PIECE_VALUE[BISHOP] - swap) < res)
                break;
            occupied ^= least_significant_square_bb(bb);
            attackers |= attacks_bb<BISHOP>(to, occupied) & pieces(BISHOP, QUEEN);
        } else if ((bb = stmAttackers & pieces(ROOK))) {
            if ((swap = SEE_PIECE_VALUE[ROOK] - swap) < res)
                break;
            occupied ^= least_significant_square_bb(bb);
            attackers |= attacks_bb<ROOK>(to, occupied) & pieces(ROOK, QUEEN);
        } else if ((bb = stmAttackers & pieces(QUEEN))) {
            if ((swap = SEE_PIECE_VALUE[QUEEN] - swap) < res)
                break;
            occupied ^= least_significant_square_bb(bb);
            attackers |= (attacks_bb<BISHOP>(to, occupied) & pieces(BISHOP, QUEEN))
                       | (attacks_bb<ROOK>(to, occupied) & pieces(ROOK, QUEEN));
        } else
            return (attackers & ~pieces(stm)) ? bool(res ^ 1) : bool(res);
    }

    return bool(res);
}

// ---------------------------------------------------------------- draws

bool Position::is_draw(int ply) const {
    if (!pieces(PAWN, ROOK, QUEEN)) {
        const Bitboard minors = pieces(KNIGHT, BISHOP);
        if (!more_than_one(minors))
            return true;
        constexpr Bitboard dark = 0xAA55AA55AA55AA55ULL;
        if (!pieces(KNIGHT) && (!(minors & dark) || !(minors & ~dark)))
            return true;
    }

    if (st->rule50 > 99 && (!checkers() || MoveList<LEGAL>(*this).size()))
        return true;

    return st->repetition && st->repetition < ply;
}

bool Position::has_repeated() const {
    const StateInfo* stc = st;
    int              end = std::min(st->rule50, st->pliesFromNull);

    while (end-- >= 4) {
        if (stc->repetition)
            return true;
        stc = stc->previous;
    }
    return false;
}

// ------------------------------------------------------------- debugging

Key Position::compute_key() const {
    Key k = 0;

    for (Bitboard b = pieces(); b;) {
        const Square s = pop_lsb(b);
        k ^= Zobrist::PSQ[piece_on(s)][s];
    }

    if (st->epSquare != SQ_NONE)
        k ^= Zobrist::EN_PASSANT[file_of(st->epSquare)];
    if (sideToMove == BLACK)
        k ^= Zobrist::SIDE;

    return k ^ Zobrist::CASTLING[st->castlingRights];
}

Key Position::compute_repetition_key() const {
    if (st->epSquare == SQ_NONE)
        return st->key;

    const Color  us = sideToMove, them = ~us;
    const Square ep = st->epSquare, captured = ep - pawn_push(us);
    Bitboard     candidates = pawn_attacks_bb(them, ep) & pieces(us, PAWN);
    while (candidates) {
        const Square   from     = pop_lsb(candidates);
        const Bitboard occupied = (pieces() ^ from ^ captured) | ep;
        if (!(attackers_to(king_square(us), occupied) & (pieces(them) ^ captured)))
            return st->key;
    }
    return st->key ^ Zobrist::EN_PASSANT[file_of(ep)];
}

Key Position::compute_pawn_key() const {
    Key k = 0;
    for (Bitboard b = pieces(PAWN); b;) {
        const Square s = pop_lsb(b);
        k ^= Zobrist::PSQ[piece_on(s)][s];
    }
    return k;
}

Key Position::compute_minor_piece_key() const {
    Key k = 0;
    for (Bitboard b = pieces(KNIGHT, BISHOP); b;) {
        const Square s = pop_lsb(b);
        k ^= Zobrist::PSQ[piece_on(s)][s];
    }
    return k;
}

Key Position::compute_non_pawn_key(Color c) const {
    Key k = 0;
    for (Bitboard b = pieces(c) & ~pieces(PAWN); b;) {
        const Square s = pop_lsb(b);
        k ^= Zobrist::PSQ[piece_on(s)][s];
    }
    return k;
}

bool Position::pos_is_ok() const {
    if (piece_on(king_square(WHITE)) != W_KING || piece_on(king_square(BLACK)) != B_KING)
        return false;

    if (count<KING>(WHITE) != 1 || count<KING>(BLACK) != 1)
        return false;

    if (attackers_to(king_square(~sideToMove)) & pieces(sideToMove))
        return false;

    if (pieces(PAWN) & (RANK_1BB | RANK_8BB))
        return false;

    if ((pieces(WHITE) & pieces(BLACK)) || (pieces(WHITE) | pieces(BLACK)) != pieces())
        return false;

    for (PieceType p1 = PAWN; p1 <= KING; ++p1)
        for (PieceType p2 = PieceType(int(p1) + 1); p2 <= KING; ++p2)
            if (pieces(p1) & pieces(p2))
                return false;

    if (st->key != compute_key() || st->repetitionKey != compute_repetition_key()
        || st->pawnKey != compute_pawn_key()
        || st->minorPieceKey != compute_minor_piece_key()
        || st->nonPawnKey[WHITE] != compute_non_pawn_key(WHITE)
        || st->nonPawnKey[BLACK] != compute_non_pawn_key(BLACK))
        return false;

    return true;
}

void Position::clone_into(Position& dst, std::vector<StateInfo>& storage) const {
    std::vector<const StateInfo*> chain;
    for (const StateInfo* p = st; p != nullptr; p = p->previous)
        chain.push_back(p);

    storage.clear();
    storage.reserve(chain.size());
    for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
        storage.push_back(**it);
        storage.back().previous = storage.size() > 1 ? &storage[storage.size() - 2] : nullptr;
    }

    std::memcpy(dst.board, board, sizeof(board));
    std::memcpy(dst.byTypeBB, byTypeBB, sizeof(byTypeBB));
    std::memcpy(dst.byColorBB, byColorBB, sizeof(byColorBB));
    std::memcpy(dst.pieceCount, pieceCount, sizeof(pieceCount));
    std::memcpy(dst.castlingRightsMask, castlingRightsMask, sizeof(castlingRightsMask));
    std::memcpy(dst.castlingRookSquare, castlingRookSquare, sizeof(castlingRookSquare));
    std::memcpy(dst.castlingPath, castlingPath, sizeof(castlingPath));
    dst.chess960   = chess960;
    dst.sideToMove = sideToMove;
    dst.gamePly    = gamePly;
    dst.st         = storage.empty() ? nullptr : &storage.back();
}

std::ostream& operator<<(std::ostream& os, const Position& pos) {
    os << "\n +---+---+---+---+---+---+---+---+\n";
    for (Rank r = RANK_8; r >= RANK_1; --r) {
        for (File f = FILE_A; f <= FILE_H; ++f)
            os << " | " << PIECE_TO_CHAR[pos.piece_on(make_square(f, r))];
        os << " | " << (1 + int(r)) << "\n +---+---+---+---+---+---+---+---+\n";
    }
    os << "   a   b   c   d   e   f   g   h\n";
    os << "\nFen: " << pos.fen() << "\nKey: " << std::hex << std::uppercase << pos.key()
       << std::dec << std::nouppercase << "\n";
    return os;
}

}  // namespace boring

// ============================================================================
// SECTION: movegen.cpp
// ============================================================================
// movegen.cpp — set-wise pseudo-legal move generation.
//
// Pawn moves are produced by shifting whole bitboards; every other piece is a
// loop over its squares. Nothing here checks whether a move leaves the king in
// check — that is Position::legal()'s job, and generate<LEGAL> applies it.



namespace boring {

namespace {

// Emit the promotions for a pawn arriving on `to` from direction D.
//
// Queen promotions belong to CAPTURES (they are the only promotions quiescence
// search should see). Under-promotions follow their move: a capture-promotion's
// under-promotions go with CAPTURES, a push-promotion's with QUIETS. That keeps
// the two sets disjoint and their union complete.
template<GenType Type, Direction D, bool Enemy>
ExtMove* make_promotions(ExtMove* moveList, Square to) {
    constexpr bool all = (Type == EVASIONS || Type == NON_EVASIONS);

    if constexpr (Type == CAPTURES || all)
        *moveList++ = make_move<PROMOTION>(to - D, to, QUEEN);

    if constexpr ((Type == CAPTURES && Enemy) || (Type == QUIETS && !Enemy) || all) {
        *moveList++ = make_move<PROMOTION>(to - D, to, ROOK);
        *moveList++ = make_move<PROMOTION>(to - D, to, BISHOP);
        *moveList++ = make_move<PROMOTION>(to - D, to, KNIGHT);
    }

    return moveList;
}

template<Color Us, GenType Type>
ExtMove* generate_pawn_moves(const Position& pos, ExtMove* moveList, Bitboard target) {
    constexpr Color     Them     = ~Us;
    constexpr Bitboard  TRank7BB = (Us == WHITE ? RANK_7BB : RANK_2BB);
    constexpr Bitboard  TRank3BB = (Us == WHITE ? RANK_3BB : RANK_6BB);
    constexpr Direction Up       = pawn_push(Us);
    constexpr Direction UpRight  = (Us == WHITE ? NORTH_EAST : SOUTH_WEST);
    constexpr Direction UpLeft   = (Us == WHITE ? NORTH_WEST : SOUTH_EAST);

    const Bitboard pawnsOn7    = pos.pieces(Us, PAWN) & TRank7BB;
    const Bitboard pawnsNotOn7 = pos.pieces(Us, PAWN) & ~TRank7BB;
    const Bitboard emptySquares = ~pos.pieces();

    // When in check, the only capture that helps is taking the checker.
    const Bitboard enemies = (Type == EVASIONS) ? pos.checkers() : pos.pieces(Them);

    // --- single and double pushes ---
    if constexpr (Type != CAPTURES) {
        Bitboard b1 = shift<Up>(pawnsNotOn7) & emptySquares;
        Bitboard b2 = shift<Up>(b1 & TRank3BB) & emptySquares;

        if constexpr (Type == EVASIONS) {
            // `target` is "block the check or capture the checker"; a push can
            // only ever do the former, and it is already masked to empty squares.
            b1 &= target;
            b2 &= target;
        }

        while (b1) {
            const Square to = pop_lsb(b1);
            *moveList++     = make_move(to - Up, to);
        }
        while (b2) {
            const Square to = pop_lsb(b2);
            *moveList++     = make_move(to - Up - Up, to);
        }
    }

    // --- promotions ---
    if (pawnsOn7) {
        Bitboard b1 = shift<UpRight>(pawnsOn7) & enemies;
        Bitboard b2 = shift<UpLeft>(pawnsOn7) & enemies;
        Bitboard b3 = shift<Up>(pawnsOn7) & emptySquares;

        if constexpr (Type == EVASIONS)
            b3 &= target;

        while (b1)
            moveList = make_promotions<Type, UpRight, true>(moveList, pop_lsb(b1));
        while (b2)
            moveList = make_promotions<Type, UpLeft, true>(moveList, pop_lsb(b2));
        while (b3)
            moveList = make_promotions<Type, Up, false>(moveList, pop_lsb(b3));
    }

    // --- ordinary captures and en passant ---
    if constexpr (Type != QUIETS) {
        Bitboard b1 = shift<UpRight>(pawnsNotOn7) & enemies;
        Bitboard b2 = shift<UpLeft>(pawnsNotOn7) & enemies;

        while (b1) {
            const Square to = pop_lsb(b1);
            *moveList++     = make_move(to - UpRight, to);
        }
        while (b2) {
            const Square to = pop_lsb(b2);
            *moveList++     = make_move(to - UpLeft, to);
        }

        if (pos.ep_square() != SQ_NONE) {
            const Square epSq = pos.ep_square();
            assert(rank_of(epSq) == relative_rank(Us, RANK_6));

            // When in check, capturing en passant only helps if the checker is
            // the pawn being captured. `target` covers blocking squares, which
            // en passant can also do, so test the captured pawn explicitly.
            if constexpr (Type == EVASIONS)
                if (!(enemies & (epSq - Up)))
                    return moveList;

            Bitboard b = pawn_attacks_bb(Them, epSq) & pawnsNotOn7;
            assert(b);

            while (b)
                *moveList++ = make_move<EN_PASSANT>(pop_lsb(b), epSq);
        }
    }

    return moveList;
}

template<Color Us, PieceType Pt>
ExtMove* generate_piece_moves(const Position& pos, ExtMove* moveList, Bitboard target) {
    static_assert(Pt != KING && Pt != PAWN, "kings and pawns are generated separately");

    Bitboard bb = pos.pieces(Us, Pt);

    while (bb) {
        const Square from = pop_lsb(bb);
        Bitboard     b    = attacks_bb(Pt, from, pos.pieces()) & target;

        while (b)
            *moveList++ = make_move(from, pop_lsb(b));
    }

    return moveList;
}

template<Color Us, GenType Type>
ExtMove* generate_all(const Position& pos, ExtMove* moveList) {
    const Square   ksq      = pos.king_square(Us);
    const Bitboard checkers = pos.checkers();

    // Under double check nothing but a king move can help, so skip everything
    // else rather than generating moves that all turn out to be illegal.
    const bool onlyKingMoves = (Type == EVASIONS) && more_than_one(checkers);

    Bitboard target = 0;

    if (!onlyKingMoves) {
        target = (Type == EVASIONS)     ? BETWEEN_BB[ksq][lsb(checkers)]
               : (Type == NON_EVASIONS) ? ~pos.pieces(Us)
               : (Type == CAPTURES)     ? pos.pieces(~Us)
                                        : ~pos.pieces();  // QUIETS

        moveList = generate_pawn_moves<Us, Type>(pos, moveList, target);
        moveList = generate_piece_moves<Us, KNIGHT>(pos, moveList, target);
        moveList = generate_piece_moves<Us, BISHOP>(pos, moveList, target);
        moveList = generate_piece_moves<Us, ROOK>(pos, moveList, target);
        moveList = generate_piece_moves<Us, QUEEN>(pos, moveList, target);
    }

    // The king can go anywhere not occupied by his own men; whether the square
    // is attacked is settled by Position::legal().
    {
        Bitboard b = attacks_bb<KING>(ksq)
                   & ((Type == EVASIONS) ? ~pos.pieces(Us) : target);

        while (b)
            *moveList++ = make_move(ksq, pop_lsb(b));
    }

    if constexpr (Type == QUIETS || Type == NON_EVASIONS) {
        constexpr CastlingRights KingSide  = (Us == WHITE ? WHITE_OO : BLACK_OO);
        constexpr CastlingRights QueenSide = (Us == WHITE ? WHITE_OOO : BLACK_OOO);

        // Encoded king-takes-own-rook: in Chess960 the king's destination alone
        // does not identify the move, but the rook's square always does.
        for (CastlingRights cr : {KingSide, QueenSide})
            if (pos.can_castle(cr) && !pos.castling_impeded(cr))
                *moveList++ = make_move<CASTLING>(ksq, pos.castling_rook_square(cr));
    }

    return moveList;
}

}  // namespace

// CAPTURES     — captures and queen promotions. Assumes we are not in check.
// QUIETS       — everything else. Assumes we are not in check.
// NON_EVASIONS — both of the above. Assumes we are not in check.
// EVASIONS     — replies to a check. Assumes we *are* in check.
template<GenType Type>
ExtMove* generate(const Position& pos, ExtMove* moveList) {
    static_assert(Type != LEGAL, "generate<LEGAL> has its own specialisation");
    assert((Type == EVASIONS) == bool(pos.checkers()));

    return pos.side_to_move() == WHITE ? generate_all<WHITE, Type>(pos, moveList)
                                       : generate_all<BLACK, Type>(pos, moveList);
}

template ExtMove* generate<CAPTURES>(const Position&, ExtMove*);
template ExtMove* generate<QUIETS>(const Position&, ExtMove*);
template ExtMove* generate<EVASIONS>(const Position&, ExtMove*);
template ExtMove* generate<NON_EVASIONS>(const Position&, ExtMove*);

bool has_legal_move(const Position& pos) {
    const Color us = pos.side_to_move();
    if (!pos.checkers()) {
        // An unpinned pawn pushing into an empty square cannot expose its
        // king. A last-rank arrival is a legal promotion, so also proves this.
        const Bitboard pawns = pos.pieces(us, PAWN) & ~pos.blockers_for_king(us);
        const Bitboard pushes = us == WHITE ? shift<NORTH>(pawns) : shift<SOUTH>(pawns);
        if (pushes & ~pos.pieces())
            return true;

        // This is especially useful in sparse endings. Reuse legal() so king
        // departure x-rays and protected captures have exactly one definition.
        const Square king = pos.king_square(us);
        Bitboard destinations = attacks_bb<KING>(king) & ~pos.pieces(us);
        while (destinations)
            if (pos.legal(make_move(king, pop_lsb(destinations))))
                return true;
    }

    // A blocked king does not establish stalemate: pinned moves along a ray,
    // captures, promotions, en passant or Chess960 castling can still be legal.
    ExtMove moves[MAX_MOVES];
    ExtMove* end = pos.checkers() ? generate<EVASIONS>(pos, moves)
                                 : generate<NON_EVASIONS>(pos, moves);
    for (ExtMove* it = moves; it != end; ++it)
        if (pos.legal(*it))
            return true;
    return false;
}

// Generate pseudo-legal moves, then drop the ones that leave our king in check.
// Only three kinds of move can possibly be illegal, so the filter is cheap:
// moves by a pinned piece, king moves, and en passant.
template<>
ExtMove* generate<LEGAL>(const Position& pos, ExtMove* moveList) {
    const Color    us     = pos.side_to_move();
    const Bitboard pinned = pos.blockers_for_king(us) & pos.pieces(us);
    const Square   ksq    = pos.king_square(us);

    ExtMove* cur = moveList;

    moveList = pos.checkers() ? generate<EVASIONS>(pos, moveList)
                              : generate<NON_EVASIONS>(pos, moveList);

    while (cur != moveList) {
        const Move m = *cur;

        if (((pinned & from_sq(m)) || from_sq(m) == ksq || type_of(m) == EN_PASSANT)
            && !pos.legal(m))
            *cur = *(--moveList);  // overwrite with the last move and re-test
        else
            ++cur;
    }

    return moveList;
}

}  // namespace boring

// ============================================================================
// SECTION: nnue_v2.cpp
// ============================================================================
// FORGE v2 — Phase 2 Modern NNUE global model holder (GPL-3.0-or-later).



namespace boring::NNUEv2 {

namespace {
std::unique_ptr<ActiveWeights> GlobalWeights;
std::string                    LoadedPath;
}  // namespace

bool load_model(const std::string& path, std::string& error) {
    auto next = std::make_unique<ActiveWeights>();
    if (!next->load_fgn2(path, error))
        return false;
    GlobalWeights = std::move(next);
    LoadedPath    = path;
    return true;
}

bool                 loaded() { return GlobalWeights != nullptr; }
const std::string&   model_path() { return LoadedPath; }
const ActiveWeights& weights() { return *GlobalWeights; }

Value evaluate_full_global(const Position& pos) {
    assert(loaded());
    ActiveStack tmp(GlobalWeights.get());
    return tmp.evaluate_full(pos);
}

}  // namespace boring::NNUEv2

// ============================================================================
// SECTION: tt.cpp
// ============================================================================
// Cadenza 4.1 — Lazy SMP multi-threaded chess engine (GPL-3.0-or-later).
// tt.cpp — lock-free XOR-verified transposition table storage and replacement.


#if defined(__linux__)
#endif

#if defined(__GNUC__) && (defined(__x86_64__) || defined(_M_X64) || defined(__i386__))
#endif

namespace boring {

TranspositionTable TT;

namespace {

inline uint64_t mul_hi64(uint64_t a, uint64_t b) {
    return uint64_t((__uint128_t(a) * __uint128_t(b)) >> 64);
}

}  // namespace

bool TTEntry::save(Key k, Value v, bool pv, Bound b, int d, Move m, Value ev, uint8_t generation) {
    const TTEntry  cur    = load_relaxed();
    const uint16_t k16    = uint16_t(k);
    const bool     sameK  = (cur.depth8 != 0) && (cur.decoded_key16() == k16);

    uint16_t newMove = cur.move16;
    if (m != MOVE_NONE || !sameK)
        newMove = uint16_t(m);

    if (b == BOUND_EXACT || !sameK || d - DEPTH_ENTRY_OFFSET + 2 * pv > int(cur.depth8) - 4) {
        assert(d > DEPTH_ENTRY_OFFSET);
        assert(d < 256 + DEPTH_ENTRY_OFFSET);

        const uint8_t  newDepth = uint8_t(d - DEPTH_ENTRY_OFFSET);
        const uint8_t  newGenB  = uint8_t(generation | (uint8_t(pv) << 2) | b);
        const int16_t  newVal   = int16_t(v);
        const int16_t  newEval  = int16_t(ev);
        const uint16_t encKey   = uint16_t(k16 ^ payload_xor(newMove, newVal, newEval, newDepth, newGenB));

        std::atomic_ref<uint16_t>(move16).store(newMove, std::memory_order_relaxed);
        std::atomic_ref<int16_t>(value16).store(newVal, std::memory_order_relaxed);
        std::atomic_ref<int16_t>(eval16).store(newEval, std::memory_order_relaxed);
        std::atomic_ref<uint8_t>(depth8).store(newDepth, std::memory_order_relaxed);
        std::atomic_ref<uint8_t>(genBound8).store(newGenB, std::memory_order_relaxed);
        std::atomic_ref<uint16_t>(key16).store(encKey, std::memory_order_relaxed);
        return true;
    } else if (newMove != cur.move16) {
        // Only move updated for an existing matching key: keep XOR checksum consistent.
        const uint16_t encKey =
            uint16_t(k16 ^ payload_xor(newMove, cur.value16, cur.eval16, cur.depth8, cur.genBound8));
        std::atomic_ref<uint16_t>(move16).store(newMove, std::memory_order_relaxed);
        std::atomic_ref<uint16_t>(key16).store(encKey, std::memory_order_relaxed);
    }
    return false;
}

TranspositionTable::~TranspositionTable() {
#if defined(_WIN32)
    _aligned_free(table);
#else
    std::free(table);
#endif
}

void TranspositionTable::resize(size_t mbSize) {
    const auto allocate = [&](size_t megabytes) {
        const size_t bytes           = megabytes * 1024 * 1024;
        const size_t bytesPerCluster = sizeof(Cluster);
        const size_t count           = std::max<size_t>(2, (bytes / bytesPerCluster) & ~size_t(1));
        const size_t allocBytes      = ((count * sizeof(Cluster) + (2ULL << 20) - 1) & ~((2ULL << 20) - 1));
#if defined(_WIN32)
        auto* replacement = static_cast<Cluster*>(_aligned_malloc(allocBytes, 64));
#else
        auto* replacement = static_cast<Cluster*>(std::aligned_alloc(2ULL << 20, allocBytes));
#endif
        if (!replacement)
            return false;
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        madvise(replacement, allocBytes, MADV_HUGEPAGE);
#endif
#if defined(_WIN32)
        _aligned_free(table);
#else
        std::free(table);
#endif
        table        = replacement;
        clusterCount = count;
        clear();
        return true;
    };

    if (!allocate(std::max<size_t>(1, mbSize))
        && !allocate(std::max<size_t>(1, std::min<size_t>(mbSize, 16))))
        throw std::bad_alloc();
}

void TranspositionTable::clear() {
    if (table)
        std::memset(table, 0, clusterCount * sizeof(Cluster));
    generation8 = 0;
}

TranspositionTable::Cluster* TranspositionTable::cluster_for(Key key) const {
    return &table[mul_hi64(key, clusterCount)];
}

void TranspositionTable::store_eval(TTEntry* entry, Value eval) {
    const TTEntry  cur    = entry->load_relaxed();
    const uint16_t k16    = cur.decoded_key16();
    const int16_t  newEv  = int16_t(eval);
    const uint16_t encKey =
        uint16_t(k16 ^ TTEntry::payload_xor(cur.move16, cur.value16, newEv, cur.depth8, cur.genBound8));
    std::atomic_ref<int16_t>(entry->eval16).store(newEv, std::memory_order_relaxed);
    std::atomic_ref<uint16_t>(entry->key16).store(encKey, std::memory_order_relaxed);
}

bool TranspositionTable::save(TTEntry* entry, Key k, Value v, bool pv, Bound b, int d, Move m,
                              Value ev, uint8_t generation) {
    return entry->save(k, v, pv, b, d, m, ev, generation);
}

void TranspositionTable::prefetch(Key key) const {
#if defined(__GNUC__)
    __builtin_prefetch(cluster_for(key));
#else
    (void) key;
#endif
}

TTEntry* TranspositionTable::probe(Key key, bool& found, TTEntry& outData) const {
    TTEntry* const tte   = cluster_for(key)->entry;
    const uint16_t key16 = uint16_t(key);

    TTEntry snaps[CLUSTER_SIZE];
    for (int i = 0; i < CLUSTER_SIZE; ++i) {
        snaps[i] = tte[i].load_relaxed();
        if (!snaps[i].depth8) {
            found   = false;
            outData = TTEntry{};
            return &tte[i];
        }
        if (snaps[i].decoded_key16() == key16) {
            const uint8_t refreshed = uint8_t(generation8 | (snaps[i].genBound8 & (GENERATION_DELTA - 1)));
            // Avoid dirtying shared cache lines when generation already matches.
            if (refreshed != snaps[i].genBound8) {
                std::atomic_ref<uint8_t>(tte[i].genBound8).store(refreshed, std::memory_order_relaxed);
                snaps[i].genBound8 = refreshed;
            }
            found   = true;
            outData = snaps[i];
            return &tte[i];
        }
    }

    int replaceIdx = 0;
    for (int i = 1; i < CLUSTER_SIZE; ++i)
        if (snaps[replaceIdx].depth8
                - ((GENERATION_CYCLE + generation8 - snaps[replaceIdx].genBound8) & GENERATION_MASK)
            > snaps[i].depth8
                  - ((GENERATION_CYCLE + generation8 - snaps[i].genBound8) & GENERATION_MASK))
            replaceIdx = i;

    found   = false;
    outData = snaps[replaceIdx];
    return &tte[replaceIdx];
}

int TranspositionTable::hashfull() const {
    int cnt = 0;
    for (int i = 0; i < 1000; ++i)
        for (int j = 0; j < CLUSTER_SIZE; ++j)
            cnt += std::atomic_ref<uint8_t>(const_cast<uint8_t&>(table[i].entry[j].depth8))
                       .load(std::memory_order_relaxed)
                != 0;
    return cnt / CLUSTER_SIZE;
}

}  // namespace boring

// ============================================================================
// SECTION: movepick.cpp
// ============================================================================
// FORGE v2 — clean single-thread chess engine (GPL-3.0-or-later).
// movepick.cpp — staged move generation and threat/history-guided ordering.



namespace boring {

namespace {

enum Stage {
    MAIN_TT,
    CAPTURE_INIT,
    GOOD_CAPTURE,
    REFUTATION,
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
                       const Move*             killers,
                       Move                    counter,
                       ThreatInfo*             thr,
                       bool*                   thrReady
#ifdef S1C_MOD
                       ,
                       const LowPlyHistory*    lph,
                       int                     searchPly
#endif
)
    : pos(p),
      mainHistory(mh),
      pawnHistory(ph),
      captureHistory(ch),
      continuationHistory(continuation),
      threats(thr),
      threatsReady(thrReady),
#ifdef S1C_MOD
      lowPlyHistory(lph),
      ply(searchPly),
#endif
      ttMove(ttm),
      refutations{{killers[0], 0}, {killers[1], 0}, {counter, 0}},
      depth(d) {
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
      refutations{{MOVE_NONE, 0}, {MOVE_NONE, 0}, {MOVE_NONE, 0}},
      depth(0) {
    stage = (pos.checkers() ? EVASION_TT : QSEARCH_TT) + !(ttm && pos.pseudo_legal(ttm));
}

MovePicker::MovePicker(const Position& p, Move ttm, int th, const CaptureHistory* ch)
    : pos(p),
      mainHistory(nullptr),
      captureHistory(ch),
      continuationHistory(nullptr),
      ttMove(ttm),
      refutations{{MOVE_NONE, 0}, {MOVE_NONE, 0}, {MOVE_NONE, 0}},
      depth(0),
      threshold(th) {
    assert(!pos.checkers());
    stage = PROBCUT_TT
          + !(ttm && pos.capture_stage(ttm) && pos.pseudo_legal(ttm)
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
#ifdef S1B_CORRHIST
        m.value = 7 * (SEE_PIECE_VALUE[captured] + promo)
                + (*captureHistory)(moved, to_sq(m), captured);
#else
        m.value = 7 * (SEE_PIECE_VALUE[captured] + promo)
                + (*captureHistory)(moved, to_sq(m), captured) / 16;
#endif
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

        int v = 2 * (*mainHistory)(us, m, fromThr, toThr);

        if (pawnHistory)
            v += (*pawnHistory)(pawnKey, moved, to);
#ifdef S1C_MOD
        if (lowPlyHistory && ply < LOW_PLY_HIST_PLIES)
            v += 2 * (*lowPlyHistory)(ply, m);
#endif

        if (continuationHistory) {
            v += 2 * (*continuationHistory[0])(moved, to);
            v += (*continuationHistory[1])(moved, to);
            v += (*continuationHistory[3])(moved, to);
            v += (*continuationHistory[5])(moved, to) / 2;
        }

        // Strong chess prior: escaping a lesser-piece threat is urgent;
        // walking into one is usually bad.
        if (fromThr && !toThr)
            v += (pt == QUEEN ? 9000 : pt == ROOK ? 6000 : 3500);
        else if (toThr && !fromThr)
            v -= (pt == QUEEN ? 9000 : pt == ROOK ? 6000 : 4000);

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

        cur      = refutations;
        endMoves = refutations + 3;
        if (refutations[2].move == refutations[0].move
            || refutations[2].move == refutations[1].move)
            --endMoves;

        ++stage;
        [[fallthrough]];

    case REFUTATION:
        while (cur < endMoves) {
            const Move m = (cur++)->move;
            if (m != MOVE_NONE && m != ttMove && !pos.capture(m) && pos.pseudo_legal(m))
                return m;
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
                if (m != ttMove && m != refutations[0].move && m != refutations[1].move
                    && m != refutations[2].move)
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

// ============================================================================
// SECTION: timeman.cpp
// ============================================================================
// FORGE v2 — clean single-thread chess engine (GPL-3.0-or-later).
// timeman.cpp — smooth clock allocation across sudden-death, increment, and movestogo controls.



namespace boring {

void TimeManager::init(const LimitsType& limits, Color us, int ply, TimePoint moveOverhead) {
    init(limits, us, ply, moveOverhead, Config{});
}

void TimeManager::init(const LimitsType& limits, Color us, int ply, TimePoint moveOverhead,
                       const Config& cfg) {
    startTime = limits.startTime;
    clockTime = limits.time[us];

    if (limits.movetime) {
        optimumTime = 0;
        maximumTime = std::max<TimePoint>(1, limits.movetime - moveOverhead);
        return;
    }

    if (!limits.use_time_management()) {
        optimumTime = maximumTime = 0;
        return;
    }

    const TimePoint left = std::max<TimePoint>(1, limits.time[us] - moveOverhead);
    const TimePoint inc  = limits.inc[us];
#ifdef S1D_TM
    const int effPly = std::min(ply, 72);
    const int mtg    = limits.movestogo
                         ? std::min(limits.movestogo, 40)
                         : std::max(20, 36 - (16 * effPly) / 72);

    TimePoint base = left / mtg + inc * 85 / 100;

    // Opening ramp: keep moves 1-8 lean so peak budget lands in middlegame (moves 14-35).
    const int rampPly   = std::min(ply, 24);
    const int rampScale = 65 + 35 * rampPly / 24;
    base                = base * rampScale / 100;

    const TimePoint cap = std::max<TimePoint>(1, limits.movestogo ? left / 2 : left * 3 / 10);
    optimumTime         = std::clamp<TimePoint>(base, TimePoint(1), cap);
    maximumTime         = std::clamp<TimePoint>(optimumTime * 42 / 10, TimePoint(1),
                                                std::max<TimePoint>(1, left * 6 / 10));
    (void) cfg;
#else
    const int       effPly = std::min(ply, 60);
    const int       mtg    = limits.movestogo ? std::min(limits.movestogo, 40)
                                              : std::max(14, 24 - (10 * effPly) / 60);

    TimePoint base = left / mtg + inc * cfg.incPct / 100;

    // Gentle ramp-up from the opening into the middlegame (reaches 100% by ply 32).
    const int rampPly   = std::min(ply, 32);
    const int rampScale = cfg.rampBase + (100 - cfg.rampBase) * rampPly / 32;
    base                = base * rampScale / 100;

    const TimePoint cap = std::max<TimePoint>(1, limits.movestogo ? left / 2 : left * 4 / 10);
    optimumTime         = std::clamp<TimePoint>(base, TimePoint(1), cap);
#ifdef C4_TM_SAFE
    const TimePoint hardCap =
        (left < 300) ? std::max<TimePoint>(1, std::min<TimePoint>(left * 5 / 10, left > 30 ? left - 25 : left / 2))
                     : std::max<TimePoint>(1, left * 7 / 10);
    maximumTime         = std::clamp<TimePoint>(optimumTime * cfg.maxMul10 / 10, TimePoint(1), hardCap);
#else
    maximumTime         = std::clamp<TimePoint>(optimumTime * cfg.maxMul10 / 10, TimePoint(1),
                                                std::max<TimePoint>(1, left * 7 / 10));
#endif
#endif
}

}  // namespace boring

// ============================================================================
// SECTION: search.cpp
// ============================================================================
// FORGE v2 — Phase 1b: clean, high-selectivity single-thread alpha-beta search.
// GPL-3.0-or-later.
//
// Phase 1b upgrades over Phase 1a:
//  - Threat-aware butterfly history + pawn-structure history + 6-ply contHist
//  - 6-table correction history (pawn, minor, white/black non-pawn, cont2, prevMove)
//  - 1024-scaled fractional LMR + hindsight deeper/shallower LMR re-search
//  - Two-stage IIR, tighter qsearch SEE (>= 0), capture futility + capHist SEE pruning
//  - Singular extensions from depth 5 + double/negative extensions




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

#if 1
#define FORGE_TUNE_PARAMS(X) \
    X(CorrScale, 48, 10, 100) \
    X(EvalHistMul, 6, 1, 16) \
    X(RazorBase, 122, 20, 400) \
    X(RazorQuad, 104, 15, 220) \
    X(RfpMargin, 65, 20, 150) \
    X(RfpImp, 27, 0, 100) \
    X(NmpEvalDiv, 163, 60, 340) \
    X(NmpSeMul, 11, 0, 30) \
    X(NmpSeBase, 37, 0, 220) \
    X(ProbcutMargin, 142, 50, 320) \
    X(ProbcutImp, 9, 0, 80) \
    X(LmrQuietBase, 87, 20, 160) \
    X(LmrQuietDiv, 260, 110, 400) \
    X(LmrNoisyBase, 23, 0, 120) \
    X(LmrNoisyDiv, 335, 140, 600) \
    X(LmrTtPv, 1142, 0, 2048) \
    X(LmrNotImp, 771, 0, 2048) \
    X(LmrCutQuiet, 1572, 0, 2560) \
    X(LmrCutNoisy, 1254, 0, 2048) \
    X(LmrTtCap, 950, 0, 2048) \
    X(LmrCutoff, 808, 0, 2560) \
    X(LmrHistDiv, 10631, 4000, 25000) \
    X(CapFutBase, 64, 0, 220) \
    X(CapFutMul, 40, 10, 160) \
    X(SeeNoisyMul, 93, 30, 240) \
    X(HistPruneMul, 2667, 800, 9000) \
    X(FutBase, 34, 0, 200) \
    X(FutMul, 43, 10, 160) \
    X(SeeQuietMul, 20, 8, 80) \
    X(SeBetaMul, 35, 8, 80) \
    X(SeDoubleMargin, 36, 4, 150) \
    X(AspDelta, 11, 4, 40)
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

#if 1
#define FORGE_V2_TUNE_PARAMS(X) \
    X(RfpCorrMul, 20, 0, 80) \
    X(LmrCorrMul, 27, 0, 128) \
    X(TmMtg, 18, 12, 36) \
    X(TmIncPct, 92, 60, 100) \
    X(TmMaxMul, 41, 20, 65) \
    X(TmRampBase, 83, 60, 100) \
    X(TmStabMin, 75, 50, 100) \
    X(TmStabMax, 136, 105, 180) \
    X(TmEffortBase, 164, 110, 220) \
    X(TmEffortMul, 84, 30, 150) \
    X(TmNextPred, 95, 50, 175) \
    X(TmMinFloor, 48, 30, 85)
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
       << " time " << elapsed << " pv";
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

    TT.new_search();
    Running.store(true, std::memory_order_relaxed);

    SearchThread = std::thread([&pos, nThreads, helperPositions] {
#ifndef FORGE_EMBED_SPSA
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

// ============================================================================
// SECTION: uci.cpp
// ============================================================================
// FORGE v2 — clean single-thread chess engine (GPL-3.0-or-later).
// uci.cpp — clean UCI protocol loop (including negative-opponent-clock clamping).




namespace boring {

bool UCI::Chess960 = false;

namespace {

Position              RootPos;
std::deque<StateInfo> States;
int                   HashMB = UCI::DEFAULT_HASH_MB;

void set_position(const std::string& fen, std::istringstream& is) {
    std::vector<std::string> moves;
    std::string              token;
    while (is >> token)
        moves.push_back(token);

    // Validate the full move list before mutating RootPos.
    Position              validation;
    std::deque<StateInfo> validationStates;
    std::vector<Move>     parsed;
    validationStates.emplace_back();
    validation.set(fen, &validationStates.back(), UCI::Chess960);

    for (const auto& text : moves) {
        const Move m = UCI::to_move(validation, text);
        if (m == MOVE_NONE)
            throw std::runtime_error("invalid position move: " + text);
        parsed.push_back(m);
        validationStates.emplace_back();
        validation.do_move(m, validationStates.back());
    }

    States.clear();
    States.emplace_back();
    RootPos.set(fen, &States.back(), UCI::Chess960);
    for (Move m : parsed) {
        States.emplace_back();
        RootPos.do_move(m, States.back());
    }
}

void cmd_position(std::istringstream& is) {
    std::string token, fen;
    is >> token;

    if (token == "startpos") {
        fen = StartFEN;
        if (is >> token && token != "moves")
            throw std::runtime_error("expected 'moves' after startpos");
    } else if (token == "fen") {
        while (is >> token && token != "moves")
            fen += token + " ";
    } else {
        throw std::runtime_error("position requires 'startpos' or 'fen'");
    }

    set_position(fen, is);
}

void cmd_go(std::istringstream& is) {
    if (!NNUEv2::loaded()) {
        std::cout << "info string error NNUEv2 model not loaded\nbestmove 0000" << std::endl;
        return;
    }

    LimitsType limits;
    limits.startTime = now_ms();

    std::vector<std::string> args;
    std::string              token;
    while (is >> token)
        args.push_back(token);

    auto is_field = [](const std::string& s) {
        return s == "searchmoves" || s == "wtime" || s == "btime" || s == "winc" || s == "binc"
            || s == "movestogo" || s == "depth" || s == "nodes" || s == "movetime" || s == "mate"
            || s == "infinite" || s == "ponder";
    };

    for (size_t i = 0; i < args.size(); ++i) {
        token = args[i];
        if (token == "searchmoves") {
            while (i + 1 < args.size() && !is_field(args[i + 1])) {
                const Move m = UCI::to_move(RootPos, args[++i]);
                if (m != MOVE_NONE
                    && std::find(limits.searchmoves.begin(), limits.searchmoves.end(), m)
                           == limits.searchmoves.end())
                    limits.searchmoves.push_back(m);
            }
            continue;
        }
        if (token == "infinite") {
            limits.infinite = true;
            continue;
        }
        if (token == "ponder") {
            limits.ponder = true;
            continue;
        }
        if (!is_field(token) || ++i >= args.size())
            throw std::runtime_error("invalid or incomplete go field: " + token);

        size_t          used = 0;
        const long long n    = std::stoll(args[i], &used);
        if (used != args[i].size())
            throw std::runtime_error("non-integer go value for " + token);

        // Clamp negative wtime/btime to 0 (e.g. opponent clock expired in Cute Chess).
        if (token == "wtime") {
            limits.time[WHITE] = std::max<long long>(0, n);
            if (RootPos.side_to_move() == WHITE)
                limits.hasOwnClock = true;
        } else if (token == "btime") {
            limits.time[BLACK] = std::max<long long>(0, n);
            if (RootPos.side_to_move() == BLACK)
                limits.hasOwnClock = true;
        } else {
            if (n < 0)
                throw std::runtime_error("negative go value for " + token);
            if (token == "winc")
                limits.inc[WHITE] = n;
            else if (token == "binc")
                limits.inc[BLACK] = n;
            else if (token == "movestogo")
                limits.movestogo = int(std::max<long long>(1, n));
            else if (token == "depth")
                limits.depth = int(std::clamp<long long>(n, 1, MAX_PLY));
            else if (token == "nodes")
                limits.nodes = uint64_t(std::max<long long>(1, n));
            else if (token == "movetime")
                limits.movetime = std::max<long long>(1, n);
            else if (token == "mate")
                limits.mate = int(std::clamp<long long>(n, 1, MAX_PLY));
        }
    }

    // If own clock is already zero (and no movetime/infinite/depth/nodes), return a legal move immediately.
    if (limits.hasOwnClock && !limits.infinite && !limits.movetime && !limits.depth && !limits.nodes
        && !limits.mate && limits.time[RootPos.side_to_move()] == 0) {
        Move fallback = MOVE_NONE;
        for (const ExtMove& m : MoveList<LEGAL>(RootPos)) {
            if (limits.searchmoves.empty()
                || std::find(limits.searchmoves.begin(), limits.searchmoves.end(), Move(m))
                       != limits.searchmoves.end()) {
                fallback = Move(m);
                break;
            }
        }
        std::cout << "bestmove " << UCI::move(fallback) << std::endl;
        return;
    }

    Search::start(RootPos, limits);
}

void cmd_setoption(std::istringstream& is) {
    Search::stop();

    std::string token, name, value;
    is >> token;
    if (token != "name")
        return;
    while (is >> token && token != "value")
        name += (name.empty() ? "" : " ") + token;
    if (token == "value") {
        std::getline(is, value);
        if (!value.empty() && value.front() == ' ')
            value.erase(0, 1);
    }

    auto parse_int = [&](int lo, int hi) {
        return std::clamp(std::stoi(value), lo, hi);
    };
    auto parse_bool = [&]() { return value == "true"; };

    if (name == "Hash") {
        HashMB = parse_int(1, 32768);
        TT.resize(size_t(HashMB));
    } else if (name == "Clear Hash") {
        Search::clear();
    } else if (name == "Threads") {
        Search::set_threads(parse_int(1, 256));
    } else if (name == "Move Overhead") {
        Search::MoveOverhead = parse_int(0, 5000);
    } else if (name == "MultiPV") {
        Search::MultiPV = parse_int(1, 256);
    } else if (name == "Ponder") {
        Search::Ponder.store(parse_bool(), std::memory_order_relaxed);
    } else if (name == "AdaptiveTime") {
        Search::AdaptiveTime = parse_bool();
    } else if (name == "Contempt") {
        Search::Contempt = std::clamp(std::stoi(value), -100, 100);
    } else if (name == "UCI_Chess960") {
        UCI::Chess960 = parse_bool();
    } else if (name == "EvalFile" || name == "NetPath") {
        std::string err;
        if (!NNUEv2::load_model(value, err))
            std::cout << "info string error " << name << " " << err << std::endl;
        else {
            Search::clear();
            std::cout << "info string loaded " << NNUEv2::model_path() << std::endl;
        }
#ifdef FORGE_TUNE
    } else if (!value.empty()) {
        Search::set_tune_param(name, std::stoi(value));
#endif
    }
}

#ifndef CADENZA_ID_NAME
#define CADENZA_ID_NAME "Cadenza 4.1"
#endif

void print_uci() {
    std::cout << "id name " << CADENZA_ID_NAME << "\n"
              << "id author Remmy Victor\n"
              << "option name Hash type spin default " << UCI::DEFAULT_HASH_MB
              << " min 1 max 32768\n"
              << "option name Threads type spin default 1 min 1 max 256\n"
              << "option name Move Overhead type spin default 30 min 0 max 5000\n"
              << "option name MultiPV type spin default 1 min 1 max 256\n"
              << "option name Ponder type check default false\n"
              << "option name AdaptiveTime type check default true\n"
              << "option name Contempt type spin default 0 min -100 max 100\n"
              << "option name UCI_Chess960 type check default false\n"
              << "option name EvalFile type string default " << NNUEv2::model_path() << "\n"
              << "option name NetPath type string default " << NNUEv2::model_path() << "\n"
              << "option name Clear Hash type button\n";
#ifdef FORGE_TUNE
    Search::print_tune_options();
#endif
    std::cout << "uciok" << std::endl;
}

}  // namespace

std::string UCI::square(Square s) {
    return std::string{char('a' + file_of(s)), char('1' + rank_of(s))};
}

std::string UCI::move(Move m) {
    if (m == MOVE_NONE)
        return "0000";
    if (m == MOVE_NULL)
        return "0000";

    const Square from = from_sq(m);
    Square       to   = to_sq(m);

    if (type_of(m) == CASTLING && !UCI::Chess960)
        to = make_square(to > from ? FILE_G : FILE_C, rank_of(from));

    std::string s = UCI::square(from) + UCI::square(to);
    if (type_of(m) == PROMOTION)
        s += " pnbrqk"[promotion_type(m)];
    return s;
}

std::string UCI::value(Value v) {
    std::ostringstream ss;
    if (is_win(v))
        ss << "mate " << (VALUE_MATE - v + 1) / 2;
    else if (is_loss(v))
        ss << "mate " << -(VALUE_MATE + v) / 2;
    else
        ss << "cp " << v;
    return ss.str();
}

Move UCI::to_move(const Position& pos, const std::string& str) {
    std::string low = str;
    for (char& c : low)
        c = char(std::tolower(static_cast<unsigned char>(c)));

    for (const ExtMove& m : MoveList<LEGAL>(pos))
        if (UCI::move(Move(m)) == low)
            return Move(m);
    return MOVE_NONE;
}

void UCI::loop() {
    States.clear();
    States.emplace_back();
    RootPos.set(StartFEN, &States.back(), UCI::Chess960);

    std::string line, token;
    while (std::getline(std::cin, line)) {
        std::istringstream is(line);
        token.clear();
        is >> std::skipws >> token;

        if (token.empty())
            continue;

        try {
            if (token == "quit") {
                Search::stop();
                break;
            } else if (token == "uci") {
                print_uci();
            } else if (token == "isready") {
                std::cout << "readyok" << std::endl;
            } else if (token == "ucinewgame") {
                Search::stop();
                Search::clear();
            } else if (token == "position") {
                Search::stop();
                cmd_position(is);
            } else if (token == "go") {
                Search::stop();
                cmd_go(is);
            } else if (token == "stop") {
                Search::stop();
            } else if (token == "ponderhit") {
                Search::ponderhit();
            } else if (token == "setoption") {
                cmd_setoption(is);
            } else if (token == "eval") {
                Search::stop();
                std::cout << "raw " << NNUEv2::evaluate_full_global(RootPos) << std::endl;
            } else if (token == "d") {
                std::cout << RootPos << std::endl;
            }
        } catch (const std::exception& e) {
            std::cout << "info string error " << e.what() << std::endl;
        }
    }

    Search::stop();
}

}  // namespace boring

// ============================================================================
// SECTION: main.cpp
// ============================================================================
// FORGE v2 — clean single-thread chess engine (GPL-3.0-or-later).
// main.cpp — CLI entry point: UCI mode, bench, perft, and verification self-test.



using namespace boring;

namespace {

uint64_t perft(Position& pos, int depth) {
    if (depth == 0)
        return 1;
    MoveList<LEGAL> list(pos);
    if (depth == 1)
        return list.size();
    uint64_t  nodes = 0;
    StateInfo st;
    for (const ExtMove& m : list) {
        pos.do_move(Move(m), st);
        nodes += perft(pos, depth - 1);
        pos.undo_move(Move(m));
    }
    return nodes;
}

// Recursively verifies that incremental AccumStack matches evaluate_full()
// on every legal move, including captures, promotions, castling, EP, and null moves.
uint64_t check_accum_tree(Position& pos, NNUEv2::ActiveStack& accum, int depth) {
    const Value inc  = accum.evaluate(pos);
    const Value full = NNUEv2::evaluate_full_global(pos);
    if (inc != full)
        throw std::runtime_error("Accumulator mismatch on " + pos.fen() + ": inc="
                                 + std::to_string(inc) + " full=" + std::to_string(full));

    uint64_t checked = 1;
    if (depth == 0)
        return checked;

    StateInfo st;
    if (!pos.checkers()) {
        pos.do_null_move(st);
        accum.push_null();
        const Value ni = accum.evaluate(pos);
        const Value nf = NNUEv2::evaluate_full_global(pos);
        if (ni != nf)
            throw std::runtime_error("Null-move accumulator mismatch on " + pos.fen());
        accum.pop();
        pos.undo_null_move();
        ++checked;
    }

    for (const ExtMove& m : MoveList<LEGAL>(pos)) {
        pos.do_move(Move(m), st);
        accum.push(pos);
        checked += check_accum_tree(pos, accum, depth - 1);
        accum.pop();
        pos.undo_move(Move(m));
    }
    return checked;
}

bool run_selftest() {
    struct PerftCase {
        const char* fen;
        int         depth;
        uint64_t    expected;
    };
    const PerftCase perftCases[] = {
        {StartFEN.c_str(), 4, 197281},
        {"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 3, 97862},
        {"8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 4, 43238},
        {"r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 3, 9467},
        {"rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 3, 62379},
    };

    for (const auto& tc : perftCases) {
        Position  pos;
        StateInfo st;
        pos.set(tc.fen, &st);
        const uint64_t got = perft(pos, tc.depth);
        if (got != tc.expected) {
            std::cerr << "FAIL perft(" << tc.depth << ") on " << tc.fen << ": got " << got
                      << " expected " << tc.expected << std::endl;
            return false;
        }
    }
    std::cout << "PASS perft suite (5 positions)\n";

    // Incremental Wide192 accumulator exactness across rich positions (castling, EP, promos, checks).
    const char* accumFens[] = {
        StartFEN.c_str(),
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3",
    };

    uint64_t totalChecked = 0;
    for (const char* fen : accumFens) {
        Position            pos;
        StateInfo           st;
        NNUEv2::ActiveStack accum(&NNUEv2::weights());
        pos.set(fen, &st);
        accum.reset(pos);
        totalChecked += check_accum_tree(pos, accum, 2);
    }
    std::cout << "PASS incremental NNUEv2 exactness (" << totalChecked << " positions checked)\n";

    // Mate-in-1 and stalemate sanity checks.
    {
        Position  pos;
        StateInfo st;
        pos.set("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", &st);
        Search::clear();
        const auto res = Search::search_sync(pos, 4);
        if (UCI::move(res.bestMove) != "d1d8" || !is_win(res.score)) {
            std::cerr << "FAIL mate-in-1: got " << UCI::move(res.bestMove) << " score " << res.score
                      << std::endl;
            return false;
        }
    }
    {
        Position  pos;
        StateInfo st;
        pos.set("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", &st);
        Search::clear();
        const auto res = Search::search_sync(pos, 4);
        if (res.bestMove != MOVE_NONE) {
            std::cerr << "FAIL stalemate root\n";
            return false;
        }
    }
    std::cout << "PASS tactical & terminal sanity checks\n";
    return true;
}

int run_bench(int depth) {
    const char* benchFens[] = {
        StartFEN.c_str(),
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        "r2q1rk1/ppp2ppp/2n1bn2/2b1p3/4P3/2NP1NP1/PPP2PBP/R1BQ1RK1 b - - 0 8",
        "2rq1rk1/pb1nbppp/1p2pn2/3p4/2PP4/1PN1PN2/PB2BPPP/R2Q1RK1 w - - 0 10",
        "r1bq1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R3KB1R w KQ - 1 9",
        "6k1/5p1p/4p1p1/3pP3/2pP4/2P2K2/5PPP/8 w - - 0 35",
    };

    Search::clear();
    uint64_t totalNodes = 0;
    const auto t0       = std::chrono::steady_clock::now();

    for (const char* fen : benchFens) {
        Position  pos;
        StateInfo st;
        pos.set(fen, &st);
        const auto res = Search::search_sync(pos, depth);
        totalNodes += res.nodes;
        std::cout << "bench " << UCI::move(res.bestMove) << " score " << UCI::value(res.score)
                  << " nodes " << res.nodes << "\n";
    }

    const auto ms = std::max<int64_t>(
        1, std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now() - t0)
               .count());
    std::cout << "bench_total depth=" << depth << " nodes=" << totalNodes << " ms=" << ms
              << " nps=" << (totalNodes * 1000 / ms) << std::endl;
    return 0;
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        int         argIdx = 1;
        std::string model;

        if (argc > 1 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "--version")) {
            std::cout << "Cadenza 4.1 (NNUE-1280PW 32KB Lazy SMP UCI chess engine)\n"
                      << "Usage: cadenza [--model MODEL.fgn2] [selftest|bench [DEPTH [THREADS]]|perft DEPTH [FEN]]\n";
            return 0;
        }

        if (argc > 1 && (std::string(argv[1]) == "--model" || std::string(argv[1]) == "--net")) {
            if (argc < 3)
                throw std::runtime_error("--model requires a file path");
            model  = argv[2];
            argIdx = 3;
        } else {
            std::filesystem::path exeDir;
#if defined(__linux__)
            std::error_code ec;
            auto            exe = std::filesystem::read_symlink("/proc/self/exe", ec);
            exeDir              = ec ? std::filesystem::current_path() : exe.parent_path();
#else
            std::error_code ec;
            auto            exe = std::filesystem::weakly_canonical(argv[0], ec);
            exeDir              = ec ? std::filesystem::current_path() : exe.parent_path();
#endif
            const std::filesystem::path candidates[] = {
                exeDir / "cadenza40.fgn2",
                exeDir / "models/cadenza40.fgn2",
                exeDir.parent_path() / "models/cadenza40.fgn2",
                std::filesystem::path("cadenza40.fgn2"),
                std::filesystem::path("models/cadenza40.fgn2"),
            };
            for (const auto& c : candidates) {
                if (std::filesystem::exists(c)) {
                    model = c.string();
                    break;
                }
            }
            if (model.empty())
                model = (exeDir / "cadenza40.fgn2").string();
        }

        std::string err;
        if (!NNUEv2::load_model(model, err))
            throw std::runtime_error(model + ": " + err);

        Bitboards::init();
        Position::init();
        Search::init();
        TT.resize(UCI::DEFAULT_HASH_MB);

        if (argIdx < argc) {
            const std::string cmd = argv[argIdx];
            if (cmd == "selftest")
                return run_selftest() ? 0 : 1;
            if (cmd == "bench") {
                const int depth = (argIdx + 1 < argc) ? std::stoi(argv[argIdx + 1]) : 12;
                if (argIdx + 2 < argc)
                    Search::set_threads(std::stoi(argv[argIdx + 2]));
                return run_bench(depth);
            }
            if (cmd == "perft") {
                const int depth = (argIdx + 1 < argc) ? std::stoi(argv[argIdx + 1]) : 4;
                Position  pos;
                StateInfo st;
                pos.set((argIdx + 2 < argc) ? argv[argIdx + 2] : StartFEN, &st);
                std::cout << "nodes: " << perft(pos, depth) << std::endl;
                return 0;
            }
            throw std::runtime_error("unknown command: " + cmd);
        }

        UCI::loop();
        return 0;
    } catch (const std::exception& e) {
        Search::stop();
        std::cerr << "FORGE v2 error: " << e.what() << std::endl;
        return 2;
    }
}
