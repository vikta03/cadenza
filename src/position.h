// FORGE v2 — clean single-thread chess engine (GPL-3.0-or-later).
// position.h — board state, undo chain, attacks, SEE, and draw detection.

#ifndef BORING_POSITION_H
#define BORING_POSITION_H

#include <iosfwd>
#include <string>
#include <vector>

#include "bitboard.h"
#include "types.h"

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
    const Piece* raw_board() const { return board; }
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
    bool upcoming_repetition(int ply) const;   // can the side to move repeat an earlier position with one move?

    // Deep copy of Position with an independent StateInfo history chain (for Lazy SMP helpers).
    void clone_into(Position& dst, std::vector<StateInfo>& storage) const;

    // Compact 72-byte board snapshot for fast BFS graph solvers (e.g. FortressOracle).
    struct CompactPos {
        Bitboard byType[6];          // PAWN..KING (indices 0..5 = PieceType 1..6)
        Bitboard whiteBB;
        uint8_t  stm;
        uint8_t  castlingRights;
        uint8_t  epSquare;
        uint8_t  chess960;
        uint8_t  castlingRookSq[4];  // indexed by {WHITE_OO, WHITE_OOO, BLACK_OO, BLACK_OOO}
    };
    CompactPos to_compact() const;
    void       from_compact(const CompactPos& cp, StateInfo* si);

    // Debugging / verification
    bool pos_is_ok() const;
    Key  compute_key() const;
    Key  compute_repetition_key() const;
    Key  compute_pawn_key() const;
    Key  compute_minor_piece_key() const;
    Key  compute_non_pawn_key(Color c) const;

   private:
    void clear_fields();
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
