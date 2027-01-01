// FORGE v2 — clean single-thread chess engine (GPL-3.0-or-later).
// position.cpp — board execution, legality, SEE, and repetition tracking.

#include "position.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string_view>

#include "movegen.h"

namespace boring {

const std::string StartFEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

namespace Zobrist {
Key PSQ[PIECE_NB][SQUARE_NB];
Key EN_PASSANT[FILE_NB];
Key CASTLING[CASTLING_RIGHTS_NB];
Key SIDE;
}  // namespace Zobrist

namespace {

Key           CuckooKey[8192];
int           CuckooSquares[8192];
constexpr int cuckoo1(Key k) { return int(k & 0x1FFF); }
constexpr int cuckoo2(Key k) { return int(k >> 16 & 0x1FFF); }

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

    // Every reversible move, found by the key change it makes (Marcel van Kervinck's cuckoo tables).
    int count = 0;
    for (Piece pc : {W_KNIGHT, W_BISHOP, W_ROOK, W_QUEEN, W_KING, B_KNIGHT, B_BISHOP, B_ROOK, B_QUEEN, B_KING})
        for (int a = 0; a < 64; ++a)
            for (int b = a + 1; b < 64; ++b)
                if (attacks_bb(type_of(pc), Square(a), 0) & Square(b)) {
                    Key k = Zobrist::PSQ[pc][a] ^ Zobrist::PSQ[pc][b] ^ Zobrist::SIDE;
                    int sq = a | b << 6;
                    for (int i = cuckoo1(k);; i = i == cuckoo1(k) ? cuckoo2(k) : cuckoo1(k)) {
                        std::swap(CuckooKey[i], k);
                        std::swap(CuckooSquares[i], sq);
                        if (!k)
                            break;
                    }
                    ++count;
                }
    if (count != 3668)
        std::abort();
}

// ------------------------------------------------------------------ setup

void Position::clear_fields() {
    std::fill(std::begin(board), std::end(board), NO_PIECE);
    std::fill(std::begin(byTypeBB), std::end(byTypeBB), Bitboard(0));
    std::fill(std::begin(byColorBB), std::end(byColorBB), Bitboard(0));
    std::fill(std::begin(pieceCount), std::end(pieceCount), 0);
    std::fill(std::begin(castlingRightsMask), std::end(castlingRightsMask), 0);
    std::fill(std::begin(castlingRookSquare), std::end(castlingRookSquare), SQ_NONE);
    std::fill(std::begin(castlingPath), std::end(castlingPath), Bitboard(0));
    chess960   = false;
    sideToMove = WHITE;
    gamePly    = 0;
    st         = nullptr;
}

Position& Position::set(const std::string& fenStr, StateInfo* si, bool isChess960) {
    std::istringstream ss(fenStr);

    clear_fields();
    st       = si;
    *st      = StateInfo{};
    chess960 = isChess960;

    std::string placement;
    if (!(ss >> placement))
        throw std::runtime_error("invalid FEN: empty string");

    int rank = 7;
    int file = 0;
    for (char ch : placement) {
        if (ch == '/') {
            if (file != 8 || rank == 0)
                throw std::runtime_error("invalid FEN: malformed rank");
            --rank;
            file = 0;
        } else if (ch >= '1' && ch <= '8') {
            file += (ch - '0');
            if (file > 8)
                throw std::runtime_error("invalid FEN: rank overflow");
        } else {
            const size_t idx = PIECE_TO_CHAR.find(ch);
            if (ch == ' ' || idx == std::string_view::npos || file >= 8)
                throw std::runtime_error("invalid FEN: invalid piece character");
            const Square sq = make_square(File(file), Rank(rank));
            if (!is_ok(sq))
                throw std::runtime_error("invalid FEN: square out of range");
            put_piece(Piece(idx), sq);
            ++file;
        }
    }
    if (rank != 0 || file != 8)
        throw std::runtime_error("invalid FEN: incomplete board");

    if (count<KING>(WHITE) != 1 || count<KING>(BLACK) != 1)
        throw std::runtime_error("invalid FEN: expected exactly one king per side");
    if (pieces(PAWN) & (RANK_1BB | RANK_8BB))
        throw std::runtime_error("invalid FEN: pawn on first or eighth rank");

    std::string stmStr;
    if (!(ss >> stmStr) || (stmStr != "w" && stmStr != "b"))
        throw std::runtime_error("invalid FEN: invalid side to move");
    sideToMove = (stmStr == "w") ? WHITE : BLACK;

    std::string castlingStr;
    if (ss >> castlingStr && castlingStr != "-") {
        for (char raw : castlingStr) {
            const Color  c    = std::islower(static_cast<unsigned char>(raw)) ? BLACK : WHITE;
            const Piece  rook = make_piece(c, ROOK);
            const char   t    = char(std::toupper(static_cast<unsigned char>(raw)));
            const Rank   r1   = relative_rank(c, RANK_1);
            const Square ksq  = king_square(c);
            if (rank_of(ksq) != r1)
                continue;

            Square rsq = SQ_NONE;
            if (t == 'K') {
                for (int f = int(FILE_H); f > int(file_of(ksq)); --f) {
                    const Square s = make_square(File(f), r1);
                    if (piece_on(s) == rook) {
                        rsq = s;
                        break;
                    }
                }
            } else if (t == 'Q') {
                for (int f = int(FILE_A); f < int(file_of(ksq)); ++f) {
                    const Square s = make_square(File(f), r1);
                    if (piece_on(s) == rook) {
                        rsq = s;
                        break;
                    }
                }
            } else if (t >= 'A' && t <= 'H') {
                const Square s = make_square(File(t - 'A'), r1);
                if (s != ksq && piece_on(s) == rook)
                    rsq = s;
            } else {
                throw std::runtime_error("invalid FEN: bad castling character");
            }

            if (rsq != SQ_NONE)
                set_castling_right(c, rsq);
        }
    }

    st->epSquare = SQ_NONE;
    std::string epStr;
    if (ss >> epStr && epStr != "-") {
        const char expectedRow = (sideToMove == WHITE) ? '6' : '3';
        if (epStr.size() == 2 && epStr[0] >= 'a' && epStr[0] <= 'h' && epStr[1] == expectedRow) {
            st->epSquare     = make_square(File(epStr[0] - 'a'), Rank(epStr[1] - '1'));
            const Color them = ~sideToMove;
            if (!(attackers_to(st->epSquare) & pieces(sideToMove, PAWN))
                || !(pieces(them, PAWN) & (st->epSquare + pawn_push(them)))
                || (pieces() & (square_bb(st->epSquare) | (st->epSquare + pawn_push(sideToMove)))))
                st->epSquare = SQ_NONE;
        }
    }

    int halfmove = 0, fullmove = 1;
    if (ss >> halfmove) {
        halfmove = std::max(0, halfmove);
        if (ss >> fullmove)
            fullmove = std::clamp(fullmove, 1, 1000000);
        else
            fullmove = 1;
    } else {
        halfmove = 0;
    }
    st->rule50 = halfmove;
    gamePly    = 2 * (fullmove - 1) + (sideToMove == BLACK);

    set_state();
    if (!pos_is_ok())
        throw std::runtime_error("invalid FEN: illegal position");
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

    if (int(m) & (3 << 12))
        return false;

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

    newSt               = *st;
    newSt.previous      = st;
    newSt.capturedPiece = NO_PIECE;
    newSt.dirty.clear();
    st                  = &newSt;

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

bool Position::upcoming_repetition(int ply) const {
    const int end = std::min(st->rule50, st->pliesFromNull);
    if (end < 3)
        return false;
    const StateInfo* s     = st->previous;
    Key              other = st->repetitionKey ^ s->repetitionKey ^ Zobrist::SIDE;   // what the opponent's moves changed
    for (int i = 3; i <= end; i += 2) {
        s = s->previous;
        other ^= s->repetitionKey ^ s->previous->repetitionKey ^ Zobrist::SIDE;
        s = s->previous;
        if (other)
            continue;
        const Key k = st->repetitionKey ^ s->repetitionKey;
        int       j = cuckoo1(k);
        if (CuckooKey[j] != k && CuckooKey[j = cuckoo2(k)] != k)
            continue;
        const Square a = Square(CuckooSquares[j] & 63), b = Square(CuckooSquares[j] >> 6);
        if (!((BETWEEN_BB[a][b] ^ b) & pieces()) && (ply > i || s->repetition))
            return true;
    }
    return false;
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
    if (count<KING>(WHITE) != 1 || count<KING>(BLACK) != 1)
        return false;

    if (piece_on(king_square(WHITE)) != W_KING || piece_on(king_square(BLACK)) != B_KING)
        return false;

    if (st->epSquare != SQ_NONE && rank_of(st->epSquare) != relative_rank(sideToMove, RANK_6))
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

Position::CompactPos Position::to_compact() const {
    CompactPos cp{};
    for (int pt = PAWN; pt <= KING; ++pt)
        cp.byType[pt - PAWN] = byTypeBB[pt];
    cp.whiteBB           = byColorBB[WHITE];
    cp.stm               = uint8_t(sideToMove);
    cp.castlingRights    = uint8_t(st->castlingRights);
    cp.epSquare          = uint8_t(st->epSquare);
    cp.chess960          = uint8_t(chess960 ? 1 : 0);
    cp.castlingRookSq[0] = (st->castlingRights & WHITE_OO)  ? uint8_t(castlingRookSquare[WHITE_OO])  : 0;
    cp.castlingRookSq[1] = (st->castlingRights & WHITE_OOO) ? uint8_t(castlingRookSquare[WHITE_OOO]) : 0;
    cp.castlingRookSq[2] = (st->castlingRights & BLACK_OO)  ? uint8_t(castlingRookSquare[BLACK_OO])  : 0;
    cp.castlingRookSq[3] = (st->castlingRights & BLACK_OOO) ? uint8_t(castlingRookSquare[BLACK_OOO]) : 0;
    return cp;
}

void Position::from_compact(const CompactPos& cp, StateInfo* si) {
    clear_fields();
    st       = si;
    *st      = StateInfo{};
    chess960 = (cp.chess960 != 0);

    for (int pt = PAWN; pt <= KING; ++pt) {
        Bitboard b = cp.byType[pt - PAWN];
        while (b) {
            const Square s = pop_lsb(b);
            const Color  c = (cp.whiteBB & square_bb(s)) ? WHITE : BLACK;
            put_piece(make_piece(c, PieceType(pt)), s);
        }
    }

    sideToMove = Color(cp.stm);
    if (cp.castlingRights & WHITE_OO)
        set_castling_right(WHITE, Square(cp.castlingRookSq[0]));
    if (cp.castlingRights & WHITE_OOO)
        set_castling_right(WHITE, Square(cp.castlingRookSq[1]));
    if (cp.castlingRights & BLACK_OO)
        set_castling_right(BLACK, Square(cp.castlingRookSq[2]));
    if (cp.castlingRights & BLACK_OOO)
        set_castling_right(BLACK, Square(cp.castlingRookSq[3]));

    st->epSquare = Square(cp.epSquare);
    st->rule50   = 0;
    gamePly      = (sideToMove == BLACK);
    set_state();
    assert(pos_is_ok());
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
