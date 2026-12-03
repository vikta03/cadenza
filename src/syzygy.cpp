// Cadenza 4.2 — Thread-safe Syzygy tablebase probing via vendored Fathom.
#include "syzygy.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <iostream>

#include "movegen.h"
#include "syzygy/tbprobe.h"

namespace boring::Syzygy {

std::string Path;
int         ProbeDepth = 1;
int         ProbeLimit = 7;
bool        Rule50     = true;

namespace {

bool                  g_loaded = false;
std::atomic<uint64_t> g_hits{0};

constexpr Value TB_KNOWN_WIN = Value(VALUE_MATE_IN_MAX_PLY - 200);

inline unsigned ep_sq(const Position& pos) {
    return pos.ep_square() == SQ_NONE ? 0u : unsigned(pos.ep_square());
}

inline Value wdl_to_value(int outcome, int ply) {
    if (outcome > 0)
        return Value(TB_KNOWN_WIN - ply);
    if (outcome < 0)
        return Value(-TB_KNOWN_WIN + ply);
    return VALUE_DRAW;
}

Move decode_tb_move(TbMove raw, const MoveList<LEGAL>& legal) {
    constexpr PieceType promotions[] = {NO_PIECE_TYPE, QUEEN, ROOK, BISHOP, KNIGHT};
    const unsigned      pr           = TB_MOVE_PROMOTES(raw);
    if (pr > 4)
        return MOVE_NONE;
    for (const auto& item : legal) {
        const Move m = item;
        if (from_sq(m) != TB_MOVE_FROM(raw) || to_sq(m) != TB_MOVE_TO(raw))
            continue;
        if (pr ? (type_of(m) != PROMOTION || promotion_type(m) != promotions[pr])
               : (type_of(m) == PROMOTION))
            continue;
        return m;
    }
    return MOVE_NONE;
}

}  // namespace

void configure(const std::string& path) {
    g_loaded = false;
    Path.clear();
    reset_hits();

    if (path.empty() || path == "<empty>") {
        tb_init("");
        return;
    }

    const bool ok = tb_init(path.c_str());
    if (!ok || TB_LARGEST == 0) {
        tb_init("");
        std::cout << "info string syzygy: no usable tables found in " << path
                  << "; probing disabled" << std::endl;
        return;
    }

    g_loaded = true;
    Path     = path;
    std::cout << "info string syzygy: loaded up to " << TB_LARGEST << "-piece tables from "
              << path << std::endl;
}

bool is_loaded() { return g_loaded; }

bool eligible(const Position& pos) {
    if (!g_loaded || ProbeLimit <= 0 || pos.can_castle(ANY_CASTLING))
        return false;
    return popcount(pos.pieces()) <= std::min<unsigned>(TB_LARGEST, unsigned(ProbeLimit));
}

void     reset_hits() { g_hits.store(0, std::memory_order_relaxed); }
uint64_t hits() { return g_hits.load(std::memory_order_relaxed); }

bool interior(const Position& pos, int ply, int depth, Value& value) {
    if (!g_loaded || depth < ProbeDepth || pos.rule50_count() != 0 || !eligible(pos))
        return false;

    const unsigned w = tb_probe_wdl(
        pos.pieces(WHITE), pos.pieces(BLACK), pos.pieces(KING), pos.pieces(QUEEN),
        pos.pieces(ROOK), pos.pieces(BISHOP), pos.pieces(KNIGHT), pos.pieces(PAWN),
        0, 0, ep_sq(pos), pos.side_to_move() == WHITE);
    if (w == TB_RESULT_FAILED)
        return false;

    g_hits.fetch_add(1, std::memory_order_relaxed);

    int outcome = 0;
    if (w == TB_WIN || (!Rule50 && w == TB_CURSED_WIN))
        outcome = 1;
    else if (w == TB_LOSS || (!Rule50 && w == TB_BLESSED_LOSS))
        outcome = -1;
    else
        outcome = 0;

    value = wdl_to_value(outcome, ply);
    return true;
}

bool root(Position& pos, const std::vector<Move>& allowed, RootResult& result) {
    if (!eligible(pos) || allowed.empty())
        return false;

    TbRootMoves results{};
    bool        ok = tb_probe_root_dtz(
        pos.pieces(WHITE), pos.pieces(BLACK), pos.pieces(KING), pos.pieces(QUEEN),
        pos.pieces(ROOK), pos.pieces(BISHOP), pos.pieces(KNIGHT), pos.pieces(PAWN),
        pos.rule50_count(), 0, ep_sq(pos), pos.side_to_move() == WHITE,
        /*hasRepeated=*/true, /*useRule50=*/Rule50, &results);
    if (!ok) {
        ok = tb_probe_root_wdl(
            pos.pieces(WHITE), pos.pieces(BLACK), pos.pieces(KING), pos.pieces(QUEEN),
            pos.pieces(ROOK), pos.pieces(BISHOP), pos.pieces(KNIGHT), pos.pieces(PAWN),
            pos.rule50_count(), 0, ep_sq(pos), pos.side_to_move() == WHITE,
            /*useRule50=*/Rule50, &results);
    }
    if (!ok)
        return false;

    const MoveList<LEGAL> legal(pos);
    if (results.size != legal.size())
        return false;

    int bestRank = -20000;
    result       = RootResult{};
    for (unsigned i = 0; i < results.size; ++i) {
        const auto& row = results.moves[i];
        const Move  m   = decode_tb_move(row.move, legal);
        if (m == MOVE_NONE)
            return false;
        if (std::find(allowed.begin(), allowed.end(), m) == allowed.end())
            continue;

        int  rank = row.tbRank;
        bool mate = false;
        if (pos.is_draw(0)) {
            rank = 0;
        } else {
            StateInfo state;
            pos.do_move(m, state);
            mate = pos.checkers() && !has_legal_move(pos);
            if (pos.is_draw(1))
                rank = 0;
            pos.undo_move(m);
        }

        if (mate) {
            result.move    = m;
            result.rank    = 20000;
            result.outcome = 1;
            result.value   = mate_in(1);
            g_hits.fetch_add(1, std::memory_order_relaxed);
            return true;
        }

        if (rank > bestRank) {
            bestRank       = rank;
            result.move    = m;
            result.rank    = rank;
            result.outcome = rank > 900 ? 1 : (rank < -900 ? -1 : 0);
            result.value   = wdl_to_value(result.outcome, 0);
        }
    }

    if (result.move == MOVE_NONE || std::abs(bestRank) == 900)
        return false;

    g_hits.fetch_add(1, std::memory_order_relaxed);
    return true;
}

}  // namespace boring::Syzygy
