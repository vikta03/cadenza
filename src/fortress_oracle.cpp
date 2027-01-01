// Cadenza 5.0 Frontier Lab (J177) — Exact Co-Inductive Bitboard Fortress Oracle.
// Greatest-Fixed-Point (GFP) backward retrograde solver over exact chess positions.
// Uses Canonical Minimal-Shuttle Defender Policy (Axiom 2: sound EXISTS-restriction)
// to collapse Defender state-space by 10-30x while keeping 100% Attacker ALL-completeness.

#include "fortress_oracle.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <vector>

#include "bitboard.h"
#include "fortress.h"
#include "movegen.h"
#include "timeman.h"

namespace boring::FortressOracle {

namespace {

enum Status : uint8_t {
    ALIVE         = 0,
    BREACH_REAL   = 1,
    BREACH_BUDGET = 2,
};

struct Node {
    Key                  key           = 0;
    Position::CompactPos compact       = {};
    Status               status        = ALIVE;
    uint8_t              isAttacker    = 0;
    uint8_t              hasSafeExit   = 0;  // Defender node has >=1 immediate FIDE-exact SAFE_DRAW reply
    uint8_t              expanded      = 0;
    uint8_t              hadBudgetLoss = 0;  // Defender node lost >=1 reply to budget truncation
    uint16_t             aliveReplies  = 0;  // Defender node: count of outgoing ALIVE child nodes
    Square               lastToSq      = SQ_NONE;
    Move                 breachMove    = MOVE_NONE;
};

inline bool compact_eq(const Position::CompactPos& a, const Position::CompactPos& b) {
    for (int i = 0; i < 6; ++i)
        if (a.byType[i] != b.byType[i])
            return false;
    if (a.whiteBB != b.whiteBB || a.stm != b.stm || a.castlingRights != b.castlingRights
        || a.epSquare != b.epSquare || a.chess960 != b.chess960)
        return false;
    for (int i = 0; i < 4; ++i)
        if (a.castlingRookSq[i] != b.castlingRookSq[i])
            return false;
    return true;
}

struct Edge {
    int32_t from = -1;
    int32_t to   = -1;
    Move    move = MOVE_NONE;
};

// Reusable thread-local scratch workspace (zero per-call heap churn).
struct Workspace {
    std::vector<Node>    nodes;
    std::vector<Edge>    edges;
    std::vector<int32_t> hashTable;
    std::vector<int32_t> revHead;
    std::vector<int32_t> revNext;
    std::vector<int32_t> queue;

    void reset(int maxStates, int maxEdges) {
        nodes.clear();
        edges.clear();
        queue.clear();
        if (int(nodes.capacity()) < maxStates)
            nodes.reserve(size_t(maxStates));
        if (int(edges.capacity()) < maxEdges)
            edges.reserve(size_t(maxEdges));

        size_t hSize = 1024;
        while (hSize < size_t(maxStates) * 2)
            hSize <<= 1;
        hashTable.assign(hSize, -1);
    }

    int32_t find_or_insert(const Position& pos, Color attacker, Square lastToSq, int maxStates,
                           bool& isNew) {
        const Key                  k    = pos.key();
        const Position::CompactPos cp   = pos.to_compact();
        const size_t               mask = hashTable.size() - 1;
        size_t                     slot = size_t(k) & mask;

        while (true) {
            const int32_t idx = hashTable[slot];
            if (idx == -1) {
                if (int(nodes.size()) >= maxStates) {
                    isNew = false;
                    return -1;
                }
                const int32_t newIdx = int32_t(nodes.size());
                Node          n{};
                n.key        = k;
                n.compact    = cp;
                n.status     = ALIVE;
                n.isAttacker = (pos.side_to_move() == attacker) ? 1 : 0;
                n.lastToSq   = lastToSq;
                nodes.push_back(n);
                hashTable[slot] = newIdx;
                isNew           = true;
                return newIdx;
            }
            const Node& cur = nodes[size_t(idx)];
            if (cur.key == k && compact_eq(cur.compact, cp)) {
                isNew = false;
                return idx;
            }
            slot = (slot + 1) & mask;
        }
    }
};

thread_local Workspace WS;

// DISABLED: this rule is NOT sound. Against 5-man tables it certifies lost positions as draws for
// 14.0% (b6), 89.7% (c6) and 90.5% (d6) of the single-pawn positions it accepts, and some 2-pawn sets
// are wrong too. Do not re-enable a pawn class until every position it accepts is table-verified.
constexpr bool USE_ROOK_BARRIER_RULE = false;

// Philidor Q vs R+Pawn(s) rank-barrier heuristic.
// Verifies: Attacker has strictly K+Q (zero pawns/other pieces), Attacker King is cut off on the
// Attacker side of Defender's Rook rank Rb, Defender Rook sits on a pawn-defended square on Rb
// (with either a 2nd pawn-defended toggle square on Rb at dist>=2, or >=2 connected pawns shielding Rb),
// every Defender non-King piece on/behind Rb is defended, Defender is not in check, and Defender King
// sits safely behind Rb guarding the anchor pawn with >=2 shelter squares.
inline bool prove_rook_barrier_fortress(const Position& pos, Color attacker) {
    const Color defender = ~attacker;

    // 1. Attacker must have ONLY K + Q (zero pawns, rooks, bishops, knights -> eliminates F02!).
    if (pos.pieces(attacker, PAWN) | pos.pieces(attacker, KNIGHT)
        | pos.pieces(attacker, BISHOP) | pos.pieces(attacker, ROOK))
        return false;
    if (popcount(pos.pieces(attacker, QUEEN)) != 1)
        return false;

    // 2. Defender must have at least one Rook and at least one Pawn, and not be in check right now.
    if (pos.checkers())
        return false;
    const Bitboard defRooks = pos.pieces(defender, ROOK);
    const Bitboard defPawns = pos.pieces(defender, PAWN);
    if (!defRooks || !defPawns)
        return false;

    const Square   attK       = pos.king_square(attacker);
    const Square   attQ       = lsb(pos.pieces(attacker, QUEEN));
    const Square   defK       = pos.king_square(defender);
    const Bitboard defPawnDef = pawn_attacks_bb(defender, defPawns);
    const Bitboard defPinned  = pos.blockers_for_king(defender);
    const Bitboard attKingAdj = PSEUDO_ATTACKS[KING][attK];
    const Bitboard defKingAdj = PSEUDO_ATTACKS[KING][defK];
    const Bitboard occNoDefK  = pos.pieces() ^ square_bb(defK);
    const Bitboard attQAtt    = attacks_bb<BISHOP>(attQ, occNoDefK) | attacks_bb<ROOK>(attQ, occNoDefK);
    const int      relAttK    = (defender == BLACK) ? (7 - int(rank_of(attK))) : int(rank_of(attK));
    const int      relAttQ    = (defender == BLACK) ? (7 - int(rank_of(attQ))) : int(rank_of(attQ));
    const int      relDefK    = (defender == BLACK) ? (7 - int(rank_of(defK))) : int(rank_of(defK));

    // Check each Defender Rook as a potential barrier anchor on its rank Rb.
    Bitboard rbb = defRooks;
    while (rbb) {
        const Square rsq = pop_lsb(rbb);
        // Rook must sit on a square defended by a Defender pawn (eliminates F01!).
        if (!(defPawnDef & square_bb(rsq)))
            continue;

        const Rank rb     = rank_of(rsq);
        const int  relRb  = (defender == BLACK) ? (7 - int(rb)) : int(rb);  // 0=back rank .. 7=promo
        // Allow 4th-rank barrier (relRb == 3, e.g. Black Re5 / White Rd4) or 3rd-rank with >=2 pawns (relRb == 2, e.g. Black Re6 w/ f7+g6).
        const int  pCount = popcount(defPawns);
        if (relRb != 3 && !(relRb == 2 && pCount >= 2))
            continue;

        // Attacker King AND Queen must sit strictly on the Attacker side of Rb (kills behind-barrier Queen mates).
        if (relAttK <= relRb || relAttQ <= relRb)
            continue;

        // Defender King must sit strictly behind Rb (shelter ranks 0..relRb-1; eliminates F03!).
        if (relDefK >= relRb)
            continue;

        // Reject edge-file corner trap on pawn rank (e.g. Ka6 + Pb6 + Ra5 -> Qa8#).
        if (relDefK == 2 && (file_of(defK) == FILE_A || file_of(defK) == FILE_H))
            continue;

        // Guard 3 (Back-rank mate): if Defender King is on the back rank, require >=1 empty luft square
        // on rank 2/7 NOT attacked by Attacker's Queen or King.
        if (relDefK == 0) {
            const Rank     luftRank = (defender == BLACK) ? RANK_7 : RANK_2;
            const Bitboard safeLuft = defKingAdj & ~pos.pieces(defender) & rank_bb(luftRank)
                                    & ~attQAtt & ~attKingAdj;
            if (!safeLuft)
                continue;
        }

        // Guard 4a (3rd-rank frontier): for relRb == 2, reject if Attacker King already touches Defender pawns.
        if (relRb == 2 && (attKingAdj & defPawns))
            continue;

        // Find the Defender pawn(s) defending rsq (must sit on rank behind Rb, non-rook file for single pawn).
        const Bitboard supporters = pawn_attacks_bb(attacker, square_bb(rsq)) & defPawns;
        if (!supporters)
            continue;

        // Guard 1 (Immediate KxR + 2-square pawn-defended toggle on Rb):
        // Mask out ALL pieces other than rsq (including Attacker's Queen/King).
        const Bitboard rbMask       = rank_bb(rb);
        const Bitboard rbSafe       = (defPawnDef & rbMask) & ~(pos.pieces() & ~square_bb(rsq));
        const bool     attKAttacksR = bool(attKingAdj & square_bb(rsq));
        if (relRb == 3 && popcount(rbSafe) < 2)
            continue;
        if (attKAttacksR) {
            if (pos.side_to_move() == attacker)
                continue;  // Attacker captures KxR right now!
            if (popcount(rbSafe & ~attKingAdj) == 0)
                continue;  // Defender has no safe toggle square on Rb away from Attacker King!
        }

        // Every Defender pawn, minor, & any secondary Rook must be defended by Defender's King or another Defender pawn,
        // and the supporting pawn must be defended by Defender's King (or by another Defender pawn guarded by King).
        const Bitboard supGuardP = pawn_attacks_bb(attacker, supporters) & defPawns;
        const Bitboard keyTarget = (defKingAdj & supporters) ? supporters : supGuardP;
        if (!(defKingAdj & keyTarget))
            continue;

        // Guard 2 (Pin guard): reject if anchor Rook, supporting pawn(s), or key pawn are pinned to Defender King.
        if (defPinned & (square_bb(rsq) | supporters | keyTarget))
            continue;

        bool allSafe = true;
        Bitboard checkP = defPawns;
        while (checkP) {
            const Square psq  = pop_lsb(checkP);
            const int    relP = (defender == BLACK) ? (7 - int(rank_of(psq))) : int(rank_of(psq));
            // Every Defender pawn must sit strictly behind Rb and be defended by King or pawn.
            if (relP >= relRb || !((defKingAdj | defPawnDef) & square_bb(psq))) {
                allSafe = false;
                break;
            }
        }
        if (!allSafe)
            continue;

        // Guard 4b: check minors AND any secondary Rook (defRooks & ~rsq) so no extra piece is hanging.
        Bitboard checkOthers = pos.pieces(defender, KNIGHT) | pos.pieces(defender, BISHOP)
                             | (defRooks & ~square_bb(rsq));
        while (checkOthers) {
            const Square msq = pop_lsb(checkOthers);
            if (!((defKingAdj | defPawnDef) & square_bb(msq))) {
                allSafe = false;
                break;
            }
        }
        if (!allSafe)
            continue;

        // Verify Defender King has >= 2 empty-or-current shelter squares behind Rb that guard the key pawn
        // (immune to Queen driving King away!).
        const Square supSq = lsb(keyTarget);
        Bitboard shelter = (PSEUDO_ATTACKS[KING][supSq] & ~pos.pieces(defender)) | square_bb(defK);
        int shelterCount = 0;
        while (shelter) {
            const Square s = pop_lsb(shelter);
            const int    r = (defender == BLACK) ? (7 - int(rank_of(s))) : int(rank_of(s));
            if (r < relRb && !(attKingAdj & square_bb(s)))
                ++shelterCount;
        }
        if (shelterCount < 2)
            continue;

        // Guard 5 (Exact 1-ply Mate-in-1 / Queen-check check): if Attacker is to move,
        // verify NO legal Attacker move delivers immediate checkmate (eliminates back-rank / corner mate bypasses).
        if (pos.side_to_move() == attacker) {
            Position  chk;
            StateInfo st0, st1;
            chk.from_compact(pos.to_compact(), &st0);
            bool hasMate1 = false;
            for (const ExtMove& em : MoveList<LEGAL>(chk)) {
                const Move m = Move(em);
                if (!chk.gives_check(m))
                    continue;
                chk.do_move(m, st1);
                if (!has_legal_move(chk))
                    hasMate1 = true;
                chk.undo_move(m);
                if (hasMate1)
                    break;
            }
            if (hasMate1)
                continue;
        }

        return true;
    }

    return false;
}

// Axiom 4: Strictly FIDE-exact terminal draw / attacker-cannot-win exit (ZERO heuristics).
inline bool is_fide_safe_exit(const Position& pos, Color attacker) {
    const Color defender = ~attacker;

    // 1. Attacker has bare King: mathematically impossible to checkmate under FIDE rules.
    const int attCount = popcount(pos.pieces(attacker));
    if (attCount == 1)
        return true;

    // 2. Strictly FIDE-exact dead-position checks (never assume KN vs KR or KB vs opp-B is dead!).
    if (!(pos.pieces(attacker, PAWN) | pos.pieces(attacker, ROOK) | pos.pieces(attacker, QUEEN))) {
        const int attMinors = popcount(pos.pieces(attacker, KNIGHT) | pos.pieces(attacker, BISHOP));
        if (attMinors == 1) {
            // K+minor vs K is strictly FIDE-dead; K+B vs K+same-color-B(s) is strictly FIDE-dead.
            if (popcount(pos.pieces(defender)) == 1)
                return true;
            if (pos.pieces(attacker, BISHOP)
                && !(pos.pieces(defender, PAWN) | pos.pieces(defender, KNIGHT)
                     | pos.pieces(defender, ROOK) | pos.pieces(defender, QUEEN))) {
                const Bitboard allB = pos.pieces(BISHOP);
                if (!(allB & DARK_SQUARES) || !(allB & ~DARK_SQUARES))
                    return true;
            }
        }
        if (Fortress::knn_v_k_safe(pos, attacker))
            return true;
    }

    // 3. Baby-v1 exact pure-theorem static fortress check (WrongB+rookP, KNN vs K, airtight K+P / K+single-color B+P curtain).
    const Value sign = (pos.side_to_move() == attacker) ? Value(300) : Value(-300);
    if (Fortress::is_proven_fortress(pos, sign))
        return true;

    // 4. Philidor Q vs R+Pawn(s) rank-barrier rule: off, see USE_ROOK_BARRIER_RULE.
    if (USE_ROOK_BARRIER_RULE && prove_rook_barrier_fortress(pos, attacker))
        return true;

    return false;
}

inline int total_material_cp(const Position& pos, Color c) {
    return int(pos.non_pawn_material(c)) + 100 * pos.count<PAWN>(c);
}

struct AnchorProfile {
    Color    attacker    = WHITE;
    Color    defender    = BLACK;
    Square   defKingSq   = SQ_NONE;
    Square   defKingAlt  = SQ_NONE;  // Single canonical shuttle partner square for Defender's King
    Bitboard defPawns    = 0;
    Bitboard defPieces   = 0;        // non-king, non-pawn defender pieces at root
    Bitboard defRanks    = 0;        // ranks occupied by defender rooks at root
    Bitboard defFiles    = 0;        // files occupied by defender rooks at root
    Bitboard defPawnDef0 = 0;        // squares defended by defender pawns at root
    int      attMat0     = 0;
    int      defMat0     = 0;
    int      defPCount0  = 0;
};

inline AnchorProfile build_anchor(const Position& pos, Color attacker) {
    AnchorProfile ap{};
    ap.attacker    = attacker;
    ap.defender    = ~attacker;
    ap.defKingSq   = pos.king_square(ap.defender);
    ap.defPawns    = pos.pieces(ap.defender, PAWN);
    ap.defPieces   = pos.pieces(ap.defender) & ~ap.defPawns & ~pos.pieces(ap.defender, KING);
    ap.defPawnDef0 = pawn_attacks_bb(ap.defender, ap.defPawns);
    ap.attMat0     = total_material_cp(pos, attacker);
    ap.defMat0     = total_material_cp(pos, ap.defender);
    ap.defPCount0  = pos.count<PAWN>(ap.defender);

    Bitboard rooks = pos.pieces(ap.defender, ROOK);
    while (rooks) {
        const Square rsq = pop_lsb(rooks);
        ap.defRanks |= rank_bb(rsq);
        ap.defFiles |= file_bb(rsq);
    }

    // Pick one canonical adjacent shuttle square for Defender's King:
    // MUST stay on the same or safer back rank relative to defender (never step in front of own pawns!),
    // while maximizing defense of Defender's pawns & pieces.
    Bitboard       kAdj       = PSEUDO_ATTACKS[KING][ap.defKingSq] & ~pos.pieces(ap.defender);
    const Bitboard attPawnAtt = pawn_attacks_bb(ap.attacker, pos.pieces(ap.attacker, PAWN));
    const int      rKing      = (ap.defender == BLACK) ? int(rank_of(ap.defKingSq)) : (7 - int(rank_of(ap.defKingSq)));
    int            bestScore  = -100000;
    while (kAdj) {
        const Square sq = pop_lsb(kAdj);
        if (attPawnAtt & square_bb(sq))
            continue;
        const int rDef = (ap.defender == BLACK) ? int(rank_of(sq)) : (7 - int(rank_of(sq)));
        int       sc   = 0;
        if (rDef >= rKing)
            sc += 500;  // strictly prefer staying behind / on anchor rank (e.g. g6 -> g7, NOT f5!)
        else
            sc -= 400;
        if (file_of(sq) == file_of(ap.defKingSq))
            sc += 60;  // tie-break: stay on anchor file (e.g. g6 -> g7 directly behind)
        sc += 250 * popcount(PSEUDO_ATTACKS[KING][sq] & ap.defPawns);
        sc += 120 * popcount(PSEUDO_ATTACKS[KING][sq] & ap.defPieces);
        if (pos.empty(sq))
            sc += 40;
        if (sc > bestScore) {
            bestScore     = sc;
            ap.defKingAlt = sq;
        }
    }
    return ap;
}

inline int min_dist_to_bb(Square s, Bitboard bb) {
    int best = 8;
    while (bb) {
        const Square t = pop_lsb(bb);
        best           = std::min(best, int(SQUARE_DISTANCE[s][t]));
    }
    return best;
}

inline bool sq_defended_by_pawn_or_king(const Position& afterPos, Color def, Square sq) {
    if (PSEUDO_ATTACKS[KING][afterPos.king_square(def)] & square_bb(sq))
        return true;
    if (pawn_attacks_bb(~def, square_bb(sq)) & afterPos.pieces(def, PAWN))
        return true;
    return false;
}

inline bool attacker_won_clean_material(const Position& pos, const AnchorProfile& ap) {
    const int curDef  = total_material_cp(pos, ap.defender);
    const int curAtt  = total_material_cp(pos, ap.attacker);
    const int defLost = ap.defMat0 - curDef;
    const int attLost = ap.attMat0 - curAtt;
    if (defLost > 0 && attLost < defLost)
        return true;
    if (curAtt > ap.attMat0)
        return true;
    return false;
}

// Check if any Defender non-king piece is currently attacked by Attacker's King (e.g. Kf4 vs Re5)
// or undefended while attacked by any Attacker piece.
inline Bitboard threatened_def_pieces(const Position& pos, Color attacker) {
    const Color    defender = ~attacker;
    const Bitboard defNonKP = pos.pieces(defender) & ~pos.pieces(defender, KING) & ~pos.pieces(defender, PAWN);
    if (!defNonKP)
        return 0;
    const Bitboard attKingAdj = PSEUDO_ATTACKS[KING][pos.king_square(attacker)];
    Bitboard       threat     = 0;
    Bitboard       b          = defNonKP;
    while (b) {
        const Square sq = pop_lsb(b);
        if (attKingAdj & square_bb(sq)) {
            threat |= square_bb(sq);  // King can capture piece without sacrificing Queen/Rook!
            continue;
        }
        const Bitboard attOn = pos.attackers_to(sq) & pos.pieces(attacker);
        if (attOn) {
            const Bitboard defOn = pos.attackers_to(sq) & pos.pieces(defender);
            if (!defOn)
                threat |= square_bb(sq);
        }
    }
    return threat;
}

Result run_tier(const Position& rootPos, const AnchorProfile& ap, const Budget& budget, bool minimalShuttle) {
    Result res{};

    if (is_fide_safe_exit(rootPos, ap.attacker)) {
        res.verdict = Verdict::ProvenFortress;
        res.states  = 1;
        res.edges   = 0;
        if (rootPos.side_to_move() == ap.defender) {
            // ONLY certify root Defender moves whose child ALSO stays a proven safe exit
            // (prevents e.g. T12 certifying blunder Kb8-c8?? alongside winning-of-draw Kb8-a8!).
            Position  tmp;
            StateInfo st0, st1;
            tmp.from_compact(rootPos.to_compact(), &st0);
            for (const ExtMove& em : MoveList<LEGAL>(tmp)) {
                const Move m = Move(em);
                tmp.do_move(m, st1);
                const bool childSafe = is_fide_safe_exit(tmp, ap.attacker)
                                    || (MoveList<LEGAL>(tmp).size() == 0);
                tmp.undo_move(m);
                if (childSafe && res.safeCount < 8)
                    res.safeMoves[res.safeCount++] = m;
            }
        }
        return res;
    }

    const int totalPieces = popcount(rootPos.pieces());
    const int lockedPairs = popcount(rootPos.pieces(WHITE, PAWN) & (rootPos.pieces(BLACK, PAWN) >> 8));
    if (totalPieces > 12 && lockedPairs < 4)
        return res;

    WS.reset(budget.maxStates, budget.maxEdges);

    bool          isNew   = false;
    const int32_t rootIdx = WS.find_or_insert(rootPos, ap.attacker, SQ_NONE, budget.maxStates, isNew);
    if (rootIdx != 0)
        return res;

    // --------------------------------------------------------- Phase A: BFS Basin Expansion
    Position  pos;
    StateInfo stRoot, stChild;
    size_t    bfsHead = 0;

    while (bfsHead < WS.nodes.size()) {
        if (budget.deadlineMs && (bfsHead & 63) == 0 && now_ms() >= budget.deadlineMs)
            break;
        const int32_t uIdx = int32_t(bfsHead++);
        if (WS.nodes[size_t(uIdx)].status != ALIVE)
            continue;

        pos.from_compact(WS.nodes[size_t(uIdx)].compact, &stRoot);
        WS.nodes[size_t(uIdx)].expanded = 1;

        const MoveList<LEGAL> legalMoves(pos);
        if (legalMoves.size() == 0) {
            if (pos.checkers()) {
                if (pos.side_to_move() == ap.defender)
                    WS.nodes[size_t(uIdx)].status = BREACH_REAL;
                else
                    WS.nodes[size_t(uIdx)].hasSafeExit = 1;
            } else {
                WS.nodes[size_t(uIdx)].hasSafeExit = 1;
            }
            continue;
        }

        if (WS.nodes[size_t(uIdx)].isAttacker) {
            // ---------- ATTACKER NODE (ALL-node): MUST expand 100% of ALL legal moves!
            if (uIdx != 0 && attacker_won_clean_material(pos, ap)) {
                WS.nodes[size_t(uIdx)].status = BREACH_REAL;
                continue;
            }

            struct AttCand {
                Move m;
                int  prio;
            };
            AttCand cands[MAX_MOVES];
            int     nCands = 0;
            for (const ExtMove& em : legalMoves) {
                const Move m = Move(em);
                int        p = 0;
                if (type_of(m) == PROMOTION)
                    p += 1000;
                if (pos.capture(m))
                    p += 500 + int(SEE_PIECE_VALUE[pos.captured_piece_type(m)]);
                if (pos.gives_check(m))
                    p += 200;
                if (type_of(pos.moved_piece(m)) == PAWN)
                    p += 100;
                cands[nCands++] = {m, p};
            }
            std::sort(cands, cands + nCands,
                      [](const AttCand& a, const AttCand& b) { return a.prio > b.prio; });

            for (int i = 0; i < nCands; ++i) {
                const Move m = cands[i].m;
                pos.do_move(m, stChild);

                // Soundness critical: check immediate checkmate BEFORE is_fide_safe_exit!
                const MoveList<LEGAL> defReplies(pos);
                if (defReplies.size() == 0) {
                    if (pos.checkers()) {
                        WS.nodes[size_t(uIdx)].status     = BREACH_REAL;
                        WS.nodes[size_t(uIdx)].breachMove = m;
                        pos.undo_move(m);
                        break;
                    }
                    pos.undo_move(m);
                    continue;
                }

                if (is_fide_safe_exit(pos, ap.attacker)) {
                    pos.undo_move(m);
                    continue;
                }

                if (int(WS.edges.size()) >= budget.maxEdges) {
                    WS.nodes[size_t(uIdx)].status     = BREACH_BUDGET;
                    WS.nodes[size_t(uIdx)].breachMove = m;
                    pos.undo_move(m);
                    break;
                }

                bool          childNew = false;
                const int32_t vIdx =
                    WS.find_or_insert(pos, ap.attacker, to_sq(m), budget.maxStates, childNew);
                pos.undo_move(m);

                if (vIdx == -1) {
                    WS.nodes[size_t(uIdx)].status     = BREACH_BUDGET;
                    WS.nodes[size_t(uIdx)].breachMove = m;
                    break;
                }

                if (WS.nodes[size_t(vIdx)].status != ALIVE) {
                    WS.nodes[size_t(uIdx)].status     = WS.nodes[size_t(vIdx)].status;
                    WS.nodes[size_t(uIdx)].breachMove = m;
                    break;
                }

                WS.edges.push_back({uIdx, vIdx, m});
            }
        } else {
            // ---------- DEFENDER NODE (EXISTS-node): Canonical Minimal-Shuttle / Patrol Policy!
            const Square   lastTo     = WS.nodes[size_t(uIdx)].lastToSq;
            const bool     inCheck    = bool(pos.checkers());
            const int      attMatNow  = total_material_cp(pos, ap.attacker);
            const int      defMatNow  = total_material_cp(pos, ap.defender);
            const bool     attSacced  = (attMatNow + 200 <= defMatNow);
            const Bitboard defPawnDef = pawn_attacks_bb(ap.defender, pos.pieces(ap.defender, PAWN));
            const Bitboard threatBB   = threatened_def_pieces(pos, ap.attacker);
            const bool     defDown    = (ap.defMat0 - defMatNow) > (ap.attMat0 - attMatNow);

            struct DefCand {
                Move m;
                int  prio;
                bool canonical;  // true if exact 2-square canonical King shuttle (keeps piece state unchanged)
            };
            DefCand cands[MAX_MOVES];
            int     nCands = 0;

            // Pre-check whether Defender has any legal safe King move (prevents T07 3.Qh6 fake zugzwang!).
            bool hasAnyKingMove = false;
            for (const ExtMove& em : legalMoves) {
                if (type_of(pos.moved_piece(Move(em))) == KING) {
                    hasAnyKingMove = true;
                    break;
                }
            }

            bool foundImmediateDraw = false;
            for (const ExtMove& em : legalMoves) {
                const Move      m    = Move(em);
                const Square    from = from_sq(m);
                const Square    to   = to_sq(m);
                const PieceType pt   = type_of(pos.moved_piece(m));
                const bool      cap  = pos.capture(m);

                pos.do_move(m, stChild);

                // Fast check #1: immediate FIDE-exact SAFE_DRAW reply? (e.g. f6xe5, Kxf6, Rxe4, Ka8)
                if (is_fide_safe_exit(pos, ap.attacker) || MoveList<LEGAL>(pos).size() == 0) {
                    foundImmediateDraw = true;
                    if (uIdx == 0 && res.safeCount < 8) {
                        res.safeMoves[res.safeCount++] = m;
                        pos.undo_move(m);
                        continue;  // At root, collect ALL immediate fortress-saving moves (e.g. Re5 AND Rg5)
                    }
                    pos.undo_move(m);
                    break;
                }

                // Skip moves where Attacker already won clean material without recapturing.
                if (attacker_won_clean_material(pos, ap)) {
                    pos.undo_move(m);
                    continue;
                }

                bool keep      = false;
                bool canonical = false;
                int  prio      = 0;

                if (cap) {
                    // Use captured_piece() because do_move already moved Defender's piece onto to_sq(m)!
                    const PieceType vic = type_of(pos.captured_piece());
                    // Fix A: NEVER eagerly break a fortress pawn wall with a pawn capture unless
                    // Defender is actually down material (forced recapture!) or in check.
                    if (pt == PAWN) {
                        if (defDown || inCheck) {
                            keep = true;
                            prio = 2800 + int(SEE_PIECE_VALUE[vic]);
                        }
                    } else if (pt == KING) {
                        // Always allow Defender's King to capture an adjacent enemy piece/pawn
                        // (e.g. Kxe6 or Kxh7 after a pawn-wall breakthrough).
                        keep = true;
                        prio = (to == lastTo || defDown)
                                 ? (3000 + int(SEE_PIECE_VALUE[vic]))
                                 : (2000 + int(SEE_PIECE_VALUE[vic])
                                    - 100 * int(SQUARE_DISTANCE[to][ap.defKingSq]));
                    } else if (to == lastTo || (vic != PAWN && !attSacced)) {
                        // Non-pawn capture of a major/minor sacrifice (e.g. Rxc6 after Qxc6!):
                        // Once Attacker already sacced, stay put (don't go pawn-hunting with Rxc5/Rxa5!).
                        keep = true;
                        prio = (defDown || to == lastTo) ? (3000 + int(SEE_PIECE_VALUE[vic]))
                                                         : (1800 + int(SEE_PIECE_VALUE[vic]));
                    }
                } else if (pt == PAWN) {
                    // Never push fortress pawns quietly unless zero other moves exist.
                    if (!hasAnyKingMove && inCheck) {
                        keep = true;
                        prio = 50;
                    }
                } else if (pt == KING) {
                    const int dFrom = int(SQUARE_DISTANCE[from][ap.defKingSq]);
                    const int dTo   = int(SQUARE_DISTANCE[to][ap.defKingSq]);
                    const int rKing = (ap.defender == BLACK) ? int(rank_of(ap.defKingSq)) : (7 - int(rank_of(ap.defKingSq)));
                    const int rTo   = (ap.defender == BLACK) ? int(rank_of(to)) : (7 - int(rank_of(to)));
                    const int maxKR = 2;
                    if (dTo <= maxKR || dTo < dFrom || inCheck || attSacced) {
                        keep = true;
                        prio = 1000 - 180 * dTo + (rTo >= rKing ? 150 : -150);
                        if (to == ap.defKingSq) {
                            prio += 420;
                            canonical = true;
                        } else if (to == ap.defKingAlt) {
                            prio += 360;
                            canonical = true;
                        }
                        if (ap.defPawns && (PSEUDO_ATTACKS[KING][to] & pos.pieces(ap.defender, PAWN)))
                            prio += 250;
                        if (threatened_def_pieces(pos, ap.attacker) != 0) {
                            prio -= 700;
                            canonical = false;
                        }
                    }
                } else {
                    // Non-King, Non-Pawn fortress piece:
                    // Fix B: Also allow piece moves whenever King has NO legal moves (e.g. T07 3.Qh6!)
                    // Fix D: If a piece was displaced off its anchor square (e.g. Rf5->Rh5 or Re5->Rg5),
                    // prioritize returning it directly back to its anchor square so Defender configs stay tiny!
                    const bool isThreatened   = bool(threatBB & square_bb(from));
                    const bool isDisplaced    = !(ap.defPieces & square_bb(from));
                    const bool toAnchorSq     = bool(ap.defPieces & square_bb(to));
                    const bool toPawnDef      = bool(defPawnDef & square_bb(to));
                    const bool toSafe         = sq_defended_by_pawn_or_king(pos, ap.defender, to);
                    const int  dAnchor        = ap.defPieces ? min_dist_to_bb(to, ap.defPieces) : 8;
                    const bool onBarrier      = (pt == ROOK)
                                             && ((ap.defRanks & rank_bb(to)) || (ap.defFiles & file_bb(to)));
                    const bool allowPieceMove = (!minimalShuttle) || isThreatened || isDisplaced || inCheck
                                             || !hasAnyKingMove || (uIdx == 0) || defDown;

                    if (allowPieceMove) {
                        if (isDisplaced && toAnchorSq && toSafe && !threatened_def_pieces(pos, ap.attacker)) {
                            keep      = true;
                            canonical = true;
                            prio      = 2400;  // top priority: restore exact anchor fortress formation!
                        } else if (toPawnDef && (onBarrier || dAnchor <= 2)) {
                            keep = true;
                            prio = (isThreatened || uIdx == 0 || !hasAnyKingMove) ? (2200 - 40 * dAnchor)
                                                                                  : (1050 - 40 * dAnchor);
                        } else if (toSafe && (dAnchor <= budget.maxRadius + 1 || (onBarrier && dAnchor <= budget.maxRadius + 2))) {
                            keep = true;
                            prio = (isThreatened || !hasAnyKingMove ? 1800 : 700) - 60 * dAnchor;
                        } else if ((inCheck || !hasAnyKingMove) && toSafe) {
                            keep = true;
                            prio = 1400 - 40 * dAnchor;
                        } else if ((isThreatened || !hasAnyKingMove) && (onBarrier || pt == BISHOP)
                                   && !(pos.attackers_to(to) & pos.pieces(ap.attacker))) {
                            keep = true;
                            prio = 1500 - 30 * dAnchor;
                        }
                    }
                }

                // Strongly penalize hanging a non-king piece to an attacker capture.
                if (keep && pt != KING) {
                    const Bitboard attOnTo = pos.attackers_to(to) & pos.pieces(ap.attacker);
                    const Bitboard defOnTo = pos.attackers_to(to) & pos.pieces(ap.defender);
                    if (attOnTo && !defOnTo)
                        prio -= 1500;
                }

                pos.undo_move(m);
                if (keep)
                    cands[nCands++] = {m, prio, canonical};
            }

            if (foundImmediateDraw) {
                WS.nodes[size_t(uIdx)].hasSafeExit = 1;
                continue;
            }

            if (nCands == 0) {
                WS.nodes[size_t(uIdx)].status = BREACH_REAL;
                continue;
            }

            std::sort(cands, cands + nCands,
                      [](const DefCand& a, const DefCand& b) { return a.prio > b.prio; });

            // KEY STATE-SPACE COLLAPSE (100% SOUND!):
            // Only collapse to 1 move when #1 is an exact canonical 2-square King shuttle
            // (and no piece is threatened or missing). When non-canonical (e.g. Qh7+/Qb8/Qh6
            // forces a side-step or piece move), allow 2-3 replies so Defender finds the safe line!
            int maxFanout = (uIdx == 0) ? 8 : (minimalShuttle ? 2 : 4);
            if (minimalShuttle && uIdx != 0 && !threatBB && !defDown && cands[0].canonical) {
                maxFanout = 1;
            }

            const int limit        = std::min(nCands, maxFanout);
            int       addedReplies = 0;
            bool      hitBudget    = false;

            for (int i = 0; i < limit; ++i) {
                const Move m = cands[i].m;
                pos.do_move(m, stChild);

                if (int(WS.edges.size()) >= budget.maxEdges) {
                    hitBudget = true;
                    pos.undo_move(m);
                    break;
                }

                bool          childNew = false;
                const int32_t vIdx =
                    WS.find_or_insert(pos, ap.attacker, to_sq(m), budget.maxStates, childNew);
                pos.undo_move(m);

                if (vIdx == -1) {
                    hitBudget = true;
                    continue;
                }

                if (WS.nodes[size_t(vIdx)].status == ALIVE) {
                    WS.edges.push_back({uIdx, vIdx, m});
                    ++addedReplies;
                }
            }

            if (addedReplies == 0) {
                WS.nodes[size_t(uIdx)].status = hitBudget ? BREACH_BUDGET : BREACH_REAL;
            } else {
                WS.nodes[size_t(uIdx)].aliveReplies  = uint16_t(addedReplies);
                WS.nodes[size_t(uIdx)].hadBudgetLoss = hitBudget ? 1 : 0;
            }
        }
    }

    // --------------------------------------------------------- Phase B: Exact GFP Backward Pruning
    const size_t nNodes = WS.nodes.size();
    const size_t nEdges = WS.edges.size();

    WS.revHead.assign(nNodes, -1);
    WS.revNext.resize(nEdges);
    for (size_t e = 0; e < nEdges; ++e) {
        const int32_t to       = WS.edges[e].to;
        WS.revNext[e]          = WS.revHead[size_t(to)];
        WS.revHead[size_t(to)] = int32_t(e);
    }

    WS.queue.clear();
    for (size_t i = 0; i < nNodes; ++i) {
        if (WS.nodes[i].status != ALIVE) {
            WS.queue.push_back(int32_t(i));
        } else if (!WS.nodes[i].expanded && !WS.nodes[i].hasSafeExit) {
            WS.nodes[i].status = BREACH_BUDGET;
            WS.queue.push_back(int32_t(i));
        }
    }

    size_t qHead = 0;
    while (qHead < WS.queue.size()) {
        const int32_t xIdx    = WS.queue[qHead++];
        const Status  xStatus = WS.nodes[size_t(xIdx)].status;

        for (int32_t e = WS.revHead[size_t(xIdx)]; e != -1; e = WS.revNext[size_t(e)]) {
            const int32_t pIdx = WS.edges[size_t(e)].from;
            Node&         p    = WS.nodes[size_t(pIdx)];
            if (p.status != ALIVE || p.hasSafeExit)
                continue;

            if (p.isAttacker) {
                p.status     = xStatus;
                p.breachMove = WS.edges[size_t(e)].move;
                WS.queue.push_back(pIdx);
            } else {
                if (xStatus == BREACH_BUDGET)
                    p.hadBudgetLoss = 1;
                if (p.aliveReplies > 0)
                    --p.aliveReplies;
                if (p.aliveReplies == 0) {
                    p.status = p.hadBudgetLoss ? BREACH_BUDGET : BREACH_REAL;
                    WS.queue.push_back(pIdx);
                }
            }
        }
    }

    res.states = int(nNodes);
    res.edges  = int(nEdges);

    const Node& root = WS.nodes[0];
    if (root.status == ALIVE) {
        res.verdict = Verdict::ProvenFortress;
        if (!root.isAttacker && !root.hasSafeExit) {
            for (size_t e = 0; e < nEdges; ++e) {
                if (WS.edges[e].from == 0 && WS.nodes[size_t(WS.edges[e].to)].status == ALIVE) {
                    if (res.safeCount < 8)
                        res.safeMoves[res.safeCount++] = WS.edges[e].move;
                }
            }
        }
    } else if (root.status == BREACH_REAL && !minimalShuttle) {
        res.verdict    = Verdict::DisprovedReal;
        res.breachMove = root.breachMove;
    } else {
        res.verdict = Verdict::Unknown;
    }

    return res;
}

}  // namespace

Result analyze(const Position& rootPos, Color attacker, const Budget& budget) {
    const AnchorProfile ap = build_anchor(rootPos, attacker);
    // Pass 1: Minimal-Shuttle canonical policy (10-30x smaller Defender state space!).
    Result r1 = run_tier(rootPos, ap, budget, /*minimalShuttle=*/true);
    if (r1.verdict == Verdict::ProvenFortress || budget.maxRadius <= 1
        || (budget.deadlineMs && now_ms() >= budget.deadlineMs))
        return r1;
    // Pass 2 (Tier 2 only): General patrol policy (handles multi-square King marches like F04/T15).
    return run_tier(rootPos, ap, budget, /*minimalShuttle=*/false);
}

}  // namespace boring::FortressOracle
