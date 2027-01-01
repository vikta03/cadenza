// Cadenza 5.0 Frontier Lab (J177) — Exact Co-Inductive Bitboard Fortress Oracle.
// Computes the Greatest Fixed Point (nu-calculus) of a finite 2-player safety game
// over exact chess positions:
//   - Attacker (ALL-node): 100% of legal moves expanded (soundness axiom 1)
//   - Defender (EXISTS-node): compact patrol-zone + recapture + evasion moves (soundness axiom 2)
//   - Budget truncation: pessimistic (unexpanded frontier = BREACH_BUDGET -> 0% false proofs)
//   - Terminal exits: strictly FIDE-exact draws / baby-v1 pure static theorems only

#ifndef BORING_FORTRESS_ORACLE_H
#define BORING_FORTRESS_ORACLE_H

#include <cstdint>

#include "position.h"
#include "types.h"

namespace boring {

namespace FortressOracle {

enum class Verdict : uint8_t {
    Unknown        = 0,
    ProvenFortress = 1,
    DisprovedReal  = 2,
};

struct Result {
    Verdict verdict      = Verdict::Unknown;
    int     states       = 0;
    int     edges        = 0;
    int     safeCount    = 0;
    Move    safeMoves[8] = {};   // Defender-to-move: proven fortress-holding moves at root
    Move    breachMove   = MOVE_NONE;
};

struct Budget {
    int     maxStates  = 12000;
    int     maxEdges   = 220000;
    int     maxRadius  = 1;  // 1 = tight patrol zone (Tier 1), 2 = expanded patrol zone (Tier 2)
    int64_t deadlineMs = 0;  // optional steady_clock ms deadline (0 = no wall deadline)
};

// Pure deterministic Greatest-Fixed-Point co-inductive fortress oracle.
// Zero hot-path footprint: compiled in its own translation unit (src/fortress_oracle.cpp).
Result analyze(const Position& rootPos, Color attacker, const Budget& budget = Budget{});

}  // namespace FortressOracle

}  // namespace boring

#endif  // BORING_FORTRESS_ORACLE_H
