// FORGE v2 — clean single-thread chess engine (GPL-3.0-or-later).
// timeman.cpp — smooth clock allocation across sudden-death, increment, and movestogo controls.

#include "timeman.h"

#include <algorithm>

namespace boring {

void TimeManager::init(const LimitsType& limits, Color us, int ply, TimePoint moveOverhead) {
    init(limits, us, ply, moveOverhead, Config{});
}

void TimeManager::init(const LimitsType& limits, Color us, int ply, TimePoint moveOverhead,
                       const Config& cfg) {
    startTime = limits.startTime;
    clockTime = limits.time[us];

    constexpr TimePoint MAX_SAFE_MS = TimePoint(1) << 40;  // ~34 years; prevents int64 * 100 overflow
    const TimePoint     safeMoveTime = std::clamp<TimePoint>(limits.movetime, 0, MAX_SAFE_MS);

    if (safeMoveTime) {
        optimumTime = 0;
        maximumTime = std::max<TimePoint>(1, safeMoveTime - moveOverhead);
        return;
    }

    if (!limits.use_time_management(us)) {
        optimumTime = maximumTime = 0;
        return;
    }

    const TimePoint safeTime = std::clamp<TimePoint>(limits.time[us], 0, MAX_SAFE_MS);
    const TimePoint safeInc  = std::clamp<TimePoint>(limits.inc[us], 0, MAX_SAFE_MS);
    const TimePoint left     = std::max<TimePoint>(1, safeTime - moveOverhead);
    const int       effPly   = std::min(ply, 60);
    const int       mtg      = limits.movestogo ? std::clamp(limits.movestogo, 1, 40)
                                                : std::max(18, 32 - (14 * effPly) / 60);

    TimePoint base = left / mtg + safeInc * cfg.incPct / 100;

    // Gentle ramp-up from the opening into the middlegame (65% at ply 0 -> 100% by ply 24).
    const int rampPly   = std::min(ply, 24);
    const int rampBase  = std::min(cfg.rampBase, 65);
    const int rampScale = rampBase + (100 - rampBase) * rampPly / 24;
    base                = base * rampScale / 100;

    const TimePoint hardCap =
        (left < 300) ? std::max<TimePoint>(1, std::min<TimePoint>(left * 5 / 10, left > 30 ? left - 25 : left / 2))
                     : std::max<TimePoint>(1, left * 7 / 10);
    const TimePoint cap = std::min(hardCap, std::max<TimePoint>(1, limits.movestogo ? left / 2 : left * 4 / 10));
    optimumTime         = std::clamp<TimePoint>(base, TimePoint(1), cap);
    maximumTime         = std::clamp<TimePoint>(optimumTime * cfg.maxMul10 / 10, optimumTime, hardCap);
}

}  // namespace boring
