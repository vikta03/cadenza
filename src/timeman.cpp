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
