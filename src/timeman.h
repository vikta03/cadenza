// FORGE v2 — clean single-thread chess engine (GPL-3.0-or-later).
// timeman.h — search limits and time allocation.

#ifndef BORING_TIMEMAN_H
#define BORING_TIMEMAN_H

#include <chrono>
#include <cstdint>
#include <vector>

#include "types.h"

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

    bool use_time_management(Color us) const {
        return !movetime && !depth && !nodes && !mate && !infinite
            && (hasOwnClock || time[us] > 0 || inc[us] > 0);
    }
    bool use_time_management() const {
        return !movetime && !depth && !nodes && !mate && !infinite
            && (hasOwnClock || time[WHITE] > 0 || time[BLACK] > 0 || inc[WHITE] > 0 || inc[BLACK] > 0);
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
