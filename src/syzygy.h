// Cadenza 4.2 — Thread-safe Syzygy tablebase integration (GPL-3.0-or-later; Fathom MIT notices retained).
#pragma once

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

#include "position.h"

namespace boring::Syzygy {

extern std::string Path;
extern int         ProbeDepth;
extern int         ProbeLimit;
extern bool        Rule50;

void     configure(const std::string& path);
bool     is_loaded();
bool     eligible(const Position& pos);
void     reset_hits();
uint64_t hits();

bool interior(const Position& pos, int ply, int depth, Value& value);

struct RootResult {
    Move  move    = MOVE_NONE;
    Value value   = VALUE_NONE;
    int   outcome = 0;  // +1 win, 0 draw, -1 loss
    int   rank    = 0;
};

bool root(Position& pos, const std::vector<Move>& allowed, RootResult& result);

}  // namespace boring::Syzygy
