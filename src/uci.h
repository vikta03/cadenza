// FORGE v2 — clean single-thread chess engine (GPL-3.0-or-later).
// uci.h — UCI protocol loop and formatting utilities.

#ifndef BORING_UCI_H
#define BORING_UCI_H

#include <string>

#include "position.h"
#include "types.h"

namespace boring::UCI {

constexpr int DEFAULT_HASH_MB = 64;

extern bool Chess960;

void        loop();
void        send(const std::string& line);
std::string square(Square s);
std::string move(Move m);
std::string move(Move m, bool chess960);
std::string value(Value v);
Move        to_move(const Position& pos, const std::string& str);

}  // namespace boring::UCI

#endif  // BORING_UCI_H
