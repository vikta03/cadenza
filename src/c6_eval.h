// Cadenza 6 evaluation: king placement + threats + pawn pairs, one accumulator per viewpoint, integer output layers.
// Only what a move changed is added or subtracted; c6_delta.h finds those changes.
#pragma once
#include <cstring>
#include <memory>
#include <string>
#include "c6_delta.h"
#include "position.h"
#include "types.h"
namespace boring::C6 {
constexpr int MAX_L = 1024, PLIES = MAX_PLY + 16;
extern uint64_t Generation;                                       // changes with every loaded net
bool        load(const std::string& path, std::string& error);   // "<embedded>", a packed net, or a floating-point training net
bool        save(const std::string& path, std::string& error);   // writes the loaded net in the packed format
bool        loaded();
bool        has_embedded();
std::string name();   // "<embedded>" or the file it came from
std::string layout();
double nonzero_groups();   // share of 4-input groups that are not zero (only counted with -DC6_COUNT)
class Stack {
   public:
    Stack();
    ~Stack();
    void  reset(const Position& pos);
    void  push(const Position& pos) { ++top; board(pos, bd[top]); ok[top][0] = ok[top][1] = false; }
    void  pop() { --top; }
    void  go_to(int ply) { top = ply; }   // timing only
    Value evaluate(const Position& pos);
    static Value from_scratch(const Position& pos);   // independent slow route with the same integer weights
   private:
    static void board(const Position& pos, c6::Bd& b);
    void     compute(int y);
    int16_t* acc(int y, int v);
    int      top = 0;
    uint64_t gen = 0;
    c6::Bd   bd[PLIES];
    bool     ok[PLIES][2];
    int16_t *values = nullptr, *sums = nullptr, *threats = nullptr;   // per ply; per king square: placement only; per viewpoint and board half: threats + pairs only
    c6::KingSum king[128];
    c6::Bd   seen[4];
    const int16_t* king_sum(int v, const c6::Bd& b);
    c6::Change ch;
};
}  // namespace boring::C6
