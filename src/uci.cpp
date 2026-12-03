// FORGE v2 — clean single-thread chess engine (GPL-3.0-or-later).
// uci.cpp — clean UCI protocol loop (including negative-opponent-clock clamping).

#include "uci.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <deque>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "movegen.h"
#include "nnue_v2.h"
#include "position.h"
#include "search.h"
#include "syzygy.h"
#include "timeman.h"
#include "tt.h"

namespace boring {

bool UCI::Chess960 = false;

namespace {

Position              RootPos;
std::deque<StateInfo> States;
int                   HashMB = UCI::DEFAULT_HASH_MB;

void set_position(const std::string& fen, std::istringstream& is) {
    std::vector<std::string> moves;
    std::string              token;
    while (is >> token)
        moves.push_back(token);

    // Validate the full move list before mutating RootPos.
    Position              validation;
    std::deque<StateInfo> validationStates;
    std::vector<Move>     parsed;
    validationStates.emplace_back();
    validation.set(fen, &validationStates.back(), UCI::Chess960);

    for (const auto& text : moves) {
        const Move m = UCI::to_move(validation, text);
        if (m == MOVE_NONE)
            throw std::runtime_error("invalid position move: " + text);
        parsed.push_back(m);
        validationStates.emplace_back();
        validation.do_move(m, validationStates.back());
    }

    States.clear();
    States.emplace_back();
    RootPos.set(fen, &States.back(), UCI::Chess960);
    for (Move m : parsed) {
        States.emplace_back();
        RootPos.do_move(m, States.back());
    }
}

void cmd_position(std::istringstream& is) {
    std::string token, fen;
    is >> token;

    if (token == "startpos") {
        fen = StartFEN;
        if (is >> token && token != "moves")
            throw std::runtime_error("expected 'moves' after startpos");
    } else if (token == "fen") {
        while (is >> token && token != "moves")
            fen += token + " ";
    } else {
        throw std::runtime_error("position requires 'startpos' or 'fen'");
    }

    set_position(fen, is);
}

void cmd_go(std::istringstream& is) {
    if (!NNUEv2::loaded()) {
        std::cout << "info string error NNUEv2 model not loaded\nbestmove 0000" << std::endl;
        return;
    }

    LimitsType limits;
    limits.startTime = now_ms();

    std::vector<std::string> args;
    std::string              token;
    while (is >> token)
        args.push_back(token);

    auto is_field = [](const std::string& s) {
        return s == "searchmoves" || s == "wtime" || s == "btime" || s == "winc" || s == "binc"
            || s == "movestogo" || s == "depth" || s == "nodes" || s == "movetime" || s == "mate"
            || s == "infinite" || s == "ponder";
    };

    for (size_t i = 0; i < args.size(); ++i) {
        token = args[i];
        if (token == "searchmoves") {
            while (i + 1 < args.size() && !is_field(args[i + 1])) {
                const Move m = UCI::to_move(RootPos, args[++i]);
                if (m != MOVE_NONE
                    && std::find(limits.searchmoves.begin(), limits.searchmoves.end(), m)
                           == limits.searchmoves.end())
                    limits.searchmoves.push_back(m);
            }
            continue;
        }
        if (token == "infinite") {
            limits.infinite = true;
            continue;
        }
        if (token == "ponder") {
            limits.ponder = true;
            continue;
        }
        if (!is_field(token) || ++i >= args.size())
            throw std::runtime_error("invalid or incomplete go field: " + token);

        size_t          used = 0;
        const long long n    = std::stoll(args[i], &used);
        if (used != args[i].size())
            throw std::runtime_error("non-integer go value for " + token);

        // Clamp negative wtime/btime to 0 (e.g. opponent clock expired in Cute Chess).
        if (token == "wtime") {
            limits.time[WHITE] = std::max<long long>(0, n);
            if (RootPos.side_to_move() == WHITE)
                limits.hasOwnClock = true;
        } else if (token == "btime") {
            limits.time[BLACK] = std::max<long long>(0, n);
            if (RootPos.side_to_move() == BLACK)
                limits.hasOwnClock = true;
        } else {
            if (n < 0)
                throw std::runtime_error("negative go value for " + token);
            if (token == "winc")
                limits.inc[WHITE] = n;
            else if (token == "binc")
                limits.inc[BLACK] = n;
            else if (token == "movestogo")
                limits.movestogo = int(std::max<long long>(1, n));
            else if (token == "depth")
                limits.depth = int(std::clamp<long long>(n, 1, MAX_PLY));
            else if (token == "nodes")
                limits.nodes = uint64_t(std::max<long long>(1, n));
            else if (token == "movetime")
                limits.movetime = std::max<long long>(1, n);
            else if (token == "mate")
                limits.mate = int(std::clamp<long long>(n, 1, MAX_PLY));
        }
    }

    // If own clock is already zero (and no movetime/infinite/depth/nodes), return a legal move immediately.
    if (limits.hasOwnClock && !limits.infinite && !limits.movetime && !limits.depth && !limits.nodes
        && !limits.mate && limits.time[RootPos.side_to_move()] == 0) {
        Move fallback = MOVE_NONE;
        for (const ExtMove& m : MoveList<LEGAL>(RootPos)) {
            if (limits.searchmoves.empty()
                || std::find(limits.searchmoves.begin(), limits.searchmoves.end(), Move(m))
                       != limits.searchmoves.end()) {
                fallback = Move(m);
                break;
            }
        }
        std::cout << "bestmove " << UCI::move(fallback) << std::endl;
        return;
    }

    Search::start(RootPos, limits);
}

void cmd_setoption(std::istringstream& is) {
    Search::stop();

    std::string token, name, value;
    is >> token;
    if (token != "name")
        return;
    while (is >> token && token != "value")
        name += (name.empty() ? "" : " ") + token;
    if (token == "value") {
        std::getline(is, value);
        if (!value.empty() && value.front() == ' ')
            value.erase(0, 1);
    }

    auto parse_int = [&](int lo, int hi) {
        return std::clamp(std::stoi(value), lo, hi);
    };
    auto parse_bool = [&]() { return value == "true"; };

    if (name == "Hash") {
        HashMB = parse_int(1, 32768);
        TT.resize(size_t(HashMB));
    } else if (name == "Clear Hash") {
        Search::clear();
    } else if (name == "Threads") {
        Search::set_threads(parse_int(1, 256));
    } else if (name == "Move Overhead") {
        Search::MoveOverhead = parse_int(0, 5000);
    } else if (name == "MultiPV") {
        Search::MultiPV = parse_int(1, 256);
    } else if (name == "Ponder") {
        Search::Ponder.store(parse_bool(), std::memory_order_relaxed);
    } else if (name == "AdaptiveTime") {
        Search::AdaptiveTime = parse_bool();
    } else if (name == "Contempt") {
        Search::Contempt = std::clamp(std::stoi(value), -100, 100);
    } else if (name == "UCI_Chess960") {
        UCI::Chess960 = parse_bool();
    } else if (name == "SyzygyPath") {
        Search::clear();
        Syzygy::configure(value);
    } else if (name == "SyzygyProbeDepth") {
        Syzygy::ProbeDepth = parse_int(1, 100);
    } else if (name == "SyzygyProbeLimit") {
        Syzygy::ProbeLimit = parse_int(0, 7);
    } else if (name == "Syzygy50MoveRule") {
        Syzygy::Rule50 = parse_bool();
    } else if (name == "EvalFile" || name == "NetPath") {
        std::string err;
        Search::wait();
        if (!NNUEv2::load_model(value, err))
            std::cout << "info string error " << name << " " << err << std::endl;
        else {
            Search::clear();
            std::cout << "info string loaded " << NNUEv2::model_path() << std::endl;
        }
#ifdef FORGE_TUNE
    } else if (!value.empty()) {
        Search::set_tune_param(name, std::stoi(value));
#endif
    }
}

#ifndef CADENZA_ID_NAME
#define CADENZA_ID_NAME "Cadenza 4.2"
#endif

void print_uci() {
    std::cout << "id name " << CADENZA_ID_NAME << "\n"
              << "id author Sserwanja Remmy Victor\n"
              << "option name Hash type spin default " << UCI::DEFAULT_HASH_MB
              << " min 1 max 32768\n"
              << "option name Threads type spin default 1 min 1 max 256\n"
              << "option name Move Overhead type spin default 30 min 0 max 5000\n"
              << "option name MultiPV type spin default 1 min 1 max 256\n"
              << "option name Ponder type check default false\n"
              << "option name AdaptiveTime type check default true\n"
              << "option name Contempt type spin default 0 min -100 max 100\n"
              << "option name UCI_Chess960 type check default false\n"
              << "option name SyzygyPath type string default <empty>\n"
              << "option name SyzygyProbeDepth type spin default 1 min 1 max 100\n"
              << "option name SyzygyProbeLimit type spin default 7 min 0 max 7\n"
              << "option name Syzygy50MoveRule type check default true\n"
              << "option name EvalFile type string default " << NNUEv2::model_path() << "\n"
              << "option name NetPath type string default " << NNUEv2::model_path() << "\n"
              << "option name Clear Hash type button\n";
#ifdef FORGE_TUNE
    Search::print_tune_options();
#endif
    std::cout << "uciok" << std::endl;
}

}  // namespace

std::string UCI::square(Square s) {
    return std::string{char('a' + file_of(s)), char('1' + rank_of(s))};
}

std::string UCI::move(Move m) {
    if (m == MOVE_NONE)
        return "0000";
    if (m == MOVE_NULL)
        return "0000";

    const Square from = from_sq(m);
    Square       to   = to_sq(m);

    if (type_of(m) == CASTLING && !UCI::Chess960)
        to = make_square(to > from ? FILE_G : FILE_C, rank_of(from));

    std::string s = UCI::square(from) + UCI::square(to);
    if (type_of(m) == PROMOTION)
        s += " pnbrqk"[promotion_type(m)];
    return s;
}

std::string UCI::value(Value v) {
    std::ostringstream ss;
    if (is_win(v))
        ss << "mate " << (VALUE_MATE - v + 1) / 2;
    else if (is_loss(v))
        ss << "mate " << -(VALUE_MATE + v) / 2;
    else
        ss << "cp " << v;
    return ss.str();
}

Move UCI::to_move(const Position& pos, const std::string& str) {
    std::string low = str;
    for (char& c : low)
        c = char(std::tolower(static_cast<unsigned char>(c)));

    for (const ExtMove& m : MoveList<LEGAL>(pos))
        if (UCI::move(Move(m)) == low)
            return Move(m);
    return MOVE_NONE;
}

void UCI::loop() {
    States.clear();
    States.emplace_back();
    RootPos.set(StartFEN, &States.back(), UCI::Chess960);

    std::string line, token;
    while (std::getline(std::cin, line)) {
        std::istringstream is(line);
        token.clear();
        is >> std::skipws >> token;

        if (token.empty())
            continue;

        try {
            if (token == "quit") {
                Search::stop();
                break;
            } else if (token == "uci") {
                print_uci();
            } else if (token == "isready") {
                std::cout << "readyok" << std::endl;
            } else if (token == "ucinewgame") {
                Search::stop();
                Search::clear();
            } else if (token == "position") {
                Search::stop();
                cmd_position(is);
            } else if (token == "go") {
                Search::stop();
                cmd_go(is);
            } else if (token == "stop") {
                Search::stop();
            } else if (token == "ponderhit") {
                Search::ponderhit();
            } else if (token == "setoption") {
                cmd_setoption(is);
            } else if (token == "eval") {
                Search::stop();
                std::cout << "raw " << NNUEv2::evaluate_full_global(RootPos) << std::endl;
            } else if (token == "d") {
                std::cout << RootPos << std::endl;
            }
        } catch (const std::exception& e) {
            std::cout << "info string error " << e.what() << std::endl;
        }
    }

    Search::stop();
}

}  // namespace boring
