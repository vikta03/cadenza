// FORGE v2 — clean single-thread chess engine (GPL-3.0-or-later).
// uci.cpp — clean UCI protocol loop (including negative-opponent-clock clamping).

#include "c6_eval.h"
#include "uci.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cstdlib>
#include <deque>
#include <iostream>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "movegen.h"
#include "position.h"
#include "search.h"
#include "syzygy.h"
#include "timeman.h"
#include "tt.h"

namespace boring {

bool UCI::Chess960 = false;

namespace {

Position              RootPos;
bool                  RootPosValid = true;  // false after a rejected `position` command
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
    RootPosValid = false;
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
    RootPosValid = true;
}

void cmd_go(std::istringstream& is) {
    if (!C6::loaded()) {
        UCI::send("info string error no network is loaded");
        UCI::send("bestmove 0000");
        return;
    }

    // Never search a stale board in place of the one the GUI meant.
    if (!RootPosValid) {
        UCI::send("info string error last position command was rejected");
        UCI::send("bestmove 0000");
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

    constexpr long long MAX_TIME_MS = 1LL << 40;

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
        // Never abandon a `go`: without a bestmove the GUI waits until we lose on time. Unknown
        // fields are skipped, and a missing or malformed value counts as 0.
        if (!is_field(token)) {
            UCI::send("info string ignoring unknown go field: " + token);
            continue;
        }

        long long n = 0;
        if (i + 1 < args.size() && !is_field(args[i + 1])) {
            const std::string& text = args[++i];
            const auto [end, ec]    = std::from_chars(text.data(), text.data() + text.size(), n);
            if (ec == std::errc::result_out_of_range)
                n = text[0] == '-' ? 0 : std::numeric_limits<long long>::max();
            else if (ec != std::errc() || end != text.data() + text.size()) {
                n = 0;
                UCI::send("info string bad go value for " + token + ": " + text);
            }
        } else
            UCI::send("info string missing go value for " + token);

        // Clamp negative wtime/btime to 0 (e.g. opponent clock expired in Cute Chess).
        if (token == "wtime") {
            limits.time[WHITE] = std::clamp<long long>(n, 0, MAX_TIME_MS);
            if (RootPos.side_to_move() == WHITE)
                limits.hasOwnClock = true;
        } else if (token == "btime") {
            limits.time[BLACK] = std::clamp<long long>(n, 0, MAX_TIME_MS);
            if (RootPos.side_to_move() == BLACK)
                limits.hasOwnClock = true;
        } else {
            if (token == "winc")
                limits.inc[WHITE] = std::clamp<long long>(n, 0, MAX_TIME_MS);
            else if (token == "binc")
                limits.inc[BLACK] = std::clamp<long long>(n, 0, MAX_TIME_MS);
            else if (token == "movestogo")
                limits.movestogo = int(std::clamp<long long>(n, 0, 1000));  // 0 = no move limit
            else if (token == "depth")
                limits.depth = int(std::clamp<long long>(n, 1, MAX_PLY));
            else if (token == "nodes")
                limits.nodes = uint64_t(std::max<long long>(1, n));
            else if (token == "movetime")
                limits.movetime = std::clamp<long long>(n, 1, MAX_TIME_MS);
            else if (token == "mate")
                limits.mate = int(std::clamp<long long>(n, 1, MAX_PLY));
        }
    }

    // If own clock and increment are both zero (and not pondering/infinite/bounded), return a legal move immediately.
    if (limits.hasOwnClock && !limits.infinite && !limits.ponder && !limits.movetime && !limits.depth
        && !limits.nodes && !limits.mate && limits.time[RootPos.side_to_move()] == 0
        && limits.inc[RootPos.side_to_move()] == 0) {
        Move fallback = MOVE_NONE;
        for (const ExtMove& m : MoveList<LEGAL>(RootPos)) {
            if (limits.searchmoves.empty()
                || std::find(limits.searchmoves.begin(), limits.searchmoves.end(), Move(m))
                       != limits.searchmoves.end()) {
                fallback = Move(m);
                break;
            }
        }
        UCI::send("bestmove " + UCI::move(fallback, RootPos.is_chess960()));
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
        while (!value.empty() && std::isspace(static_cast<unsigned char>(value.front())))
            value.erase(0, 1);
        while (!value.empty() && std::isspace(static_cast<unsigned char>(value.back())))
            value.pop_back();
    }

    auto parse_int = [&](int lo, int hi) {
        return std::clamp(std::stoi(value), lo, hi);
    };
    auto parse_bool = [&]() { return value == "true"; };

    if (name == "Hash") {
        const int nextHash = parse_int(1, 32768);
        TT.resize(size_t(nextHash));
        HashMB = nextHash;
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
        if (value == C6::name())
            return;
        std::string err;
        Search::wait();
        if (!C6::load(value, err))
            UCI::send("info string error " + name + " " + err);
        else {
            Search::clear();
            UCI::send("info string loaded " + C6::name() + ": " + err);
        }
#ifdef FORGE_TUNE
    } else if (!value.empty()) {
        Search::set_tune_param(name, std::stoi(value));
#endif
    }
}

#ifndef CADENZA_ID_NAME
#define CADENZA_ID_NAME "Cadenza 6.0-dev"
#endif

void print_uci() {
    std::ostringstream ss;
    ss << "id name " << CADENZA_ID_NAME << "\n"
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
       << "option name EvalFile type string default " << (C6::has_embedded() ? "<embedded>" : C6::name()) << "\n"
       << "option name NetPath type string default " << (C6::has_embedded() ? "<embedded>" : C6::name()) << "\n"
       << "option name Clear Hash type button";
    UCI::send(ss.str());
#ifdef FORGE_TUNE
    Search::print_tune_options();
#endif
    UCI::send("uciok");
}

}  // namespace

void UCI::send(const std::string& line) {
    static std::mutex outMutex;
    std::lock_guard<std::mutex> lock(outMutex);
    std::cout << line << std::endl;
}

std::string UCI::square(Square s) {
    return std::string{char('a' + file_of(s)), char('1' + rank_of(s))};
}

std::string UCI::move(Move m, bool chess960) {
    if (m == MOVE_NONE || m == MOVE_NULL)
        return "0000";

    const Square from = from_sq(m);
    Square       to   = to_sq(m);

    if (type_of(m) == CASTLING && !chess960)
        to = make_square(to > from ? FILE_G : FILE_C, rank_of(from));

    std::string s = UCI::square(from) + UCI::square(to);
    if (type_of(m) == PROMOTION)
        s += " pnbrqk"[promotion_type(m)];
    return s;
}

std::string UCI::move(Move m) { return UCI::move(m, UCI::Chess960); }

std::string UCI::value(Value v) {
    std::ostringstream ss;
    if (is_mate_win(v))
        ss << "mate " << (VALUE_MATE - v + 1) / 2;
    else if (is_mate_loss(v))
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
        if (UCI::move(Move(m), pos.is_chess960()) == low)
            return Move(m);
    return MOVE_NONE;
}

void UCI::loop() {
    States.clear();
    States.emplace_back();
    RootPos.set(StartFEN, &States.back(), UCI::Chess960);

    std::string line, token;
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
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
                UCI::send("readyok");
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
                UCI::send("raw " + std::to_string(C6::Stack::from_scratch(RootPos)));
            } else if (token == "d") {
                Search::stop();
                std::ostringstream oss;
                oss << RootPos;
                UCI::send(oss.str());
            }
        } catch (const std::exception& e) {
            UCI::send(std::string("info string error ") + e.what());
        }
    }

    Search::stop();
}

}  // namespace boring
