// Cadenza 6 — UCI chess engine (GPL-3.0-or-later).
// main.cpp — CLI entry point: UCI mode, bench, perft, and verification self-test.

#include <algorithm>
#include <chrono>
#include <deque>
#include <filesystem>
#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "bitboard.h"
#include "fortress.h"
#include "fortress_oracle.h"
#include "movegen.h"
#include "c6_eval.h"
#include "position.h"
#include "search.h"
#include "tt.h"
#include "uci.h"

#ifndef CADENZA_ID_NAME
#define CADENZA_ID_NAME "Cadenza 6.0-dev"
#endif

using namespace boring;

namespace {

uint64_t perft(Position& pos, int depth) {
    if (depth <= 0)
        return 1;
    MoveList<LEGAL> list(pos);
    if (depth == 1)
        return list.size();
    uint64_t  nodes = 0;
    StateInfo st;
    for (const ExtMove& m : list) {
        pos.do_move(Move(m), st);
        nodes += perft(pos, depth - 1);
        pos.undo_move(Move(m));
    }
    return nodes;
}

// On every legal line of `depth` moves (captures, promotions, castling, en passant, passes): the evaluation that is updated move by
// move must equal the slow one that is worked out from the board. With `lazy`, only the last positions are evaluated, so that the
// update has to cross several moves at once.
uint64_t check_eval_tree(Position& pos, C6::Stack& stack, int depth, bool lazy) {
    const auto check = [&] {
        const Value fast = stack.evaluate(pos), slow = C6::Stack::from_scratch(pos);
        if (fast != slow)
            throw std::runtime_error("evaluation mismatch on " + pos.fen() + ": fast " + std::to_string(fast) + ", slow "
                                     + std::to_string(slow));
        return uint64_t(1);
    };
    uint64_t checked = !lazy || depth == 0 ? check() : 0;
    if (depth == 0)
        return checked;
    StateInfo st;
    if (!pos.checkers()) {
        pos.do_null_move(st);
        checked += check();
        pos.undo_null_move();
    }
    for (const ExtMove& m : MoveList<LEGAL>(pos)) {
        pos.do_move(Move(m), st);
        stack.push(pos);
        checked += check_eval_tree(pos, stack, depth - 1, lazy);
        stack.pop();
        pos.undo_move(Move(m));
    }
    return checked;
}

bool run_selftest() {
    struct PerftCase {
        const char* fen;
        int         depth;
        uint64_t    expected;
    };
    const PerftCase perftCases[] = {
        {StartFEN.c_str(), 4, 197281},
        {"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 3, 97862},
        {"8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 4, 43238},
        {"r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 3, 9467},
        {"rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 3, 62379},
    };

    for (const auto& tc : perftCases) {
        Position  pos;
        StateInfo st;
        pos.set(tc.fen, &st);
        const uint64_t got = perft(pos, tc.depth);
        if (got != tc.expected) {
            std::cerr << "FAIL perft(" << tc.depth << ") on " << tc.fen << ": got " << got
                      << " expected " << tc.expected << std::endl;
            return false;
        }
    }
    std::cout << "PASS perft suite (5 positions)\n";

    // The quick evaluation against the slow one: castling, en passant, promotions, checks, kings crossing the middle files, few men.
    const char* evalFens[] = {
        StartFEN.c_str(),
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3",
        "r2q1r2/pp1k1ppp/2n2n2/3p4/3P4/2N2N2/PP1K1PPP/R2Q1R2 b - - 0 1",
        "8/1P2k3/8/8/8/8/4K1p1/8 w - - 0 1",
    };
    uint64_t totalChecked = 0;
    auto     stack        = std::make_unique<C6::Stack>();
    for (const char* fen : evalFens)
        for (bool lazy : {false, true}) {
            Position  pos;
            StateInfo st;
            pos.set(fen, &st);
            stack->reset(pos);
            totalChecked += check_eval_tree(pos, *stack, 2, lazy);
        }
    std::cout << "PASS incremental NNUE exactness (" << totalChecked << " positions checked, net " << C6::name() << ", "
              << C6::layout() << ")\n";

    // Mate-in-1 and stalemate sanity checks.
    {
        Position  pos;
        StateInfo st;
        pos.set("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", &st);
        Search::clear();
        const auto res = Search::search_sync(pos, 4);
        if (UCI::move(res.bestMove) != "d1d8" || !is_win(res.score)) {
            std::cerr << "FAIL mate-in-1: got " << UCI::move(res.bestMove) << " score " << res.score
                      << std::endl;
            return false;
        }
    }
    {
        Position  pos;
        StateInfo st;
        pos.set("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", &st);
        Search::clear();
        const auto res = Search::search_sync(pos, 4);
        if (res.bestMove != MOVE_NONE) {
            std::cerr << "FAIL stalemate root\n";
            return false;
        }
    }
    std::cout << "PASS tactical & terminal sanity checks\n";

    // Tablebase wins for the queen that the old rook-barrier rule certified as draws.
    for (const char* fen : {"8/8/2pk4/3r4/1K5Q/8/8/8 w - - 0 1", "8/8/1pk5/2r5/5Q2/4K3/8/8 w - - 0 1",
                            "8/6p1/5kp1/7r/1Q6/8/3K4/8 w - - 0 1"}) {
        Position  pos;
        StateInfo st;
        pos.set(fen, &st);
        if (FortressOracle::analyze(pos, WHITE).verdict == FortressOracle::Verdict::ProvenFortress) {
            std::cerr << "FAIL false fortress proof on " << fen << std::endl;
            return false;
        }
    }
    {
        Position  pos;
        StateInfo st;
        pos.set("8/8/8/8/8/4N3/3N4/K1k5 w - - 0 1", &st);  // Nb3#
        if (Fortress::knn_v_k_safe(pos, WHITE)) {
            std::cerr << "FAIL two-knights rule accepts a mate in 1\n";
            return false;
        }
    }
    std::cout << "PASS no false fortress proofs on known wins\n";
    {
        Position  pos;
        StateInfo st;
        pos.set("QQQQQQbk/Q4Qrb/Q5QQ/Q6Q/Q6Q/Q6Q/Q6Q/KQQQQQQQ w - - 0 1", &st);
        if (MoveList<LEGAL>(pos).size() != 263) {
            std::cerr << "FAIL 263-move custom board\n";
            return false;
        }
    }
    std::cout << "PASS crowded custom board\n";
    return true;
}

int run_bench(int depth) {
    const char* benchFens[] = {
        StartFEN.c_str(),
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        "r2q1rk1/ppp2ppp/2n1bn2/2b1p3/4P3/2NP1NP1/PPP2PBP/R1BQ1RK1 b - - 0 8",
        "2rq1rk1/pb1nbppp/1p2pn2/3p4/2PP4/1PN1PN2/PB2BPPP/R2Q1RK1 w - - 0 10",
        "r1bq1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R3KB1R w KQ - 1 9",
        "6k1/5p1p/4p1p1/3pP3/2pP4/2P2K2/5PPP/8 w - - 0 35",
    };

    Search::clear();
    uint64_t totalNodes = 0;
    const auto t0       = std::chrono::steady_clock::now();

    for (const char* fen : benchFens) {
        Position  pos;
        StateInfo st;
        pos.set(fen, &st);
        const auto res = Search::search_sync(pos, depth);
        totalNodes += res.nodes;
        std::cout << "bench " << UCI::move(res.bestMove) << " score " << UCI::value(res.score)
                  << " nodes " << res.nodes << "\n";
    }

    const auto ms = std::max<int64_t>(
        1, std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now() - t0)
               .count());
    std::cout << "bench_total depth=" << depth << " nodes=" << totalNodes << " ms=" << ms
              << " nps=" << (totalNodes * 1000 / ms) << std::endl;
    return 0;
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        int         argIdx = 1;
        std::string model;

        if (argc > 1 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "--version")) {
            std::cout << CADENZA_ID_NAME
                      << " (NNUE: king placement + threats + pawn pairs, 2x768; Lazy SMP; Syzygy; UCI chess engine)\n"
                      << "Author: Sserwanja Remmy Victor (Uganda)\n"
                      << "Usage: cadenza [--net FILE] [selftest | bench [DEPTH [THREADS]] | perft DEPTH [FEN] | pack-net OUTPUT]\n";
            return 0;
        }

        std::string err;
        if (argc > 1 && (std::string(argv[1]) == "--model" || std::string(argv[1]) == "--net")) {
            if (argc < 3)
                throw std::runtime_error("--model requires a file path");
            model  = argv[2];
            argIdx = 3;
        } else if (C6::has_embedded()) {
            model = "<embedded>";
        } else {
            throw std::runtime_error("this build has no network inside: start it with --net FILE");
        }
        Bitboards::init();
        Position::init();
        if (!C6::load(model, err))
            throw std::runtime_error(model + ": " + err);
        Search::init();
        TT.resize(UCI::DEFAULT_HASH_MB);

        if (argIdx < argc) {
            const std::string cmd = argv[argIdx];
            if (cmd == "pack-net") {  // turns a training net into the compact file that is built into the engine
                if (argIdx + 1 >= argc || !C6::save(argv[argIdx + 1], err))
                    throw std::runtime_error(err.empty() ? "pack-net requires an output file" : err);
                std::cout << "packed " << C6::name() << " (" << C6::layout() << ") into " << argv[argIdx + 1] << std::endl;
                return 0;
            }
            if (cmd == "selftest")
                return run_selftest() ? 0 : 1;
            if (cmd == "bench") {
                const int depth = (argIdx + 1 < argc)
                                    ? std::clamp(std::stoi(argv[argIdx + 1]), 1, MAX_PLY)
                                    : 12;
                if (argIdx + 2 < argc)
                    Search::set_threads(std::clamp(std::stoi(argv[argIdx + 2]), 1, 256));
                return run_bench(depth);
            }
            if (cmd == "perft") {
                const int depth = (argIdx + 1 < argc) ? std::max(0, std::stoi(argv[argIdx + 1])) : 4;
                Position  pos;
                StateInfo st;
                pos.set((argIdx + 2 < argc) ? argv[argIdx + 2] : StartFEN, &st);
                std::cout << "nodes: " << perft(pos, depth) << std::endl;
                return 0;
            }
            throw std::runtime_error("unknown command: " + cmd);
        }

        UCI::loop();
        return 0;
    } catch (const std::exception& e) {
        Search::stop();
        std::cerr << "Cadenza error: " << e.what() << std::endl;
        return 2;
    }
}
