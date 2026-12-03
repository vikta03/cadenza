// FORGE v2 — clean single-thread chess engine (GPL-3.0-or-later).
// main.cpp — CLI entry point: UCI mode, bench, perft, and verification self-test.

#include <chrono>
#include <deque>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "bitboard.h"
#include "movegen.h"
#include "nnue_v2.h"
#include "position.h"
#include "search.h"
#include "tt.h"
#include "uci.h"

using namespace boring;

namespace {

uint64_t perft(Position& pos, int depth) {
    if (depth == 0)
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

// Recursively verifies that incremental AccumStack matches evaluate_full()
// on every legal move, including captures, promotions, castling, EP, and null moves.
uint64_t check_accum_tree(Position& pos, NNUEv2::ActiveStack& accum, int depth) {
    const Value inc  = accum.evaluate(pos);
    const Value full = NNUEv2::evaluate_full_global(pos);
    if (inc != full)
        throw std::runtime_error("Accumulator mismatch on " + pos.fen() + ": inc="
                                 + std::to_string(inc) + " full=" + std::to_string(full));

    uint64_t checked = 1;
    if (depth == 0)
        return checked;

    StateInfo st;
    if (!pos.checkers()) {
        pos.do_null_move(st);
        accum.push_null();
        const Value ni = accum.evaluate(pos);
        const Value nf = NNUEv2::evaluate_full_global(pos);
        if (ni != nf)
            throw std::runtime_error("Null-move accumulator mismatch on " + pos.fen());
        accum.pop();
        pos.undo_null_move();
        ++checked;
    }

    for (const ExtMove& m : MoveList<LEGAL>(pos)) {
        pos.do_move(Move(m), st);
        accum.push(pos);
        checked += check_accum_tree(pos, accum, depth - 1);
        accum.pop();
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

    // Incremental Wide192 accumulator exactness across rich positions (castling, EP, promos, checks).
    const char* accumFens[] = {
        StartFEN.c_str(),
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3",
    };

    uint64_t totalChecked = 0;
    for (const char* fen : accumFens) {
        Position            pos;
        StateInfo           st;
        NNUEv2::ActiveStack accum(&NNUEv2::weights());
        pos.set(fen, &st);
        accum.reset(pos);
        totalChecked += check_accum_tree(pos, accum, 2);
    }
    std::cout << "PASS incremental NNUEv2 exactness (" << totalChecked << " positions checked)\n";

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
            std::cout << "Cadenza 4.2 (Embedded NNUE-1280PW 32KB + Lazy SMP + Syzygy UCI chess engine)\n"
                      << "Author: Sserwanja Remmy Victor (Uganda)\n"
                      << "Usage: cadenza [--model MODEL.fgn2] [selftest|bench [DEPTH [THREADS]]|perft DEPTH [FEN]]\n";
            return 0;
        }

        std::string err;
        if (argc > 1 && (std::string(argv[1]) == "--model" || std::string(argv[1]) == "--net")) {
            if (argc < 3)
                throw std::runtime_error("--model requires a file path");
            model  = argv[2];
            argIdx = 3;
            if (!NNUEv2::load_model(model, err))
                throw std::runtime_error(model + ": " + err);
        } else if (NNUEv2::has_embedded()) {
            if (!NNUEv2::load_embedded(err))
                throw std::runtime_error("embedded net: " + err);
        } else {
            std::filesystem::path exeDir;
#if defined(__linux__)
            std::error_code ec;
            auto            exe = std::filesystem::read_symlink("/proc/self/exe", ec);
            exeDir              = ec ? std::filesystem::current_path() : exe.parent_path();
#else
            std::error_code ec;
            auto            exe = std::filesystem::weakly_canonical(argv[0], ec);
            exeDir              = ec ? std::filesystem::current_path() : exe.parent_path();
#endif
            const std::filesystem::path candidates[] = {
                exeDir / "cadenza40.fgn2",
                exeDir / "models/cadenza40.fgn2",
                exeDir.parent_path() / "models/cadenza40.fgn2",
                std::filesystem::path("cadenza40.fgn2"),
                std::filesystem::path("models/cadenza40.fgn2"),
            };
            for (const auto& c : candidates) {
                if (std::filesystem::exists(c)) {
                    model = c.string();
                    break;
                }
            }
            if (model.empty())
                model = (exeDir / "cadenza40.fgn2").string();
            if (!NNUEv2::load_model(model, err))
                throw std::runtime_error(model + ": " + err);
        }

        Bitboards::init();
        Position::init();
        Search::init();
        TT.resize(UCI::DEFAULT_HASH_MB);

        if (argIdx < argc) {
            const std::string cmd = argv[argIdx];
            if (cmd == "selftest")
                return run_selftest() ? 0 : 1;
            if (cmd == "bench") {
                const int depth = (argIdx + 1 < argc) ? std::stoi(argv[argIdx + 1]) : 12;
                if (argIdx + 2 < argc)
                    Search::set_threads(std::stoi(argv[argIdx + 2]));
                return run_bench(depth);
            }
            if (cmd == "perft") {
                const int depth = (argIdx + 1 < argc) ? std::stoi(argv[argIdx + 1]) : 4;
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
        std::cerr << "FORGE v2 error: " << e.what() << std::endl;
        return 2;
    }
}
