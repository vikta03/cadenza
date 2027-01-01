// Position filter for Cadenza training data. Same rules, order and random numbers as Stockfish's
// make_skip_predicate (nnue-pytorch 17d9a8f), plus three of our own that are off unless asked for.
#pragma once
#include <array>
#include <cmath>
#include <vector>
#include "sf_lib/binpack.h"
#include "sf_lib/rng.h"
struct FilterConfig {
    bool filtered = true, wld = true; int random_skip = 3, early = 18, soft_early = 32;
    double pc[5] = {-0.2, 0.45, 1.0, 0.95, 0.75}, plyx[4] = {0, 22, 25.5, 29.5}, plyy[4] = {.025, .05, .2, .8};
    double tree_accept = .12; int decided = 1000; double decided_accept = .3;
    double max_piece_skip = .975;   // Stockfish's value: the most common piece count is kept 2.5% of the time
    bool balance = true;        // false switches the piece-count balancing off completely
    bool placeholders = true;   // drop zero scores that only mark "not evaluated"
    bool q_labels = false;      // scores are q*32000 instead of centipawns
    int max_rule50 = 0;         // ours: drop positions with a higher 50-move counter (0 = off)
    bool promotions = false;    // ours: also drop quiet promotions and en passant
};
// Lc0's q -> centipawn formula; reproduces the relabelled files' centipawn scores
inline int q_to_cp(int s) { const double q = s / 32000.0; double q2 = q * q, q5 = q2 * q2 * q, x = 660.6 * q / (1 - 0.9751875 * q5 * q5); return int(std::lround(std::clamp(x, -32000., 32000.))); }
class Filter {
    FilterConfig c; std::array<double, 33> w{}, hist{}; double wt = 0, ht = 0, alpha = 1; std::vector<double> soft; std::vector<int16_t> cp;
    rng::SplitMix64 g; int lp = -1, ls = 32002; uint64_t steps = 0;
    // p = 1 does not fit in 64 bits; Stockfish's plain cast gives 0 without AVX-512, which turns "always drop" into "never drop"
    static uint64_t thr(double p) {
#ifndef C6_PLAIN_CAST   // only check_filter defines this, to compare with Stockfish bit for bit
        if (p >= 1.) return ~0ULL;
#endif
        return static_cast<uint64_t>(p * static_cast<double>(~0ULL));
    }
    double spline(int n) const {
        const double* y = c.pc; double x = n; if (x <= 0) return y[0]; if (x >= 32) return y[4]; int i = std::min(3, int(x / 8)); double t = (x - i * 8.) / 8, t2 = t * t, t3 = t2 * t;
        auto m = [&](int k) { return k == 0 ? y[1] - y[0] : k == 4 ? y[4] - y[3] : (y[k + 1] - y[k - 1]) / 2.; };
        return std::max(0., (2 * t3 - 3 * t2 + 1) * y[i] + (t3 - 2 * t2 + t) * m(i) + (-2 * t3 + 3 * t2) * y[i + 1] + (t3 - t2) * m(i + 1));
    }
    double ramp(double p) const {
        double x[5] = {c.plyx[0], c.plyx[1], c.plyx[2], c.plyx[3], double(c.soft_early)}, y[5] = {c.plyy[0], c.plyy[1], c.plyy[2], c.plyy[3], 1.};
        if (p <= x[0]) return y[0]; if (p >= x[4]) return y[4];
        for (int i = 0; i < 4; ++i) if (p >= x[i] && p <= x[i + 1]) { if (x[i + 1] == x[i]) return y[i]; double t = (p - x[i]) / (x[i + 1] - x[i]); return y[i] + t * (y[i + 1] - y[i]); }
        return 1.;
    }
public:
    enum Why { Keep, NoScore, Placeholder, Early, Random, Tactical, Result, Decided, SoftEarly, Pieces, Rule50, Tree, N };
    explicit Filter(const FilterConfig& cfg, uint64_t seed = 0) : c(cfg) {
        g.state = seed; for (int i = 0; i < 33; ++i) wt += w[i] = spline(i); if (wt <= 0) { w.fill(1.); wt = 33; }
        for (int i = 0; i <= c.soft_early; ++i) soft.push_back(std::clamp(ramp(i), 0., 1.));
        if (c.q_labels) { cp.resize(65536); for (int s = -32768; s < 32768; ++s) cp[s + 32768] = int16_t(std::abs(s) > 32000 ? 32002 : q_to_cp(s)); }
    }
    void new_file() { lp = -1; ls = 32002; }
    Why operator()(binpack::TrainingDataEntry& e) {   // the score in e is only changed while this function runs
        const int16_t raw = e.score; if (c.q_labels && raw != 32002) e.score = cp[raw + 32768]; Why r = decide(e); e.score = raw; return r;
    }
private:
    Why decide(const binpack::TrainingDataEntry& e) {
        if (e.ply == 9999) return e.score == 32002 || g() < thr(1 - std::clamp(c.tree_accept, 0., 1.)) ? Tree : Keep;
        const bool ph = e.ply > lp && ls != 32002 && std::abs(ls) > 100 && e.result != 0 && e.score == 0; lp = e.ply;
        if (e.score == 32002) return NoScore;
        if (ph && c.placeholders) return Placeholder;
        ls = e.score;
        if (e.ply <= c.early) return Early;
        if (c.random_skip && g() < thr(double(c.random_skip) / (c.random_skip + 1))) return Random;
        if (c.filtered && (e.isCapturingMove() || e.isInCheck())) return Tactical;
        if (c.promotions && (e.move.type == chess::MoveType::Promotion || e.move.type == chess::MoveType::EnPassant)) return Tactical;
        if (c.max_rule50 && e.pos.rule50Counter() > c.max_rule50) return Rule50;
        if (c.wld && g() < thr(1 - e.score_result_prob())) return Result;
        if (c.decided > 0 && std::abs(e.score) >= c.decided && g() < thr(1 - std::clamp(c.decided_accept, 0., 1.))) return Decided;
        if (c.soft_early > 0 && e.ply < c.soft_early && g() < thr(1 - soft[e.ply])) return SoftEarly;
        const int n = e.pos.piecesBB().count(); if (n > 32) return Pieces;
        if (!c.balance) return Keep;
        hist[n] += 1; ht += 1; ++steps;
        if (steps == 100 || steps == 500 || steps == 1000 || steps == 2500 || steps == 5000 || (steps > 5000 && steps % 10000 == 0)) {
            double lo = INFINITY; for (int i = 0; i < 33; ++i) if (w[i] > 0 && hist[i] > 0) lo = std::min(lo, (ht * w[i]) / (wt * hist[i]));
            if (lo < INFINITY && lo > 0) alpha = (1. - c.max_piece_skip) / lo;
            if (steps >= 10000 && steps % 10000 == 0) { for (double& x : hist) x *= .5; ht *= .5; }
        }
        double a = w[n] > 0 && hist[n] > 0 ? alpha * ((ht * w[n]) / (wt * hist[n])) : 0; return g() < thr(1. - std::clamp(a, 0., 1.)) ? Pieces : Keep;
    }
};
