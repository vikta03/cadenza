// Faster version of feat.cpp: same inputs for the network, several times less processor time.
// Attack tables instead of walking along rays, ready-made index tables, no sorting. check_feat.py compares it with the original.
#include <immintrin.h>
#include <omp.h>
#include <cstring>
#include <memory>
#include <vector>
#include "feat.h"
using namespace c6;
struct Rec { uint64_t occ; uint8_t pcs[16]; int16_t q, d; uint8_t stm, res, pc, ply; }; static_assert(sizeof(Rec) == 32);
struct Fast {
    U64 mask[2][64]; uint32_t at[2][64]; std::vector<U64> tab;           // sliders: 0 = bishop, 1 = rook
    int16_t rank[12][64][64]; int32_t base[12][12]; bool same[12][12];   // threat index = base[P][Q] + rank[P][from][to]
    uint8_t kb[64];
    Fast() {
        for (int o = 0; o < 2; ++o) for (int s = 0; s < 64; ++s) {
            U64 m = 0; for (int t = 0; t < 64; ++t) if (t != s && (Tab::ray(s, 0, !o, o) >> t & 1)) { int r = t >> 3, f = t & 7, r0 = s >> 3, f0 = s & 7; bool edge = (r == 0 && r0 != 0 && (o ? f == f0 : true)) || (r == 7 && r0 != 7 && (o ? f == f0 : true)) || (f == 0 && f0 != 0 && (o ? r == r0 : true)) || (f == 7 && f0 != 7 && (o ? r == r0 : true)); if (!edge) m |= 1ULL << t; }
            mask[o][s] = m; at[o][s] = uint32_t(tab.size()); const int n = std::popcount(m); for (U64 i = 0; i < (1ULL << n); ++i) tab.push_back(Tab::ray(s, _pdep_u64(i, m), !o, o)); }
        for (int p = 0; p < 12; ++p) { for (int s = 0; s < 64; ++s) for (int t = 0; t < 64; ++t) rank[p][s][t] = int16_t(T.off[p][s] + T.rank[p][s][t]);
            for (int q = 0; q < 12; ++q) { int m = T.map[p % 6][q % 6]; base[p][q] = m < 0 ? -1 : T.base[p] + ((q / 6) * T.ntar[p % 6] + m) * T.pairs[p]; same[p][q] = p % 6 == q % 6; } }
        for (int k = 0; k < 64; ++k) kb[k] = uint8_t((k >> 3) * 4 + (k & 3));
    }
    U64 slide(int o, int s, U64 occ) const { return tab[at[o][s] + _pext_u64(occ, mask[o][s])]; }
};
static const Fast X;
// writes both viewpoints; returns the number of inputs per viewpoint
static int inputs(const Rec& r, int threats, int pp, int32_t* a, int32_t* b, uint8_t& st) {
    U64 bb[12] = {}; uint8_t at[64]; int n = 0; U64 nib[2]; std::memcpy(nib, r.pcs, 16);
    for (U64 o = r.occ; o; o &= o - 1, ++n) { const int s = std::countr_zero(o), c = int(nib[n >> 4] >> (4 * (n & 15))) & 15, p = (c >> 3) * 6 + (c & 7); at[s] = uint8_t(p); bb[p] |= 1ULL << s; }
    const int ku = std::countr_zero(bb[5]), kt = std::countr_zero(bb[11]) ^ 56, mu = ku & 4 ? 7 : 0, mt = kt & 4 ? 7 : 0, x0 = mu, x1 = 56 ^ mt, b0 = X.kb[ku ^ mu] * 768, b1 = X.kb[kt ^ mt] * 768;
    static constexpr uint8_t flip[12] = {6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5}; int k = 0;
    for (U64 o = r.occ; o; o &= o - 1, ++k) { const int s = std::countr_zero(o), p = at[s]; a[k] = b0 + p * 64 + (s ^ x0); b[k] = b1 + flip[p] * 64 + (s ^ x1); }
    if (threats) {
        const U64 noK = r.occ & ~(bb[5] | bb[11]), Q = bb[4] | bb[10]; const U64 can[5] = {0, noK, noK & ~Q, noK & ~Q, noK}; const int lim = k + MAX_TH;
        for (int p = 0; p < 12; ++p) { const int pt = p % 6; if (pt == 5) continue; const int fp = flip[p];
            for (U64 m = bb[p]; m; m &= m - 1) {
                const int s = std::countr_zero(m); U64 t;
                if (pt == 0) t = T.pseudo[p][s] & (bb[1] | bb[7] | bb[3] | bb[9]);   // pawns count only knights and rooks as targets
                else if (pt == 1) t = T.pseudo[p][s] & can[1]; else t = ((pt != 3 ? X.slide(0, s, r.occ) : 0) | (pt != 2 ? X.slide(1, s, r.occ) : 0)) & can[pt];
                for (; t; t &= t - 1) {
                    const int u = std::countr_zero(t), q = at[u], fq = flip[q]; if (X.same[p][q] && s < u) continue;   // a mutual pair is one input
                    if (k >= lim) break;
                    const int s0 = s ^ x0, u0 = u ^ x0, s1 = s ^ x1, u1 = u ^ x1; const bool e = X.same[p][q];
                    a[k] = e && s0 < u0 ? X.base[q][p] + X.rank[q][u0][s0] : X.base[p][q] + X.rank[p][s0][u0];
                    b[k++] = e && s1 < u1 ? X.base[fq][fp] + X.rank[fq][u1][s1] : X.base[fp][fq] + X.rank[fp][s1][u1];
                } } }
        for (int i = n; i < k; ++i) a[i] += N_KA, b[i] += N_KA;
    }
    if (pp) { const U64 all = bb[0] | bb[6]; int c = 0;
        for (U64 m = all; m; m &= m - 1) { const int s = std::countr_zero(m), p = at[s] ? 48 : 0, i0 = p + (s ^ x0) - 8, i1 = 48 - p + (s ^ x1) - 8;
            for (U64 o = T.band[s] & m & (m - 1); o; o &= o - 1) { const int t = std::countr_zero(o), q = at[t] ? 48 : 0, j0 = q + (t ^ x0) - 8, j1 = 48 - q + (t ^ x1) - 8; auto f = [](int i, int j) { const int h = std::max(i, j), l = std::min(i, j); return N_KA + N_TH + h * (h - 1) / 2 + l; };
                a[k + c] = f(i0, j0); b[k + c] = f(i1, j1); if (c < MAX_PP - 1) ++c; } } k += c; }
    Board B; B.occ = r.occ; std::memcpy(B.bb, bb, sizeof bb); st = uint8_t(structure(B)); return k;
}
extern "C" int64_t c6_batch2(const Rec* R, const int64_t* order, int64_t n, int threats, int pp, int64_t cap, int32_t* crow, int32_t* cols, float* q, float* d, uint8_t* res, uint8_t* pc, uint8_t* st, int32_t* tcrow, int32_t* tcols, int64_t F) {
    constexpr int S = MAX_KA + MAX_TH + MAX_PP + 8; static thread_local std::vector<int32_t> tmp, at; if (tmp.size() < size_t(2 * n * S)) tmp.resize(2 * n * S); int32_t* const buf = tmp.data(); static thread_local std::vector<int> cv; cv.resize(n); int* cnt = cv.data();
#pragma omp parallel for schedule(static, 256)
    for (int64_t i = 0; i < n; ++i) { if (i + 8 < n) _mm_prefetch((const char*)&R[order[i + 8]], _MM_HINT_T0); const Rec& r = R[order[i]]; cnt[i] = inputs(r, threats, pp, buf + i * S, buf + (n + i) * S, st[i]); q[i] = r.q / 32000.f; d[i] = r.d / 32000.f; res[i] = r.res; pc[i] = r.pc; }
    int64_t t = 0; for (int v = 0; v < 2; ++v) for (int64_t i = 0; i < n; ++i) { crow[v * n + i] = int32_t(t); t += cnt[i]; } crow[2 * n] = int32_t(t); if (t > cap) return -t;
#pragma omp parallel for schedule(static, 512)
    for (int64_t i = 0; i < 2 * n; ++i) std::memcpy(cols + crow[i], buf + i * S, (crow[i + 1] - crow[i]) * 4);
    if (tcrow) { std::memset(tcrow, 0, (F + 1) * 4); for (int64_t k = 0; k < t; ++k) ++tcrow[cols[k] + 1]; for (int64_t f = 0; f < F; ++f) tcrow[f + 1] += tcrow[f];
        at.assign(tcrow, tcrow + F); int32_t* A = at.data(); for (int64_t i = 0; i < 2 * n; ++i) for (int32_t k = crow[i]; k < crow[i + 1]; ++k) tcols[A[cols[k]]++] = int32_t(i); }
    return t;
}
