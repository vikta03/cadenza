// Finds which network inputs (king placement, threats, pawn pairs) change between two boards and applies them to an accumulator.
// Same result as comparing two complete input lists (verify builds check this). Built to touch little memory:
// the eight rays of a square share one cache line, and there are no slider tables.
// Threat and pair weights are stored as value + 128, so that rows can be combined two at a time without widening;
// accumulators are kept in "unpack" order (see order()), fixed once when a net is loaded.
#pragma once
#include <immintrin.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include "bitboard.h"
#ifndef C6_ENGINE_SLIDERS
#define C6_ENGINE_SLIDERS
#endif
#include "c6_feat.h"
namespace c6 {
// White's view. Piece codes: type (P N B R Q K = 0..5) + 8 for Black, 7 = empty. bb: White P..K, then Black P..K. k = own king square as each side sees it.
struct alignas(64) Bd { U64 bb[12]; U64 occ; uint8_t k[2]; alignas(64) uint8_t at[64]; };
struct alignas(64) Lines {
    struct alignas(64) Rays { U64 r[8]; } ray[64];      // N, E, NE, NW, then S, W, SW, SE (0-3 run towards higher squares)
    struct Leap { U64 ps, off; } tab[7][64];            // squares a piece could attack, number of its first input; 6 = black pawn
    int32_t base[16][16], row[16]; alignas(32) U64 kind[8][4];   // base: first input of attacker + target, -1 = not an input; kind: which rays a piece type uses
    Lines() {
        static constexpr int D[8][2] = {{1, 0}, {0, 1}, {1, 1}, {1, -1}, {-1, 0}, {0, -1}, {-1, -1}, {-1, 1}};
        for (int d = 0; d < 8; ++d) for (int s = 0; s < 64; ++s) { U64 b = 0; for (int r = (s >> 3) + D[d][0], f = (s & 7) + D[d][1]; r >= 0 && r < 8 && f >= 0 && f < 8; r += D[d][0], f += D[d][1]) b |= 1ULL << (r * 8 + f); ray[s].r[d] = b; }
        for (int t = 0; t < 7; ++t) for (int s = 0; s < 64; ++s) tab[t][s] = {T.pseudo[t][s], U64(T.off[t][s])};   // T's index 6 is the black pawn too
        for (int p = 0; p < 16; ++p) for (int q = 0; q < 16; ++q) { const int a = p & 7, b = q & 7, m = a < 6 && b < 6 ? T.map[a][b] : -1, P = a + 6 * (p >> 3); base[p][q] = m < 0 ? -1 : T.base[P] + ((q >> 3) * T.ntar[a] + m) * T.pairs[P]; }
        for (int p = 0; p < 16; ++p) row[p] = 64 * (p == 8 ? 6 : (p & 7) < 6 ? p & 7 : 0);
        for (int t = 0; t < 8; ++t) for (int i = 0; i < 4; ++i) kind[t][i] = t == 4 || (t == 3 && i < 2) || (t == 2 && i >= 2) ? ~0ULL : 0;
    }
};
inline const Lines G{};
inline int order(int i) { static constexpr int B[4] = {0, 2, 1, 3}; return (i & ~31) | B[(i >> 3) & 3] << 3 | (i & 7); }   // value stored at place i of a block of 32
struct Table { const int16_t* K; const uint8_t* H; int L; };   // H: threats, then pawn pairs

struct Change {
    static constexpr int CAP = 1024;
    int32_t ix[2][2][CAP], kx[2][2][72]; int n[2], nk[2];   // [viewpoint][0 = subtract, 1 = add]
    uint32_t half[2];                                       // turns "piece code << 6 | square" into each viewpoint
    static __m256i lowest(__m256i x) { return _mm256_and_si256(x, _mm256_sub_epi64(_mm256_setzero_si256(), x)); }
    static __m256i highest(__m256i x) {   // each lane holds squares of one downward ray (S, W, SW, SE): mark everything further down, keep the rest
        const __m256i one = _mm256_setr_epi64x(8, 1, 9, 7), two = _mm256_setr_epi64x(16, 2, 18, 14), four = _mm256_setr_epi64x(32, 4, 36, 28);
        __m256i y = _mm256_srlv_epi64(x, one); y = _mm256_or_si256(y, _mm256_srlv_epi64(y, one)); y = _mm256_or_si256(y, _mm256_srlv_epi64(y, two)); y = _mm256_or_si256(y, _mm256_srlv_epi64(y, four)); return _mm256_andnot_si256(y, x);
    }
    static int number(uint32_t from, uint32_t to) {   // input number of "piece attacks piece"; an equal pair is one input, kept with the higher square first
        const uint32_t both = from ^ to, m = 0u - uint32_t(!(both & 0x1C0) & ((from & 63) < (to & 63))); from ^= both & m; to ^= both & m; const uint32_t p = from >> 6;
        const auto& a = G.tab[0][uint32_t(G.row[p]) + (from & 63)]; return G.base[p][to >> 6] + int(a.off) + std::popcount(_bzhi_u64(a.ps, to & 63));
    }
    void put(int w, uint32_t from, uint32_t to, bool ok) {   // an equal pair attacks both ways: count it from the higher square only
        ix[0][w][n[w]] = number(from ^ half[0], to ^ half[0]); ix[1][w][n[w]] = number(from ^ half[1], to ^ half[1]);
        n[w] += ok & (G.base[from >> 6][to >> 6] >= 0) & !(!((from ^ to) & 0x1C0) & ((from & 63) < (to & 63)));
    }
    void find(const Bd& A, const Bd& B, bool threats) {
        n[0] = n[1] = nk[0] = nk[1] = 0; int bk[2];
        for (int v = 0; v < 2; ++v) { const int ks = B.k[v], m = ks & 4 ? 7 : 0, kk = ks ^ m; bk[v] = ((kk >> 3) * 4 + (kk & 3)) * 768; half[v] = uint32_t(v ? 8 << 6 | (56 ^ m) : m); }
        auto ld = [](const U64* x) { return _mm256_load_si256(reinterpret_cast<const __m256i*>(x)); }; const Bd* X[2] = {&A, &B};
        const __m256i x = _mm256_or_si256(_mm256_or_si256(_mm256_xor_si256(ld(A.bb), ld(B.bb)), _mm256_xor_si256(ld(A.bb + 4), ld(B.bb + 4))), _mm256_xor_si256(ld(A.bb + 8), ld(B.bb + 8)));
        const __m128i y = _mm_or_si128(_mm256_castsi256_si128(x), _mm256_extracti128_si256(x, 1)); const U64 C = U64(_mm_cvtsi128_si64(_mm_or_si128(y, _mm_unpackhi_epi64(y, y))));
        for (int w = 0; w < 2; ++w) for (U64 c = C & X[w]->occ; c; c &= c - 1) { const uint32_t s = uint32_t(std::countr_zero(c)); const uint32_t c2 = uint32_t(X[w]->at[s]) << 6 | s; for (int v = 0; v < 2; ++v) { const int h = int(c2 ^ half[v]); kx[v][w][nk[w]] = bk[v] + h - ((h >> 9) << 7); } ++nk[w]; }   // Black's pieces start at 6 x 64
        if (!threats) return;
        const U64 same = ~C, Q = A.bb[4] | A.bb[10], dg = (Q | A.bb[2] | A.bb[8]) & same, st = (Q | A.bb[3] | A.bb[9]) & same, kn = (A.bb[1] | A.bb[7]) & same; constexpr U64 fA = 0x0101010101010101ULL, fH = fA << 7, fAB = fA * 3, fGH = fA * 0xC0;
        const __m256i U = _mm256_set1_epi64x(int64_t(A.occ | B.occ)), S = _mm256_blend_epi32(_mm256_set1_epi64x(int64_t(st)), _mm256_set1_epi64x(int64_t(dg)), 0xF0), z = _mm256_setzero_si256();
        for (U64 c = C; c; c &= c - 1) {   // unchanged long-range pieces that look at this square, with no other changed square in between
            const int s = std::countr_zero(c); const auto& r = G.ray[s]; alignas(32) U64 nb[8];
            const __m256i u = lowest(_mm256_and_si256(ld(r.r), U)), d = highest(_mm256_and_si256(ld(r.r + 4), U)); _mm256_store_si256(reinterpret_cast<__m256i*>(nb), u); _mm256_store_si256(reinterpret_cast<__m256i*>(nb + 4), d);
            unsigned hit = unsigned(_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(_mm256_and_si256(u, S), z))) | _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(_mm256_and_si256(d, S), z))) << 4) ^ 255;
            for (; hit; hit &= hit - 1) {
                const int i = std::countr_zero(hit), f = std::countr_zero(nb[i]); const uint32_t from = uint32_t(A.at[f]) << 6 | uint32_t(f); const U64 back = r.r[i ^ 4];
                for (int w = 0; w < 2; ++w) { const Bd& Y = *X[w]; const U64 l = back & Y.occ; const int far = i >= 4 ? std::countr_zero(l | 1ULL << 63) : 63 - std::countl_zero(l | 1); const bool here = Y.occ >> s & 1; const int t = here ? s : far; put(w, from, uint32_t(Y.at[t]) << 6 | uint32_t(t), here | (l != 0)); }
            }
        }
        const U64 K1 = (C & ~fA) >> 1 | (C & ~fH) << 1, K2 = (C & ~fAB) >> 2 | (C & ~fGH) << 2;   // unchanged knights and pawns that attack a changed square
        const U64 hop = ((K1 << 16 | K1 >> 16 | K2 << 8 | K2 >> 8) & kn) | (((C & ~fH) >> 7 | (C & ~fA) >> 9) & A.bb[0] & same) | (((C & ~fA) << 7 | (C & ~fH) << 9) & A.bb[6] & same);
        for (U64 a = hop; a; a &= a - 1) { const int f = std::countr_zero(a), p = A.at[f]; const uint32_t from = uint32_t(p) << 6 | uint32_t(f);
            for (U64 b = G.tab[0][G.row[p] + f].ps & C; b; b &= b - 1) { const int t = std::countr_zero(b); put(0, from, uint32_t(A.at[t]) << 6 | uint32_t(t), true); put(1, from, uint32_t(B.at[t]) << 6 | uint32_t(t), true); } }
        for (int w = 0; w < 2; ++w) {   // what the changed pieces themselves attack
            const Bd& Y = *X[w]; const U64 kings = Y.bb[5] | Y.bb[11], q = Y.bb[4] | Y.bb[10]; const U64 never[5] = {kings | q | Y.bb[0] | Y.bb[6] | Y.bb[2] | Y.bb[8], kings, kings | q, kings | q, kings}; const __m256i o = _mm256_set1_epi64x(int64_t(Y.occ));
            for (U64 c = C & Y.occ & ~kings; c; c &= c - 1) {
                const int s = std::countr_zero(c), p = Y.at[s], pt = p & 7; const auto& r = G.ray[s]; const uint32_t from = uint32_t(p) << 6 | uint32_t(s);
                const __m256i m = _mm256_and_si256(_mm256_or_si256(lowest(_mm256_and_si256(ld(r.r), o)), highest(_mm256_and_si256(ld(r.r + 4), o))), ld(G.kind[pt])); const __m128i h = _mm_or_si128(_mm256_castsi256_si128(m), _mm256_extracti128_si256(m, 1));
                const U64 slid = U64(_mm_cvtsi128_si64(_mm_or_si128(h, _mm_unpackhi_epi64(h, h)))), hops = G.tab[0][G.row[p] + s].ps & Y.occ;
                const U64 a0 = (pt < 2 ? hops : slid) & ~never[pt], eq = Y.bb[pt] | Y.bb[pt + 6]; U64 a = a0 & ~eq; const int cnt = std::popcount(a), at = n[w]; n[w] += cnt;
                const uint32_t f0 = from ^ half[0], f1 = from ^ half[1]; const auto &g0 = G.tab[0][uint32_t(G.row[f0 >> 6]) + (f0 & 63)], &g1 = G.tab[0][uint32_t(G.row[f1 >> 6]) + (f1 & 63)]; const int32_t *b0 = G.base[f0 >> 6], *b1 = G.base[f1 >> 6];
                for (int j = 0; j < cnt; j += 3) for (int i = 0; i < 3; ++i, a &= a - 1) {   // three at a time: how many there are is hard to predict
                    const uint32_t t = uint32_t(std::countr_zero(a)) & 63, q2 = Y.at[t], x0 = half[0] & 63, x1 = half[1] & 63;
                    ix[0][w][at + j + i] = b0[q2] + int(g0.off) + std::popcount(_bzhi_u64(g0.ps, t ^ x0)); ix[1][w][at + j + i] = b1[q2 ^ 8] + int(g1.off) + std::popcount(_bzhi_u64(g1.ps, t ^ x1));
                }
                for (U64 b = a0 & eq & ~(~1ULL << s); b; b &= b - 1) { const uint32_t t = uint32_t(std::countr_zero(b)); put(w, from, uint32_t(Y.at[t]) << 6 | t, true); }
            }
            const U64 P = Y.bb[0] | Y.bb[6]; U64 done = 0;
            for (U64 c = C & P; c; c &= c - 1) { const uint32_t s = uint32_t(std::countr_zero(c)), i = uint32_t(Y.at[s]) << 6 | s; done |= 1ULL << s;
                for (U64 b = T.band[s] & P & ~done; b; b &= b - 1) { const uint32_t t = uint32_t(std::countr_zero(b)), j = uint32_t(Y.at[t]) << 6 | t; for (int v = 0; v < 2; ++v) ix[v][w][n[w]] = pair(i ^ half[v], j ^ half[v]); ++n[w]; } }
        }
    }
    static int pair(uint32_t i, uint32_t j) { const int a = int((i & 63) + (i >> 9) * 48) - 8, b = int((j & 63) + (j >> 9) * 48) - 8, h = std::max(a, b), l = std::min(a, b); return N_TH + h * (h - 1) / 2 + l; }
    int count() const { return n[0] + n[1] + nk[0] + nk[1]; }
    // accumulator s of the old board -> accumulator d of the new one, for viewpoint v. After a king move the placement part is swapped as a whole: plus and minus
    // are the placement sums (KingSum) for the new and the old king square, and the placement rows found are not used.
    void apply(const Table& N, int v, const int16_t* s, int16_t* d, const int16_t* plus = nullptr, const int16_t* minus = nullptr) const {
        alignas(64) static const int16_t zero[1024] = {}; const int L = N.L, a = n[1], b = n[0], c = std::min(a, b); const uint8_t* R[2 * CAP + 2]; const int16_t *P[72], *M[72]; auto h = [&](int i) { return N.H + size_t(i) * size_t(L); };
        // one to add with one to subtract first, then what is left over, two of the same kind at a time
        int r = 0; for (int i = 0; i < c; ++i) { R[r++] = h(ix[v][1][i]); R[r++] = h(ix[v][0][i]); }
        const bool more = a > b; for (int i = c, e2 = std::max(a, b); i < e2; ++i) R[r++] = h(ix[v][more][i]);
        R[r] = reinterpret_cast<const uint8_t*>(zero); const int pairs = (r + 1) / 2, ka = plus ? 0 : nk[1], ks = plus ? 0 : nk[0]; P[0] = M[0] = M[1] = zero;
        for (int i = 0; i < ka; ++i) P[i] = N.K + size_t(kx[v][1][i]) * size_t(L);
        for (int i = 0; i < ks; ++i) M[i] = N.K + size_t(kx[v][0][i]) * size_t(L);
        if (plus) { P[0] = plus; M[0] = minus; }
        const bool usual = ka <= 1 && ks <= 2; auto vec = [](const void* p) { return static_cast<const __m256i*>(p); };   // a normal move: one piece appears, one or two disappear
        const __m256i mixed = _mm256_set1_epi16(int16_t(0xFF01)), alike = _mm256_set1_epi16(more ? 0x0101 : int16_t(0xFFFF)), fix = _mm256_set1_epi16(int16_t(128 * (a - b)));
        for (int o = 0; o < L; o += 128) {
            __m256i x[8]; for (int j = 0; j < 8; ++j) x[j] = _mm256_sub_epi16(_mm256_load_si256(vec(s + o) + j), fix);
            if (usual) for (int j = 0; j < 8; ++j) x[j] = _mm256_sub_epi16(_mm256_sub_epi16(_mm256_add_epi16(x[j], _mm256_load_si256(vec(P[0] + o) + j)), _mm256_load_si256(vec(M[0] + o) + j)), _mm256_load_si256(vec(M[1] + o) + j));
            else { for (int i = 0; i < ka; ++i) for (int j = 0; j < 8; ++j) x[j] = _mm256_add_epi16(x[j], _mm256_load_si256(vec(P[i] + o) + j)); for (int i = 0; i < ks; ++i) for (int j = 0; j < 8; ++j) x[j] = _mm256_sub_epi16(x[j], _mm256_load_si256(vec(M[i] + o) + j)); }
            for (int i = 0; i < pairs; ++i) { const __m256i q = i < c ? mixed : alike; const uint8_t *f = R[2 * i] + o, *g = R[2 * i + 1] + o;
                for (int j = 0; j < 4; ++j) { const __m256i u = _mm256_load_si256(vec(f) + j), w = _mm256_load_si256(vec(g) + j); x[2 * j] = _mm256_add_epi16(x[2 * j], _mm256_maddubs_epi16(_mm256_unpacklo_epi8(u, w), q)); x[2 * j + 1] = _mm256_add_epi16(x[2 * j + 1], _mm256_maddubs_epi16(_mm256_unpackhi_epi8(u, w), q)); } }
            for (int j = 0; j < 8; ++j) _mm256_store_si256(reinterpret_cast<__m256i*>(d + o) + j, x[j]);
        }
    }
};
// bias + placement rows of one viewpoint for one king square, brought up to date from the last board it was used for
struct KingSum {
    U64 bb[12];
    void update(const Table& N, int v, int ks, const Bd& B, int16_t* a) {
        const int m = ks & 4 ? 7 : 0, kk = ks ^ m, bk = ((kk >> 3) * 4 + (kk & 3)) * 768, xo = v ? 56 ^ m : m; const int16_t* R[2][64]; int n[2] = {0, 0};
        for (int p = 0; p < 12; ++p) { const U64 was = bb[p], is = B.bb[p]; if (was == is) continue; bb[p] = is; const int16_t* base = N.K + size_t(bk + (v ? (p + 6) % 12 : p) * 64) * size_t(N.L);
            for (int w = 0; w < 2; ++w) for (U64 c = w ? is & ~was : was & ~is; c; c &= c - 1) R[w][n[w]++] = base + size_t(std::countr_zero(c) ^ xo) * size_t(N.L); }
        if (n[0] + n[1] == 0) return;
        for (int o = 0; o < N.L; o += 128) { auto vec = [](const int16_t* p) { return reinterpret_cast<const __m256i*>(p); }; __m256i x[8]; for (int j = 0; j < 8; ++j) x[j] = _mm256_load_si256(vec(a + o) + j);
            for (int i = 0; i < n[1]; ++i) for (int j = 0; j < 8; ++j) x[j] = _mm256_add_epi16(x[j], _mm256_load_si256(vec(R[1][i] + o) + j));
            for (int i = 0; i < n[0]; ++i) for (int j = 0; j < 8; ++j) x[j] = _mm256_sub_epi16(x[j], _mm256_load_si256(vec(R[0][i] + o) + j));
            for (int j = 0; j < 8; ++j) _mm256_store_si256(reinterpret_cast<__m256i*>(a + o) + j, x[j]); }
    }
};
}  // namespace c6
