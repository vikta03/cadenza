// Shared feature definitions for the Cadenza 6 pilots (trainer and engine use this same file).
// King-placement (32 mirrored buckets x 768), threats (Stockfish 19 target map), pawn pairs (3 files wide).
#pragma once
#include <cstdint>
#include <bit>
#include <algorithm>
namespace c6 {
using U64 = uint64_t;
constexpr int N_KA = 32 * 768, N_TH = 59808, N_PP = 96 * 95 / 2;
constexpr int MAX_KA = 32, MAX_TH = 160, MAX_PP = 128;
// piece code: color*6 + type, color 0 = own, type 0..5 = P N B R Q K
struct Tab {
    U64 pseudo[12][64]{};
    uint8_t rank[12][64][64]{};
    int off[12][64]{}, pairs[12]{}, base[12]{};
    int map[6][6] = {{-1,0,-1,1,-1,-1},{0,1,2,3,4,-1},{0,1,2,3,-1,-1},{0,1,2,3,-1,-1},{0,1,2,3,4,-1},{-1,-1,-1,-1,-1,-1}};
    int ntar[6] = {2,5,4,4,5,0};
    U64 band[64]{};
    static U64 ray(int s, U64 occ, bool diag, bool orth) {
#ifdef C6_ENGINE_SLIDERS
        if (occ) return (diag ? boring::attacks_bb<boring::BISHOP>(boring::Square(s), occ) : 0) | (orth ? boring::attacks_bb<boring::ROOK>(boring::Square(s), occ) : 0);
#endif
        U64 a = 0; int r0 = s >> 3, f0 = s & 7;
        for (int dr = -1; dr <= 1; ++dr) for (int df = -1; df <= 1; ++df) {
            if (!dr && !df) continue;
            bool d = dr && df; if (d ? !diag : !orth) continue;
            for (int r = r0 + dr, f = f0 + df; r >= 0 && r < 8 && f >= 0 && f < 8; r += dr, f += df) { U64 b = 1ULL << (r*8+f); a |= b; if (occ & b) break; }
        }
        return a;
    }
    static U64 leaper(int s, int pt, int c) {
        static const int kn[8][2]={{1,2},{2,1},{2,-1},{1,-2},{-1,-2},{-2,-1},{-2,1},{-1,2}};
        U64 a = 0; int r = s >> 3, f = s & 7; auto put=[&](int R,int F){ if(R>=0&&R<8&&F>=0&&F<8) a|=1ULL<<(R*8+F); };
        if (pt == 1) for (auto& k : kn) put(r+k[0], f+k[1]);
        if (pt == 5) for (int i=-1;i<=1;++i) for (int j=-1;j<=1;++j) if (i||j) put(r+i,f+j);
        if (pt == 0) { int d = c ? -1 : 1; put(r+d,f-1); put(r+d,f+1); }
        return a;
    }
    Tab() {
        int b = 0;
        for (int p = 0; p < 12; ++p) {
            int pt = p % 6, c = p / 6, cum = 0;
            for (int s = 0; s < 64; ++s) {
                U64 a = pt==0||pt==1||pt==5 ? leaper(s,pt,c) : ray(s,0,pt!=3,pt!=2);
                if (pt == 0 && (s < 8 || s > 55)) a = 0;
                pseudo[p][s] = a; off[p][s] = cum; cum += std::popcount(a);
                for (int t = 0; t < 64; ++t) rank[p][s][t] = uint8_t(std::popcount(a & ((1ULL << t) - 1)));
            }
            pairs[p] = cum; base[p] = b; b += 2 * ntar[pt] * cum;
        }
        for (int s = 0; s < 64; ++s) for (int t = 0; t < 64; ++t) if (t != s && std::abs((s&7)-(t&7)) <= 1) band[s] |= 1ULL << t;
    }
    int total() const { return base[11] + 2 * ntar[5] * pairs[11]; }
};
inline const Tab T{};
struct Board { U64 bb[12]; int8_t at[64]; U64 occ; };  // from the "us" side's viewpoint, piece codes relative to us

struct Lists { int ka[2][MAX_KA], th[2][MAX_TH], pp[2][MAX_PP]; int nka = 0, nth = 0, npp = 0; };

// Output section by material structure (idea from Stockfish's development branch, Dec 2026): 8 piece bands x queens x pawn layout x officers.
inline int structure(const Board& B) {
    const int band = (std::popcount(B.occ) - 1) / 4, queens = 2 * (B.bb[4] != 0) + (B.bb[10] != 0);
    constexpr U64 QS = 0x0F0F0F0F0F0F0F0FULL; const U64 p = B.bb[0] | B.bb[6];
    const int layout = !(p & QS) + !(p & ~QS);
    auto extra = [&](int c) { U64 o = B.bb[c+1] | B.bb[c+2] | B.bb[c+3] | B.bb[c+4]; return o & (o - 1); };
    return ((band * 4 + queens) * 3 + layout) * 2 + ((extra(0) | extra(6)) != 0);
}

inline void extract(const Board& B, Lists& L, bool threats, bool pawnpairs) {
    L.nka = L.nth = L.npp = 0;
    const int ku = std::countr_zero(B.bb[5]), kt = std::countr_zero(B.bb[11]) ^ 56;
    const int mu = (ku & 4) ? 7 : 0, mt = (kt & 4) ? 7 : 0;
    const int xo[2] = {mu, 56 ^ mt};
    auto kb = [](int k, int m) { k ^= m; return (k >> 3) * 4 + (k & 3); };
    const int bk[2] = {kb(ku, mu) * 768, kb(kt, mt) * 768};
    auto rel = [](int p, int v) { return v ? (p + 6) % 12 : p; };
    for (U64 o = B.occ; o; o &= o - 1) {
        int s = std::countr_zero(o), p = B.at[s];
        for (int v = 0; v < 2; ++v) L.ka[v][L.nka] = bk[v] + rel(p, v) * 64 + (s ^ xo[v]);
        ++L.nka;
    }
    if (threats)
        for (int p = 0; p < 12; ++p) {
            int pt = p % 6; if (pt == 5) continue;
            for (U64 b = B.bb[p]; b; b &= b - 1) {
                int s = std::countr_zero(b);
                U64 a = (pt == 0 || pt == 1 ? T.pseudo[p][s] : Tab::ray(s, B.occ, pt != 3, pt != 2)) & B.occ;
                for (; a; a &= a - 1) {
                    int t = std::countr_zero(a), q = B.at[t], qt = q % 6, m = T.map[pt][qt];
                    if (m < 0) continue;
                    int idx[2]; 
                    // same-type pairs see each other, so keep one of the two (chosen per viewpoint, after orienting)
                    bool ok[2] = {true, true};
                    for (int v = 0; v < 2; ++v) {
                        int f1 = s ^ xo[v], t1 = t ^ xo[v], P = rel(p, v), Q = rel(q, v);
                        if (pt == qt && f1 < t1) ok[v] = false;
                        idx[v] = T.base[P] + ((Q / 6) * T.ntar[pt] + m) * T.pairs[P] + T.off[P][f1] + T.rank[P][f1][t1];
                    }
                    // both viewpoints always hold the same number of features: a dropped one is replaced by its mirror pair
                    for (int v = 0; v < 2; ++v) if (!ok[v]) {
                        int f1 = t ^ xo[v], t1 = s ^ xo[v], P = rel(q, v), Q = rel(p, v);
                        idx[v] = T.base[P] + ((Q / 6) * T.ntar[pt] + m) * T.pairs[P] + T.off[P][f1] + T.rank[P][f1][t1];
                    }
                    if (pt == qt && s < t) continue;   // count each mutual pair once
                    if (L.nth < MAX_TH) { L.th[0][L.nth] = idx[0]; L.th[1][L.nth] = idx[1]; ++L.nth; }
                }
            }
        }
    if (pawnpairs) {
        U64 all = B.bb[0] | B.bb[6];
        for (U64 b = all; b; b &= b - 1) {
            int s = std::countr_zero(b);
            for (U64 o = T.band[s] & (b & (b - 1)); o; o &= o - 1) {
                int t = std::countr_zero(o);
                for (int v = 0; v < 2; ++v) {
                    int i = 48 * (rel(B.at[s], v) / 6) + (s ^ xo[v]) - 8, j = 48 * (rel(B.at[t], v) / 6) + (t ^ xo[v]) - 8;
                    int hi = std::max(i, j), lo = std::min(i, j);
                    L.pp[v][L.npp] = hi * (hi - 1) / 2 + lo;
                }
                if (L.npp < MAX_PP - 1) ++L.npp;
            }
        }
    }
}
}  // namespace c6
