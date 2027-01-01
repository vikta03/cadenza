// Turns 32-byte records into index lists for the trainer. OpenMP, no global state.
#include "feat.h"
#include <cstring>
#include <vector>
#include <omp.h>
using namespace c6;
struct Rec { uint64_t occ; uint8_t pcs[16]; int16_t q, d; uint8_t stm, res, pc, ply; };
static_assert(sizeof(Rec) == 32);
static void board(const Rec& r, Board& B) {
    std::memset(&B, 0, sizeof B); B.occ = r.occ; int i = 0;
    for (uint64_t o = r.occ; o; o &= o - 1, ++i) {
        int s = std::countr_zero(o), n = (i & 1) ? r.pcs[i >> 1] >> 4 : r.pcs[i >> 1] & 15, p = (n >> 3) * 6 + (n & 7);
        B.at[s] = int8_t(p); B.bb[p] |= 1ULL << s;
    }
}
extern "C" {
int c6_dims(int* o) { o[0] = N_KA; o[1] = T.total(); o[2] = N_PP; return T.total() == N_TH; }
// crow: [2*n+1] row starts (us rows first, then them rows); cols: features, offset by kind. returns nnz
int64_t c6_batch(const Rec* R, const int64_t* order, int64_t n, int threats, int pp, int64_t cap,
                 int32_t* crow, int32_t* cols, float* q, float* d, uint8_t* res, uint8_t* pc, uint8_t* st,
                 int32_t* tcrow, int32_t* tcols, int64_t F) {
    std::vector<int> cnt(n); 
    const int stride = MAX_KA + (threats ? MAX_TH : 0) + (pp ? MAX_PP : 0);
    // one buffer per calling thread: the loader and the validator call this at the same time.
    // The pointer is taken here because inside an OpenMP region the name would mean the worker's own copy.
    static thread_local std::vector<int32_t> tmp; if (tmp.size() < size_t(2 * n * stride)) tmp.resize(2 * n * stride);
    int32_t* const buf = tmp.data();
#pragma omp parallel for schedule(static, 256)
    for (int64_t i = 0; i < n; ++i) {
        const Rec& r = R[order[i]]; Board B; Lists L; board(r, B); extract(B, L, threats, pp);
        for (int v = 0; v < 2; ++v) {
            int32_t* o = buf + (v * n + i) * stride; int k = 0;
            for (int j = 0; j < L.nka; ++j) o[k++] = L.ka[v][j];
            for (int j = 0; j < L.nth; ++j) o[k++] = N_KA + L.th[v][j];
            for (int j = 0; j < L.npp; ++j) o[k++] = N_KA + N_TH + L.pp[v][j];
            std::sort(o, o + k); cnt[i] = k;
        }
        q[i] = r.q / 32000.f; d[i] = r.d / 32000.f; res[i] = r.res; pc[i] = r.pc; st[i] = uint8_t(structure(B));
    }
    int64_t t = 0; for (int v = 0; v < 2; ++v) for (int64_t i = 0; i < n; ++i) { crow[v * n + i] = int32_t(t); t += cnt[i]; }
    crow[2 * n] = int32_t(t); if (t > cap) return -t;
#pragma omp parallel for schedule(static, 512)
    for (int64_t i = 0; i < 2 * n; ++i) std::memcpy(cols + crow[i], buf + i * stride, (crow[i + 1] - crow[i]) * 4);
    if (tcrow) {  // transpose, for the backward pass
        std::memset(tcrow, 0, (F + 1) * 4);
        for (int64_t k = 0; k < t; ++k) ++tcrow[cols[k] + 1];
        for (int64_t f = 0; f < F; ++f) tcrow[f + 1] += tcrow[f];
        static thread_local std::vector<int32_t> at; at.assign(tcrow, tcrow + F);
        for (int64_t i = 0; i < 2 * n; ++i) for (int32_t k = crow[i]; k < crow[i + 1]; ++k) tcols[at[cols[k]]++] = int32_t(i);
    }
    return t;
}
}
