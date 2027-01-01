#include "c6_eval.h"
#include <immintrin.h>
#include <sys/mman.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <new>
#include <sstream>
#include <vector>
namespace boring::C6 {
uint64_t Generation = 1;
namespace {
constexpr int QA = 181, SEC = 16, HMAX = 32;   // 1.0 in an accumulator = 181, so that a product of two fits 16 bits
constexpr int CP = 200;                        // centipawns per unit of network output
constexpr int ROUND8 = 128;                    // rounding when products become 8-bit inputs of the deeper layer
template<class T> struct Big {   // aligned to 2 MB pages
    T* p = nullptr;
    void make(size_t k) { std::free(p); const size_t b = (k * sizeof(T) + (2u << 20) - 1) & ~((size_t(2) << 20) - 1); p = static_cast<T*>(std::aligned_alloc(2 << 20, b)); if (!p) throw std::bad_alloc(); madvise(p, b, MADV_HUGEPAGE); std::memset(static_cast<void*>(p), 0, b); }
    ~Big() { std::free(p); }
};
struct alignas(64) Net {
    alignas(64) int16_t bias[MAX_L], fw[SEC][MAX_L];                     // flat layer: products >> 5 (1.0 = 1023.8) times 16-bit weights (1.0 = fs)
    alignas(64) int8_t  w2[SEC][MAX_L / 4][4 * HMAX], w3[SEC][HMAX / 2][4 * HMAX];   // deeper layers: 1.0 = 128 for inputs, 64 for weights
    alignas(64) int32_t b2[SEC][HMAX], b3[SEC][HMAX]; alignas(64) int16_t wo[SEC][4 * HMAX];
    int64_t fb[SEC]; int L = 0, H = 0, fs = 0, os = 0; Big<int16_t> K; Big<uint8_t> T;
} N;
bool Have = false; std::string From;
inline int section(int men) { return std::clamp((men - 2) / 2, 0, SEC - 1); }
inline Value finish(int64_t flat, int64_t deep) {   // flat has scale 32761/32 * fs, deep 32761/256 * os
    const int64_t num = (N.H ? flat * N.os + deep * 8 * N.fs : flat) * CP * 32, den = int64_t(QA * QA) * N.fs * (N.H ? N.os : 1);
    return Value(std::clamp<int64_t>((num + (num < 0 ? -den : den) / 2) / den, -8000, 8000));
}
inline const __m256i* V(const void* p) { return static_cast<const __m256i*>(p); }
inline int32_t sum8(__m256i v) { __m128i x = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1)); x = _mm_add_epi32(x, _mm_shuffle_epi32(x, 0x4E)); return _mm_cvtsi128_si32(_mm_add_epi32(x, _mm_shuffle_epi32(x, 0xB1))); }
inline __m256i dp(__m256i s, __m256i u, __m256i w) {   // adds 4 products of unsigned and signed bytes to each 32-bit sum
#if defined(__AVXVNNI__)
    return _mm256_dpbusd_avx_epi32(s, u, w);
#else
    return _mm256_add_epi32(s, _mm256_madd_epi16(_mm256_maddubs_epi16(u, w), _mm256_set1_epi16(1)));
#endif
}
struct Nonzero { alignas(16) uint16_t ix[256][8]{}; Nonzero() { for (int m = 0; m < 256; ++m) for (int b = 0, c = 0; b < 8; ++b) if (m >> b & 1) ix[m][c++] = uint16_t(b); } };
const Nonzero NZ;

// 32-bit sums (1.0 = 8190) -> bytes (1.0 = 128): first the values cut to 0..1, then their squares cut to -1..1 before squaring
template<int R> inline void activate(const __m256i* s, uint8_t* out) {
    const __m256i order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7), one = _mm256_set1_epi32(8190), z = _mm256_setzero_si256(), h = _mm256_set1_epi32(32), k = _mm256_set1_epi32(1 << 18), top = _mm256_set1_epi32(128); __m256i c[4], q[4];
    for (int r = 0; r < R; ++r) { c[r] = _mm256_srai_epi32(_mm256_add_epi32(_mm256_min_epi32(one, _mm256_max_epi32(z, s[r])), h), 6); const __m256i a = _mm256_min_epi32(one, _mm256_abs_epi32(s[r])); q[r] = _mm256_min_epi32(top, _mm256_srli_epi32(_mm256_add_epi32(_mm256_mullo_epi32(a, a), k), 19)); }
    if constexpr (R == 4) for (int w = 0; w < 2; ++w) { const __m256i* x = w ? q : c; _mm256_store_si256((__m256i*)(out + 32 * w), _mm256_permutevar8x32_epi32(_mm256_packus_epi16(_mm256_packus_epi32(x[0], x[1]), _mm256_packus_epi32(x[2], x[3])), order)); }
    else _mm256_store_si256((__m256i*)out, _mm256_permutevar8x32_epi32(_mm256_packus_epi16(_mm256_packus_epi32(c[0], c[1]), _mm256_packus_epi32(q[0], q[1])), order));
}
// Sum of the listed input groups (4 bytes each) times their weight rows. Two independent sums side by side: a single one would
// have to wait for its own previous addition every time. A function of its own keeps everything in registers.
template<int R> [[gnu::noinline]] void layer(const uint8_t* in, const uint16_t* nz, int n, const int8_t* rows, const int32_t* bias, __m256i* out) {
    const auto group = [&](int i) { int32_t x; std::memcpy(&x, in + 4 * nz[i], 4); return _mm256_set1_epi32(x); }; const auto row = [&](int i) { return V(rows + size_t(nz[i]) * 4 * HMAX); }; const __m256i z = _mm256_setzero_si256(); int i = 0;
    if constexpr (R == 4) {
        __m256i a0 = _mm256_load_si256(V(bias)), a1 = _mm256_load_si256(V(bias) + 1), a2 = _mm256_load_si256(V(bias) + 2), a3 = _mm256_load_si256(V(bias) + 3), b0 = z, b1 = z, b2 = z, b3 = z;
        for (; i + 1 < n; i += 2) { const __m256i u = group(i), v = group(i + 1); const __m256i *p = row(i), *q = row(i + 1); a0 = dp(a0, u, p[0]); a1 = dp(a1, u, p[1]); a2 = dp(a2, u, p[2]); a3 = dp(a3, u, p[3]); b0 = dp(b0, v, q[0]); b1 = dp(b1, v, q[1]); b2 = dp(b2, v, q[2]); b3 = dp(b3, v, q[3]); }
        if (i < n) { const __m256i u = group(i), *p = row(i); a0 = dp(a0, u, p[0]); a1 = dp(a1, u, p[1]); a2 = dp(a2, u, p[2]); a3 = dp(a3, u, p[3]); }
        out[0] = _mm256_add_epi32(a0, b0); out[1] = _mm256_add_epi32(a1, b1); out[2] = _mm256_add_epi32(a2, b2); out[3] = _mm256_add_epi32(a3, b3);
    } else {
        __m256i a0 = _mm256_load_si256(V(bias)), a1 = _mm256_load_si256(V(bias) + 1), b0 = z, b1 = z, c0 = z, c1 = z, d0 = z, d1 = z;
        for (; i + 3 < n; i += 4) { const __m256i u = group(i), v = group(i + 1), w = group(i + 2), x = group(i + 3); const __m256i *p = row(i), *q = row(i + 1), *r = row(i + 2), *t = row(i + 3); a0 = dp(a0, u, p[0]); a1 = dp(a1, u, p[1]); b0 = dp(b0, v, q[0]); b1 = dp(b1, v, q[1]); c0 = dp(c0, w, r[0]); c1 = dp(c1, w, r[1]); d0 = dp(d0, x, t[0]); d1 = dp(d1, x, t[1]); }
        for (; i < n; ++i) { const __m256i u = group(i), *p = row(i); a0 = dp(a0, u, p[0]); a1 = dp(a1, u, p[1]); }
        out[0] = _mm256_add_epi32(_mm256_add_epi32(a0, b0), _mm256_add_epi32(c0, d0)); out[1] = _mm256_add_epi32(_mm256_add_epi32(a1, b1), _mm256_add_epi32(c1, d1));
    }
}
#ifdef C6_COUNT
long Groups = 0, Seen = 0;
#define COUNT(a, b) (Groups += (a), Seen += (b))
#else
#define COUNT(a, b)
#endif
template<int R> inline int64_t deeper(const uint8_t* in, int L, int sec) {   // R registers of 8 neurons per hidden layer
    constexpr int H = 8 * R; uint16_t nz[MAX_L / 4 + 8]; int n = 0; __m128i at = _mm_setzero_si128(); const __m256i z = _mm256_setzero_si256();
    for (int i = 0; i < L; i += 32) { const int m = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_load_si256(V(in + i)), z))) ^ 255; _mm_storeu_si128((__m128i*)(nz + n), _mm_add_epi16(at, _mm_load_si128((const __m128i*)NZ.ix[m]))); n += std::popcount(unsigned(m)); at = _mm_add_epi16(at, _mm_set1_epi16(8)); }
    COUNT(L / 4, n);
    __m256i s[R]; layer<R>(in, nz, n, N.w2[sec][0], N.b2[sec], s); alignas(32) uint8_t e[4 * H]; activate<R>(s, e);
    static constexpr uint16_t ALL[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}; layer<R>(e, ALL, H / 2, N.w3[sec][0], N.b3[sec], s);
    activate<R>(s, e + 2 * H); __m256i t = z;
    for (int i = 0; i < 4 * H; i += 16) t = _mm256_add_epi32(t, _mm256_madd_epi16(_mm256_cvtepu8_epi16(_mm_load_si128((const __m128i*)(e + i))), _mm256_load_si256(V(N.wo[sec] + i))));
    return sum8(t);
}
// Accumulators hold their values in "unpack" order inside each block of 32 (c6::order), so packing two vectors restores the natural order.
Value output(const int16_t* a, const int16_t* b, int sec) {
    const int L = N.L, half = L / 2; const bool deep = N.H; const int16_t* w = N.fw[sec]; alignas(64) uint8_t in[MAX_L];
    const __m256i z = _mm256_setzero_si256(), q = _mm256_set1_epi16(QA), r5 = _mm256_set1_epi16(16), r8 = _mm256_set1_epi16(ROUND8); __m256i s0 = z, s1 = z;
    for (int v = 0; v < 2; ++v) { const int16_t* p = v ? b : a;
        for (int i = 0; i < half; i += 32) {
            auto g = [&](int o) { return _mm256_min_epi16(q, _mm256_max_epi16(z, _mm256_load_si256(V(p + i + o)))); }; const int o = v * half + i;
            const __m256i x = _mm256_mullo_epi16(g(0), g(half)), y = _mm256_mullo_epi16(g(16), g(half + 16));
            s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(_mm256_srli_epi16(_mm256_add_epi16(x, r5), 5), _mm256_load_si256(V(w + o)))); s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(_mm256_srli_epi16(_mm256_add_epi16(y, r5), 5), _mm256_load_si256(V(w + o + 16))));
            if (deep) _mm256_store_si256((__m256i*)(in + o), _mm256_packus_epi16(_mm256_srli_epi16(_mm256_add_epi16(x, r8), 8), _mm256_srli_epi16(_mm256_add_epi16(y, r8), 8)));
        } }
    const int64_t flat = int64_t(sum8(_mm256_add_epi32(s0, s1))) + N.fb[sec];
    return finish(flat, !deep ? 0 : N.H == 32 ? deeper<4>(in, L, sec) : deeper<2>(in, L, sec));
}
const c6::Bd Empty = [] { c6::Bd b; std::memset(static_cast<void*>(&b), 0, sizeof b); std::memset(b.at, 7, sizeof b.at); return b; }();
}  // namespace

double nonzero_groups() {
#ifdef C6_COUNT
    return Groups ? 100. * double(Seen) / double(Groups) : 0;
#else
    return -1;
#endif
}

static bool load_float(std::istream& f, const std::string& path, std::string& error) {   // as the trainer writes it: floating-point weights
    char m[8]; uint32_t h[8];
    if (!f.read(m, 8) || std::memcmp(m, "C6PILOT1", 8) || !f.read((char*)h, 32)) { error = "not a Cadenza 6 net: " + path; return false; }
    const int L = int(h[0]), H = h[3] ? int(h[4]) : 0;
    if (!h[1] || !h[2] || h[3] > 1 || h[5] != SEC || h[7] || L % 128 || L < 128 || L > MAX_L || (H && H != 16 && H != 32)) { error = "unsupported Cadenza 6 net layout"; return false; }
    Have = false; std::vector<float> v; long cut = 0, small = 0;
    auto rd = [&](size_t k) { v.resize(k); return bool(f.read((char*)v.data(), std::streamsize(k * 4))); };
    auto q = [&](double x, double s, int lim) { const long r = std::lrint(x * s); if (std::abs(r) > lim) { ++cut; return r < 0 ? -lim : lim; } return int(r); };
    N.K.make(size_t(c6::N_KA) * L); N.T.make(size_t(c6::N_TH + c6::N_PP) * L);
    for (int i = 0; i < c6::N_KA; ++i) { if (!rd(L)) goto bad; for (int j = 0; j < L; ++j) N.K.p[size_t(i) * L + j] = int16_t(q(v[c6::order(j)], QA, 32767)); }
    for (int i = 0; i < c6::N_TH + c6::N_PP; ++i) { if (!rd(L)) goto bad; const long before = cut; for (int j = 0; j < L; ++j) N.T.p[size_t(i) * L + j] = uint8_t(q(v[j], QA, 127) + 128); small += cut - before; }
    if (!rd(L)) goto bad;
    for (int j = 0; j < L; ++j) N.bias[j] = int16_t(q(v[c6::order(j)], QA, 32767));
    {
        if (!rd(size_t(SEC) * L)) goto bad;
        double big = 0, sum = 0; for (int s = 0; s < SEC; ++s) { double t = 0; for (int j = 0; j < L; ++j) { const double a = std::abs(v[size_t(s) * L + j]); big = std::max(big, a); t += a; } sum = std::max(sum, t); }
        N.fs = 1024; while (N.fs > 1 && (big * N.fs > 32700 || sum * N.fs * 1024 > 2.0e9)) N.fs /= 2;
        for (int s = 0; s < SEC; ++s) for (int j = 0; j < L; ++j) N.fw[s][j] = int16_t(q(v[size_t(s) * L + (j & ~31) + (c6::order(j) & 31)], N.fs, 32767));
        if (!rd(SEC)) goto bad;
        for (int s = 0; s < SEC; ++s) N.fb[s] = std::llrint(double(v[s]) * N.fs * QA * QA / 32);
    }
    if (H) {
        constexpr double ONE = double(QA) * QA / 256;
        if (!rd(size_t(SEC) * H * L)) goto bad;
        for (int s = 0; s < SEC; ++s) for (int j = 0; j < H; ++j) for (int i = 0; i < L; ++i) N.w2[s][i / 4][j * 4 + i % 4] = int8_t(q(v[(size_t(s) * H + j) * L + i], 64, 127));
        if (!rd(size_t(SEC) * H)) goto bad;
        for (int s = 0; s < SEC; ++s) for (int j = 0; j < H; ++j) N.b2[s][j] = int32_t(std::lrint(v[size_t(s) * H + j] * ONE * 64));
        if (!rd(size_t(SEC) * H * 2 * H)) goto bad;
        for (int s = 0; s < SEC; ++s) for (int j = 0; j < H; ++j) for (int i = 0; i < 2 * H; ++i) N.w3[s][i / 4][j * 4 + i % 4] = int8_t(q(v[(size_t(s) * H + j) * 2 * H + i], 64, 127));
        if (!rd(size_t(SEC) * H)) goto bad;
        for (int s = 0; s < SEC; ++s) for (int j = 0; j < H; ++j) N.b3[s][j] = int32_t(std::lrint(v[size_t(s) * H + j] * 128 * 64));
        if (!rd(size_t(SEC) * 4 * H)) goto bad;
        double big = 0; for (float x : v) big = std::max(big, double(std::abs(x))); N.os = 4096; while (N.os > 1 && big * N.os > 32700) N.os /= 2;
        for (int s = 0; s < SEC; ++s) for (int i = 0; i < 4 * H; ++i) N.wo[s][i] = int16_t(q(v[size_t(s) * 4 * H + i], N.os, 32767));
    }
    if (f.peek() != EOF) goto bad;
    N.L = L; N.H = H; ++Generation; Have = true; error = layout() + ", weights cut to fit: " + std::to_string(cut) + " (" + std::to_string(small) + " of them threats or pairs)"; return true;
bad:
    error = "Cadenza 6 net has the wrong size"; return false;
}

// Packed format, little-endian: 8 letters, 12 numbers, a check sum, then the integer weights exactly as the engine uses them.
namespace {
constexpr char PACKED[9] = "CADENZA6"; constexpr uint32_t VERSION = 1;
struct Header { char magic[8]; uint32_t version, width, hidden, sections, qa, fs, os, kings, threats, pairs, spare[2]; uint64_t sum; };
static_assert(sizeof(Header) == 64);
template<class F> bool parts(F&& f) {   // every table of the net, in file order; the deeper layers only when the net has them
    return f(N.K.p, size_t(c6::N_KA) * size_t(N.L) * 2) && f(N.T.p, size_t(c6::N_TH + c6::N_PP) * size_t(N.L)) && f(N.bias, sizeof N.bias) && f(N.fw, sizeof N.fw) && f(N.fb, sizeof N.fb)
        && (!N.H || (f(N.w2, sizeof N.w2) && f(N.w3, sizeof N.w3) && f(N.b2, sizeof N.b2) && f(N.b3, sizeof N.b3) && f(N.wo, sizeof N.wo)));
}
uint64_t checksum(uint64_t s, const void* p, size_t n) {   // all tables are a multiple of 8 bytes long
    const auto* b = static_cast<const uint8_t*>(p); for (size_t i = 0; i < n; i += 8) { uint64_t x; std::memcpy(&x, b + i, 8); s = (s ^ x) * 0x9E3779B97F4A7C15ULL; s ^= s >> 29; } return s;
}
bool load_packed(const uint8_t* d, size_t n, std::string& error) {
    Header h; if (n < sizeof h) { error = "not a Cadenza 6 net"; return false; } std::memcpy(&h, d, sizeof h);
    if (std::memcmp(h.magic, PACKED, 8) || h.version != VERSION) { error = "not a Cadenza 6 net of version " + std::to_string(VERSION); return false; }
    if (h.width % 128 || h.width < 128 || h.width > uint32_t(MAX_L) || (h.hidden && h.hidden != 16 && h.hidden != 32) || h.sections != uint32_t(SEC) || h.qa != uint32_t(QA) || !h.fs || (h.hidden && !h.os)
        || h.kings != uint32_t(c6::N_KA) || h.threats != uint32_t(c6::N_TH) || h.pairs != uint32_t(c6::N_PP)) { error = "unsupported Cadenza 6 net layout"; return false; }
    // look at the size and the check sum before anything of the current net is touched
    size_t want = (size_t(c6::N_KA) * 2 + size_t(c6::N_TH + c6::N_PP)) * h.width + sizeof N.bias + sizeof N.fw + sizeof N.fb; if (h.hidden) want += sizeof N.w2 + sizeof N.w3 + sizeof N.b2 + sizeof N.b3 + sizeof N.wo;
    if (n - sizeof h != want) { error = "Cadenza 6 net has the wrong size"; return false; }
    if (checksum(0, d + sizeof h, want) != h.sum) { error = "Cadenza 6 net is damaged (check sum)"; return false; }
    Have = false; N.L = int(h.width); N.H = int(h.hidden); N.fs = int(h.fs); N.os = int(h.os); N.K.make(size_t(c6::N_KA) * h.width); N.T.make(size_t(c6::N_TH + c6::N_PP) * h.width);
    const uint8_t* p = d + sizeof h; parts([&](void* t, size_t k) { std::memcpy(t, p, k); p += k; return true; }); ++Generation; Have = true; error = layout(); return true;
}
}  // namespace
#ifdef CADENZA_EMBED_NET
__asm__(".pushsection .rodata,\"a\",@progbits\n.balign 4096\n.globl cadenza_net_start\ncadenza_net_start:\n.incbin \"" CADENZA_EMBED_NET "\"\n.globl cadenza_net_end\ncadenza_net_end:\n.popsection\n");
extern "C" { extern const uint8_t cadenza_net_start[]; extern const uint8_t cadenza_net_end[]; }
#endif
bool has_embedded() {
#ifdef CADENZA_EMBED_NET
    return true;
#else
    return false;
#endif
}
bool loaded() { return Have; }
std::string name() { return Have ? From : "<none>"; }
std::string layout() { return "width " + std::to_string(N.L) + (N.H ? ", deeper layers of " + std::to_string(N.H) : ", flat"); }
bool load(const std::string& path, std::string& error) {
    if (path == "<embedded>") {
#ifdef CADENZA_EMBED_NET
        const size_t n = size_t(reinterpret_cast<uintptr_t>(cadenza_net_end) - reinterpret_cast<uintptr_t>(cadenza_net_start));
        if (!load_packed(cadenza_net_start, n, error)) return false;
        From = path; madvise(const_cast<uint8_t*>(cadenza_net_start), n & ~size_t(4095), MADV_DONTNEED); return true;   // the copy in the program file need not stay in memory
#else
        error = "this build has no network inside"; return false;
#endif
    }
    std::ifstream f(path, std::ios::binary); char m[8] = {}; f.read(m, 8); if (!f) { error = "cannot read " + path; return false; } f.seekg(0);
    if (std::memcmp(m, PACKED, 8)) { if (!load_float(f, path, error)) return false; }
    else { std::ostringstream all; all << f.rdbuf(); const std::string d = std::move(all).str(); if (!load_packed(reinterpret_cast<const uint8_t*>(d.data()), d.size(), error)) return false; }
    From = path; return true;
}
bool save(const std::string& path, std::string& error) {
    if (!Have) { error = "no net is loaded"; return false; }
    Header h{}; std::memcpy(h.magic, PACKED, 8); h.version = VERSION; h.width = uint32_t(N.L); h.hidden = uint32_t(N.H); h.sections = SEC; h.qa = QA; h.fs = uint32_t(N.fs); h.os = uint32_t(N.os); h.kings = c6::N_KA; h.threats = c6::N_TH; h.pairs = c6::N_PP;
    parts([&](const void* t, size_t k) { h.sum = checksum(h.sum, t, k); return true; }); std::ofstream f(path, std::ios::binary); f.write(reinterpret_cast<const char*>(&h), sizeof h);
    parts([&](const void* t, size_t k) { f.write(static_cast<const char*>(t), std::streamsize(k)); return true; }); f.close(); if (!f) { error = "cannot write " + path; return false; } return true;
}

Stack::Stack() = default;
Stack::~Stack() { std::free(values); std::free(sums); std::free(threats); }
int16_t* Stack::acc(int y, int v) { return values + (size_t(y) * 2 + size_t(v)) * size_t(N.L); }
void Stack::board(const Position& pos, c6::Bd& b) {
    const Bitboard w = pos.pieces(WHITE), k = pos.pieces(BLACK); b.occ = w | k;
    for (int t = 0; t < 6; ++t) { const Bitboard x = pos.pieces(PieceType(PAWN + t)); b.bb[t] = x & w; b.bb[t + 6] = x & k; }
    const __m256i* p = V(pos.raw_board()); const __m256i lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(7, 0, 1, 2, 3, 4, 5, 7, 7, 8, 9, 10, 11, 12, 13, 7)), ord = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for (int i = 0; i < 2; ++i) { auto g = [&](int j) { return _mm256_loadu_si256(p + 4 * i + j); }; const __m256i x = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(_mm256_packs_epi32(g(0), g(1)), _mm256_packs_epi32(g(2), g(3))), ord); _mm256_store_si256((__m256i*)(b.at + 32 * i), _mm256_shuffle_epi8(lut, x)); }
    b.k[0] = uint8_t(std::countr_zero(b.bb[5])); b.k[1] = uint8_t(std::countr_zero(b.bb[11]) ^ 56);
}
void Stack::reset(const Position& pos) {
    if (gen != Generation) {
        gen = Generation; std::free(values); std::free(sums); std::free(threats); auto make = [](size_t n) { const size_t b = (n * 2 + (2u << 20) - 1) & ~((size_t(2) << 20) - 1); void* p = std::aligned_alloc(2 << 20, b); if (!p) throw std::bad_alloc(); madvise(p, b, MADV_HUGEPAGE); return static_cast<int16_t*>(p); };
        values = make(size_t(PLIES) * 2 * N.L); sums = make(size_t(128) * N.L); threats = make(size_t(4) * N.L); std::memset(threats, 0, size_t(4) * N.L * 2);
        for (int i = 0; i < 4; ++i) seen[i] = Empty;
        for (int i = 0; i < 128; ++i) { std::memset(king[i].bb, 0, sizeof king[i].bb); std::memcpy(sums + size_t(i) * N.L, N.bias, size_t(N.L) * 2); }
    }
    top = 0; board(pos, bd[0]); ok[0][0] = ok[0][1] = false;
}
const int16_t* Stack::king_sum(int v, const c6::Bd& b) { const int i = v * 64 + b.k[v]; int16_t* a = sums + size_t(i) * size_t(N.L); king[i].update({N.K.p, N.T.p, N.L}, v, b.k[v], b, a); return a; }
void Stack::compute(int y) {   // from the nearest earlier ply whose king stands on the same half of the board, else from the last board seen with the king on this half
    int base[2], need = 0, have = -2; const c6::Table t{N.K.p, N.T.p, N.L}; const c6::Bd& Y = bd[y];
    for (int v = 0; v < 2; ++v) { base[v] = -1; if (ok[y][v]) continue; need |= 1 << v; for (int z = y - 1; z >= 0 && !((bd[z].k[v] ^ Y.k[v]) & 4); --z) if (ok[z][v]) { base[v] = z; break; } }
    for (int v = 0; v < 2; ++v) if (need >> v & 1) {
        if (const int z = base[v]; z >= 0) {
            if (have != z) { ch.find(bd[z], Y, true); have = z; }
            if (bd[z].k[v] == Y.k[v]) ch.apply(t, v, acc(z, v), acc(y, v));
            else { const int16_t* old = king_sum(v, bd[z]); ch.apply(t, v, acc(z, v), acc(y, v), king_sum(v, Y), old); }
        } else {
            const int i = v * 2 + (Y.k[v] >> 2 & 1); int16_t* a = threats + size_t(i) * size_t(N.L); alignas(64) static const int16_t zero[MAX_L] = {}; ch.find(seen[i], Y, true); have = -2; ch.apply(t, v, a, a, zero, zero); seen[i] = Y;
            const int16_t* p = king_sum(v, Y); int16_t* d = acc(y, v); for (int j = 0; j < N.L; j += 16) _mm256_store_si256((__m256i*)(d + j), _mm256_add_epi16(_mm256_load_si256(V(a + j)), _mm256_load_si256(V(p + j))));
        }
        ok[y][v] = true;
    }
}
Value Stack::evaluate(const Position& pos) {
    if (top > 0 && !(ok[top - 1][0] && ok[top - 1][1]) && !(ok[top][0] && ok[top][1])) compute(top - 1);   // by way of the parent: its other children will need it too
    compute(top); const int us = pos.side_to_move() == WHITE ? 0 : 1; return output(acc(top, us), acc(top, us ^ 1), section(std::popcount(bd[top].occ)));
}

Value Stack::from_scratch(const Position& pos) {   // plain loops over a complete feature list; shares only the weights with the fast route
    c6::Board B; std::memset(&B, 0, sizeof B); std::memset(B.at, -1, sizeof B.at);
    for (Bitboard o = pos.pieces(); o;) { const Square s = pop_lsb(o); const Piece pc = pos.piece_on(s); const int p = (color_of(pc) == WHITE ? 0 : 6) + int(type_of(pc)) - 1; B.at[s] = int8_t(p); B.bb[p] |= 1ULL << s; B.occ |= 1ULL << s; }
    static thread_local c6::Lists l; c6::extract(B, l, true, true); const int L = N.L, half = L / 2; std::vector<int16_t> a[2]; const int sec = section(std::popcount(B.occ)), us = pos.side_to_move() == WHITE ? 0 : 1;
    for (int v = 0; v < 2; ++v) { a[v].assign(size_t(L), 0); for (int j = 0; j < L; ++j) { int x = N.bias[j]; const int n = c6::order(j); for (int i = 0; i < l.nka; ++i) x += N.K.p[size_t(l.ka[v][i]) * L + j]; for (int i = 0; i < l.nth; ++i) x += int(N.T.p[size_t(l.th[v][i]) * L + n]) - 128; for (int i = 0; i < l.npp; ++i) x += int(N.T.p[size_t(c6::N_TH + l.pp[v][i]) * L + n]) - 128; a[v][size_t(n)] = int16_t(x); } }
    std::vector<int> in8(size_t(L), 0); int64_t flat = N.fb[sec], deep = 0;
    for (int v = 0; v < 2; ++v) for (int i = 0; i < half; ++i) { const auto& A = a[us ^ v]; const int x = std::clamp<int>(A[size_t(i)], 0, QA) * std::clamp<int>(A[size_t(half + i)], 0, QA); flat += int64_t((x + 16) >> 5) * N.fw[sec][v * half + c6::order(i)]; in8[size_t(v * half + i)] = (x + ROUND8) >> 8; }
    if (const int H = N.H) {
        auto act = [&](const int32_t* s, int* o) { for (int j = 0; j < H; ++j) { o[j] = (std::clamp(s[j], 0, 8190) + 32) >> 6; const int m = std::min(std::abs(s[j]), 8190); o[H + j] = std::min(128, (m * m + (1 << 18)) >> 19); } };
        int32_t s[HMAX]; int e[4 * HMAX];
        for (int j = 0; j < H; ++j) { s[j] = N.b2[sec][j]; for (int i = 0; i < L; ++i) s[j] += in8[size_t(i)] * N.w2[sec][i / 4][j * 4 + i % 4]; } act(s, e);
        for (int j = 0; j < H; ++j) { s[j] = N.b3[sec][j]; for (int i = 0; i < 2 * H; ++i) s[j] += e[i] * N.w3[sec][i / 4][j * 4 + i % 4]; } act(s, e + 2 * H);
        for (int i = 0; i < 4 * H; ++i) deep += int64_t(e[i]) * N.wo[sec][i];
    }
    return finish(flat, deep);
}
}  // namespace boring::C6
