// FORGE v2 — Phase 2 Modern NNUE architecture (GPL-3.0-or-later).
// nnue_v2.h — Horizontally mirrored 12-king-bucket NNUE with SCReLU / Pairwise,
// 8 material output buckets, lazy AccumStack, Finny tables, and AVX2 kernels.

#ifndef FORGE_NNUE_V2_H
#define FORGE_NNUE_V2_H

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <new>
#include <string>
#include <vector>
#if defined(__linux__)
#include <sys/mman.h>
#endif

#if defined(__AVX2__) || defined(__AVX512BW__)
#include <immintrin.h>
#endif

#include "bitboard.h"
#include "position.h"
#include "types.h"

namespace boring::NNUEv2 {

#ifndef CADENZA_KING_BUCKETS
#define CADENZA_KING_BUCKETS 12
#endif
#ifndef CADENZA_L1
#define CADENZA_L1 1024
#endif
#ifndef CADENZA_OUTPUT_BUCKETS
#define CADENZA_OUTPUT_BUCKETS 8
#endif

constexpr int NUM_KING_BUCKETS   = CADENZA_KING_BUCKETS;
constexpr int NUM_OUTPUT_BUCKETS = CADENZA_OUTPUT_BUCKETS;
constexpr int FEAT_PER_BUCKET    = 768;  // 2 colors * 6 piece types * 64 squares
constexpr int TOTAL_FEATURES     = NUM_KING_BUCKETS * FEAT_PER_BUCKET;

// Quantization constants:
// QA = 181 guarantees 181 * 181 = 32761 <= 32767 (int16 overflow impossible for
// SCReLU v*v and Pairwise a*b regardless of output weight magnitude!).
constexpr int QA         = 181;
constexpr int QB         = 64;
constexpr int EVAL_SCALE = 400;

#if CADENZA_KING_BUCKETS == 32
// 32-bucket full half-board map: every mirrored king square a1..d8 gets its own unique bucket!
constexpr int KING_BUCKET_32[32] = {
     0,  1,  2,  3,   // rank 1
     4,  5,  6,  7,   // rank 2
     8,  9, 10, 11,   // rank 3
    12, 13, 14, 15,   // rank 4
    16, 17, 18, 19,   // rank 5
    20, 21, 22, 23,   // rank 6
    24, 25, 26, 27,   // rank 7
    28, 29, 30, 31    // rank 8
};
#elif CADENZA_KING_BUCKETS == 16
// 16-bucket map (exact match to cuda_nnue_v3.cu KING_BUCKET_16 — finer ranks 3-6 endgame king specialization!)
constexpr int KING_BUCKET_32[32] = {
    0,  1,  2,  3,   // rank 1
    4,  5,  6,  7,   // rank 2
    8,  8,  9,  9,   // rank 3
    10, 10, 11, 11,  // rank 4
    12, 12, 13, 13,  // rank 5
    12, 12, 13, 13,  // rank 6
    14, 14, 15, 15,  // rank 7
    14, 14, 15, 15   // rank 8
};
#else
// 12-bucket map over mirrored king squares (file 0..3 = a..d, rank 0..7 = 1..8).
constexpr int KING_BUCKET_32[32] = {
    0,  1,  2,  3,   // rank 1: a1, b1, c1, d1 (mirrored h1, g1, f1, e1)
    4,  5,  6,  7,   // rank 2: a2, b2, c2, d2 (mirrored h2, g2, f2, e2)
    8,  8,  9,  9,   // rank 3
    8,  8,  9,  9,   // rank 4
    10, 10, 11, 11,  // rank 5
    10, 10, 11, 11,  // rank 6
    10, 10, 11, 11,  // rank 7
    10, 10, 11, 11   // rank 8
};
#endif

struct KingKey {
    uint8_t bucket;  // 0..11
    uint8_t mirror;  // 0 or 1 (1 if king file >= 4, so pieces flip via sq ^ 7)
    bool operator==(const KingKey& o) const { return bucket == o.bucket && mirror == o.mirror; }
    bool operator!=(const KingKey& o) const { return !(*this == o); }
};

inline KingKey king_key(Square k, Color v) {
    const int ksq    = (v == WHITE) ? int(k) : (int(k) ^ 56);
    const int mirror = (ksq & 4) ? 1 : 0;
    const int mksq   = mirror ? (ksq ^ 7) : ksq;
    const int rank   = mksq >> 3;
    const int file   = mksq & 3;
    return KingKey{uint8_t(KING_BUCKET_32[rank * 4 + file]), uint8_t(mirror)};
}

inline int feature_index(Piece pc, Square sq, Color v, KingKey kk) {
    const int relColor = (color_of(pc) == v) ? 0 : 1;
    const int pt       = int(type_of(pc)) - 1;  // 0=P..5=K
    const int relSq    = ((v == WHITE) ? int(sq) : (int(sq) ^ 56)) ^ (kk.mirror ? 7 : 0);
    return int(kk.bucket) * FEAT_PER_BUCKET + (relColor * 6 + pt) * 64 + relSq;
}

inline int output_bucket(const Position& pos) {
    const int pc = popcount(pos.pieces());
    constexpr int DIV = (NUM_OUTPUT_BUCKETS == 16) ? 2 : 4;
    return std::clamp((pc - 2) / DIV, 0, NUM_OUTPUT_BUCKETS - 1);
}

// ------------------------------------------------------------ Weights

#ifdef OPT_ALIGNED_FT
template<typename T, size_t Align>
struct AlignedAllocator {
    using value_type = T;
    template<typename U>
    struct rebind {
        using other = AlignedAllocator<U, Align>;
    };
    AlignedAllocator() noexcept = default;
    template<typename U>
    AlignedAllocator(const AlignedAllocator<U, Align>&) noexcept {}
    T* allocate(size_t n) {
        const size_t bytes = n * sizeof(T);
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        if (bytes >= (2ULL << 20)) {
            const size_t allocBytes = (bytes + (2ULL << 20) - 1) & ~((2ULL << 20) - 1);
            void* p = std::aligned_alloc(2ULL << 20, allocBytes);
            if (p) {
                madvise(p, allocBytes, MADV_HUGEPAGE);
                return static_cast<T*>(p);
            }
        }
#endif
        return static_cast<T*>(::operator new(bytes, std::align_val_t(Align)));
    }
    void deallocate(T* p, size_t n) noexcept {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        if (n * sizeof(T) >= (2ULL << 20)) {
            std::free(p);
            return;
        }
#endif
        ::operator delete(p, std::align_val_t(Align));
    }
    template<typename U>
    bool operator==(const AlignedAllocator<U, Align>&) const noexcept { return true; }
    template<typename U>
    bool operator!=(const AlignedAllocator<U, Align>&) const noexcept { return false; }
};
#endif

template<int L1, bool PAIRWISE>
struct Weights {
    static constexpr int OUT_DIM     = PAIRWISE ? L1 : (2 * L1);
    static constexpr int DEEP_L2     = 16;
    static constexpr int DEEP_L3     = 32;
    static constexpr int DEEP_CHUNKS = L1 / 4;
    static_assert(L1 % 32 == 0, "L1 must be a multiple of 32 for AVX2");
    static_assert(!PAIRWISE || (L1 % 64 == 0), "Pairwise L1 must be a multiple of 64");

    // Feature transformer: [TOTAL_FEATURES][L1] int16_t
#ifdef OPT_ALIGNED_FT
    std::vector<int16_t, AlignedAllocator<int16_t, 64>> ftWeight;  // TOTAL_FEATURES * L1
#else
    alignas(64) std::vector<int16_t> ftWeight;  // TOTAL_FEATURES * L1
#endif
    alignas(64) int16_t              ftBias[L1]{};

    // Shallow FGN2 output layer per material bucket: [OB][OUT_DIM] int16_t
    alignas(64) int16_t outWeight[NUM_OUTPUT_BUCKETS][OUT_DIM]{};
    int32_t             outBias[NUM_OUTPUT_BUCKETS]{};

    // Optional FGN2 ver=2 direct PSQT linear bypass: [TOTAL_FEATURES][NUM_OUTPUT_BUCKETS] int32_t
    bool                hasPsqt = false;
#ifdef OPT_ALIGNED_FT
    std::vector<int32_t, AlignedAllocator<int32_t, 64>> psqtWeight;  // TOTAL_FEATURES * OB
#else
    alignas(64) std::vector<int32_t> psqtWeight;  // TOTAL_FEATURES * OB
#endif

    // Deep FGN3 head per material bucket: L1 -> 16 -> 32 -> 1
    // deepVer == 1: 2*h2[15] residual skip (legacy)
    // deepVer == 2: exact int16 linear skip outWeight[b][L1] (zero int8 skip quantization error, all 16 L2 non-linear!)
    bool                isDeep  = false;
    uint32_t            deepVer = 0;
    alignas(64) int8_t  l2Weight[NUM_OUTPUT_BUCKETS][DEEP_CHUNKS][DEEP_L2 * 4]{};
    alignas(64) int32_t l2Bias[NUM_OUTPUT_BUCKETS][DEEP_L2]{};
    alignas(64) int8_t  l3WeightT[NUM_OUTPUT_BUCKETS][DEEP_L2 / 4][DEEP_L3 * 4]{};
    alignas(64) int32_t l3Bias[NUM_OUTPUT_BUCKETS][DEEP_L3]{};
    alignas(64) int16_t deepOutWeight[NUM_OUTPUT_BUCKETS][DEEP_L3]{};
    int32_t             deepOutBias[NUM_OUTPUT_BUCKETS]{};

    int evalScale = EVAL_SCALE;

    Weights() : ftWeight(size_t(TOTAL_FEATURES) * L1, 0), psqtWeight(size_t(TOTAL_FEATURES) * NUM_OUTPUT_BUCKETS, 0) {}

    size_t byte_size(uint32_t ver = 1) const {
        return ftWeight.size() * sizeof(int16_t) + sizeof(ftBias) + sizeof(outWeight)
             + sizeof(outBias) + (ver >= 2 ? psqtWeight.size() * sizeof(int32_t) : 0);
    }

    size_t deep_byte_size(uint32_t ver = 1) const {
        return ftWeight.size() * sizeof(int16_t) + sizeof(ftBias) + sizeof(l2Weight)
             + sizeof(l2Bias) + sizeof(l3WeightT) + sizeof(l3Bias) + sizeof(deepOutWeight)
             + sizeof(deepOutBias) + (ver >= 2 ? sizeof(outWeight) : 0);
    }

    bool load_fgn2(const std::string& path, std::string& error) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) {
            error = "cannot open model file: " + path;
            return false;
        }
        const auto fileSize = f.tellg();
        if (fileSize < 36) {
            error = "model file too small";
            return false;
        }
        f.seekg(0);
        return load_fgn2_stream(f, static_cast<size_t>(fileSize), error);
    }

    bool load_fgn2_memory(const uint8_t* data, size_t size, std::string& error) {
        if (!data || size < 36) {
            error = "embedded model buffer too small";
            return false;
        }
        struct MemBuf : std::streambuf {
            MemBuf(const uint8_t* p, size_t n) {
                char* cp = const_cast<char*>(reinterpret_cast<const char*>(p));
                setg(cp, cp, cp + n);
            }
        } mbuf(data, size);
        std::istream f(&mbuf);
        return load_fgn2_stream(f, size, error);
    }

    bool load_fgn2_stream(std::istream& f, size_t fileSize, std::string& error) {
        uint8_t magic[8];
        if (!f.read(reinterpret_cast<char*>(magic), 8)) {
            error = "failed to read model magic";
            return false;
        }
        static constexpr uint8_t MAGIC_FGN2[8] = {'F', 'G', 'N', '2', 'P', 'W', '0', 0};
        static constexpr uint8_t MAGIC_FGN3[8] = {'F', 'G', 'N', '3', 'D', 'H', '0', 0};

        auto read_u32 = [](const uint8_t* p, size_t off) {
            return uint32_t(p[off]) | (uint32_t(p[off + 1]) << 8)
                 | (uint32_t(p[off + 2]) << 16) | (uint32_t(p[off + 3]) << 24);
        };

        if (std::memcmp(magic, MAGIC_FGN3, 8) == 0) {
            uint8_t rest[28];
            if (!f.read(reinterpret_cast<char*>(rest), 28)) {
                error = "failed to read FGN3 header";
                return false;
            }
            const uint32_t ver    = read_u32(rest, 0);
            const uint32_t l1     = read_u32(rest, 4);
            const uint32_t l2     = read_u32(rest, 8);
            const uint32_t l3     = read_u32(rest, 12);
            const uint32_t kb     = read_u32(rest, 16);
            const uint32_t ob     = read_u32(rest, 20);
            const uint32_t eScale = read_u32(rest, 24);
            if ((ver != 1 && ver != 2) || l1 != uint32_t(L1) || l2 != uint32_t(DEEP_L2)
                || l3 != uint32_t(DEEP_L3) || kb != uint32_t(NUM_KING_BUCKETS)
                || ob != uint32_t(NUM_OUTPUT_BUCKETS) || eScale == 0 || eScale > 4000) {
                error = "incompatible FGN3 header dimensions";
                return false;
            }
            const size_t expectedSize = 36 + deep_byte_size(ver);
            if (fileSize != expectedSize) {
                error = "unexpected FGN3 file size (expected " + std::to_string(expectedSize)
                      + ", got " + std::to_string(fileSize) + ")";
                return false;
            }
            if (!f.read(reinterpret_cast<char*>(ftWeight.data()),
                        std::streamsize(ftWeight.size() * sizeof(int16_t)))
                || !f.read(reinterpret_cast<char*>(ftBias), sizeof(ftBias))
                || !f.read(reinterpret_cast<char*>(l2Weight), sizeof(l2Weight))
                || !f.read(reinterpret_cast<char*>(l2Bias), sizeof(l2Bias))
                || !f.read(reinterpret_cast<char*>(l3WeightT), sizeof(l3WeightT))
                || !f.read(reinterpret_cast<char*>(l3Bias), sizeof(l3Bias))
                || !f.read(reinterpret_cast<char*>(deepOutWeight), sizeof(deepOutWeight))
                || !f.read(reinterpret_cast<char*>(deepOutBias), sizeof(deepOutBias))
                || (ver >= 2 && !f.read(reinterpret_cast<char*>(outWeight), sizeof(outWeight)))) {
                error = "incomplete FGN3 payload read";
                return false;
            }
            isDeep    = true;
            deepVer   = ver;
            evalScale = int(eScale);
            error.clear();
            return true;
        }

        if (std::memcmp(magic, MAGIC_FGN2, 8) != 0) {
            error = "invalid FGN2/FGN3 magic header";
            return false;
        }
        uint8_t rest[24];
        if (!f.read(reinterpret_cast<char*>(rest), 24)) {
            error = "failed to read FGN2 header";
            return false;
        }
        const uint32_t ver    = read_u32(rest, 0);
        const uint32_t l1     = read_u32(rest, 4);
        const uint32_t pw     = read_u32(rest, 8);
        const uint32_t kb     = read_u32(rest, 12);
        const uint32_t ob     = read_u32(rest, 16);
        const uint32_t eScale = read_u32(rest, 20);
        if ((ver != 1 && ver != 2) || l1 != uint32_t(L1) || pw != uint32_t(PAIRWISE ? 1 : 0)
            || kb != uint32_t(NUM_KING_BUCKETS) || ob != uint32_t(NUM_OUTPUT_BUCKETS)
            || eScale == 0 || eScale > 4000) {
            error = "incompatible FGN2 header dimensions";
            return false;
        }
        const size_t expectedSize = 32 + byte_size(ver);
        if (fileSize != expectedSize) {
            error = "unexpected FGN2 file size (expected " + std::to_string(expectedSize)
                  + ", got " + std::to_string(fileSize) + ")";
            return false;
        }
        if (!f.read(reinterpret_cast<char*>(ftWeight.data()),
                    std::streamsize(ftWeight.size() * sizeof(int16_t)))
            || !f.read(reinterpret_cast<char*>(ftBias), sizeof(ftBias))
            || !f.read(reinterpret_cast<char*>(outWeight), sizeof(outWeight))
            || !f.read(reinterpret_cast<char*>(outBias), sizeof(outBias))
            || (ver >= 2
                && !f.read(reinterpret_cast<char*>(psqtWeight.data()),
                           std::streamsize(psqtWeight.size() * sizeof(int32_t))))) {
            error = "incomplete FGN2 payload read";
            return false;
        }
        isDeep    = false;
        hasPsqt   = (ver >= 2);
        if (!hasPsqt)
            std::fill(psqtWeight.begin(), psqtWeight.end(), 0);
        evalScale = int(eScale);
        error.clear();
        return true;
    }

    // Deterministic synthetic weights for speed & exactness testing.
    void init_synthetic(uint64_t seed = 0x517cc1b727220a95ULL) {
        auto next_u64 = [&]() {
            seed += 0x9e3779b97f4a7c15ULL;
            uint64_t z = seed;
            z          = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z          = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            return z ^ (z >> 31);
        };
        for (int16_t& w : ftWeight)
            w = int16_t(int(next_u64() % 65) - 32);
        for (int i = 0; i < L1; ++i)
            ftBias[i] = int16_t(int(next_u64() % 129) - 32);
        for (int b = 0; b < NUM_OUTPUT_BUCKETS; ++b) {
            for (int i = 0; i < OUT_DIM; ++i)
                outWeight[b][i] = int16_t(int(next_u64() % 129) - 64);
            outBias[b] = int32_t(int(next_u64() % 2001) - 1000);
        }
    }
};

// ------------------------------------------------------------ SIMD Kernels

#if defined(__AVX2__)
#ifdef OPT_ALIGNED_FT
#define FT_LOAD256(p) _mm256_load_si256(reinterpret_cast<const __m256i*>(p))
#else
#define FT_LOAD256(p) _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p))
#endif
#endif

template<int L1>
inline void vec_copy_add1_sub1(int16_t* __restrict dst,
                               const int16_t* __restrict src,
                               const int16_t* __restrict add0,
                               const int16_t* __restrict sub0) {
#if defined(__AVX512BW__)
    for (int i = 0; i < L1; i += 32) {
        __m512i v = _mm512_load_si512(reinterpret_cast<const void*>(src + i));
        v         = _mm512_add_epi16(v, _mm512_loadu_si512(reinterpret_cast<const void*>(add0 + i)));
        v         = _mm512_sub_epi16(v, _mm512_loadu_si512(reinterpret_cast<const void*>(sub0 + i)));
        _mm512_store_si512(reinterpret_cast<void*>(dst + i), v);
    }
#elif defined(__AVX2__)
#ifdef OPT_NNUE_FAST_INC
    for (int i = 0; i < L1; i += 64) {
        __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 0));
        __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 16));
        __m256i v2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 32));
        __m256i v3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 48));
        v0 = _mm256_add_epi16(v0, FT_LOAD256(add0 + i + 0));
        v1 = _mm256_add_epi16(v1, FT_LOAD256(add0 + i + 16));
        v2 = _mm256_add_epi16(v2, FT_LOAD256(add0 + i + 32));
        v3 = _mm256_add_epi16(v3, FT_LOAD256(add0 + i + 48));
        v0 = _mm256_sub_epi16(v0, FT_LOAD256(sub0 + i + 0));
        v1 = _mm256_sub_epi16(v1, FT_LOAD256(sub0 + i + 16));
        v2 = _mm256_sub_epi16(v2, FT_LOAD256(sub0 + i + 32));
        v3 = _mm256_sub_epi16(v3, FT_LOAD256(sub0 + i + 48));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 0), v0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 16), v1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 32), v2);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 48), v3);
    }
#else
    for (int i = 0; i < L1; i += 16) {
        __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i));
        v         = _mm256_add_epi16(v, FT_LOAD256(add0 + i));
        v         = _mm256_sub_epi16(v, FT_LOAD256(sub0 + i));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), v);
    }
#endif
#else
    for (int i = 0; i < L1; ++i)
        dst[i] = int16_t(src[i] + add0[i] - sub0[i]);
#endif
}

template<int L1>
inline void vec_copy_add1_sub2(int16_t* __restrict dst,
                               const int16_t* __restrict src,
                               const int16_t* __restrict add0,
                               const int16_t* __restrict sub0,
                               const int16_t* __restrict sub1) {
#if defined(__AVX512BW__)
    for (int i = 0; i < L1; i += 32) {
        __m512i v = _mm512_load_si512(reinterpret_cast<const void*>(src + i));
        v         = _mm512_add_epi16(v, _mm512_loadu_si512(reinterpret_cast<const void*>(add0 + i)));
        v         = _mm512_sub_epi16(v, _mm512_loadu_si512(reinterpret_cast<const void*>(sub0 + i)));
        v         = _mm512_sub_epi16(v, _mm512_loadu_si512(reinterpret_cast<const void*>(sub1 + i)));
        _mm512_store_si512(reinterpret_cast<void*>(dst + i), v);
    }
#elif defined(__AVX2__)
#ifdef OPT_NNUE_FAST_INC
    for (int i = 0; i < L1; i += 64) {
        __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 0));
        __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 16));
        __m256i v2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 32));
        __m256i v3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 48));
        v0 = _mm256_add_epi16(v0, FT_LOAD256(add0 + i + 0));
        v1 = _mm256_add_epi16(v1, FT_LOAD256(add0 + i + 16));
        v2 = _mm256_add_epi16(v2, FT_LOAD256(add0 + i + 32));
        v3 = _mm256_add_epi16(v3, FT_LOAD256(add0 + i + 48));
        v0 = _mm256_sub_epi16(v0, FT_LOAD256(sub0 + i + 0));
        v1 = _mm256_sub_epi16(v1, FT_LOAD256(sub0 + i + 16));
        v2 = _mm256_sub_epi16(v2, FT_LOAD256(sub0 + i + 32));
        v3 = _mm256_sub_epi16(v3, FT_LOAD256(sub0 + i + 48));
        v0 = _mm256_sub_epi16(v0, FT_LOAD256(sub1 + i + 0));
        v1 = _mm256_sub_epi16(v1, FT_LOAD256(sub1 + i + 16));
        v2 = _mm256_sub_epi16(v2, FT_LOAD256(sub1 + i + 32));
        v3 = _mm256_sub_epi16(v3, FT_LOAD256(sub1 + i + 48));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 0), v0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 16), v1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 32), v2);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 48), v3);
    }
#else
    for (int i = 0; i < L1; i += 16) {
        __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i));
        v         = _mm256_add_epi16(v, FT_LOAD256(add0 + i));
        v         = _mm256_sub_epi16(v, FT_LOAD256(sub0 + i));
        v         = _mm256_sub_epi16(v, FT_LOAD256(sub1 + i));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), v);
    }
#endif
#else
    for (int i = 0; i < L1; ++i)
        dst[i] = int16_t(src[i] + add0[i] - sub0[i] - sub1[i]);
#endif
}

template<int L1>
inline void vec_copy_add2_sub2(int16_t* __restrict dst,
                               const int16_t* __restrict src,
                               const int16_t* __restrict add0,
                               const int16_t* __restrict add1,
                               const int16_t* __restrict sub0,
                               const int16_t* __restrict sub1) {
#if defined(__AVX512BW__)
    for (int i = 0; i < L1; i += 32) {
        __m512i v = _mm512_load_si512(reinterpret_cast<const void*>(src + i));
        v         = _mm512_add_epi16(v, _mm512_loadu_si512(reinterpret_cast<const void*>(add0 + i)));
        v         = _mm512_add_epi16(v, _mm512_loadu_si512(reinterpret_cast<const void*>(add1 + i)));
        v         = _mm512_sub_epi16(v, _mm512_loadu_si512(reinterpret_cast<const void*>(sub0 + i)));
        v         = _mm512_sub_epi16(v, _mm512_loadu_si512(reinterpret_cast<const void*>(sub1 + i)));
        _mm512_store_si512(reinterpret_cast<void*>(dst + i), v);
    }
#elif defined(__AVX2__)
#ifdef OPT_NNUE_FAST_INC
    for (int i = 0; i < L1; i += 64) {
        __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 0));
        __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 16));
        __m256i v2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 32));
        __m256i v3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 48));
        v0 = _mm256_add_epi16(v0, FT_LOAD256(add0 + i + 0));
        v1 = _mm256_add_epi16(v1, FT_LOAD256(add0 + i + 16));
        v2 = _mm256_add_epi16(v2, FT_LOAD256(add0 + i + 32));
        v3 = _mm256_add_epi16(v3, FT_LOAD256(add0 + i + 48));
        v0 = _mm256_add_epi16(v0, FT_LOAD256(add1 + i + 0));
        v1 = _mm256_add_epi16(v1, FT_LOAD256(add1 + i + 16));
        v2 = _mm256_add_epi16(v2, FT_LOAD256(add1 + i + 32));
        v3 = _mm256_add_epi16(v3, FT_LOAD256(add1 + i + 48));
        v0 = _mm256_sub_epi16(v0, FT_LOAD256(sub0 + i + 0));
        v1 = _mm256_sub_epi16(v1, FT_LOAD256(sub0 + i + 16));
        v2 = _mm256_sub_epi16(v2, FT_LOAD256(sub0 + i + 32));
        v3 = _mm256_sub_epi16(v3, FT_LOAD256(sub0 + i + 48));
        v0 = _mm256_sub_epi16(v0, FT_LOAD256(sub1 + i + 0));
        v1 = _mm256_sub_epi16(v1, FT_LOAD256(sub1 + i + 16));
        v2 = _mm256_sub_epi16(v2, FT_LOAD256(sub1 + i + 32));
        v3 = _mm256_sub_epi16(v3, FT_LOAD256(sub1 + i + 48));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 0), v0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 16), v1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 32), v2);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 48), v3);
    }
#else
    for (int i = 0; i < L1; i += 16) {
        __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i));
        v         = _mm256_add_epi16(v, FT_LOAD256(add0 + i));
        v         = _mm256_add_epi16(v, FT_LOAD256(add1 + i));
        v         = _mm256_sub_epi16(v, FT_LOAD256(sub0 + i));
        v         = _mm256_sub_epi16(v, FT_LOAD256(sub1 + i));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), v);
    }
#endif
#else
    for (int i = 0; i < L1; ++i)
        dst[i] = int16_t(src[i] + add0[i] + add1[i] - sub0[i] - sub1[i]);
#endif
}

// Batched register-resident update for Finny refreshes (processes 256 int16s = 8 ZMM regs
// under AVX-512, or 128 int16s = 8 YMM regs under AVX2).
template<int L1>
inline void vec_batch_update(int16_t* __restrict acc,
                             const int16_t* __restrict ftBase,
                             const int* addIdx,
                             int        addCount,
                             const int* remIdx,
                             int        remCount,
                             int16_t* __restrict copyDst = nullptr) {
#if defined(__AVX512BW__)
    constexpr int CHUNK = 256;  // 8 ZMM registers
    static_assert(L1 % CHUNK == 0, "L1 must be a multiple of 256 for AVX-512 register-blocked Finny");
    for (int offset = 0; offset < L1; offset += CHUNK) {
        __m512i r0 = _mm512_load_si512(reinterpret_cast<const void*>(acc + offset + 0));
        __m512i r1 = _mm512_load_si512(reinterpret_cast<const void*>(acc + offset + 32));
        __m512i r2 = _mm512_load_si512(reinterpret_cast<const void*>(acc + offset + 64));
        __m512i r3 = _mm512_load_si512(reinterpret_cast<const void*>(acc + offset + 96));
        __m512i r4 = _mm512_load_si512(reinterpret_cast<const void*>(acc + offset + 128));
        __m512i r5 = _mm512_load_si512(reinterpret_cast<const void*>(acc + offset + 160));
        __m512i r6 = _mm512_load_si512(reinterpret_cast<const void*>(acc + offset + 192));
        __m512i r7 = _mm512_load_si512(reinterpret_cast<const void*>(acc + offset + 224));

        for (int k = 0; k < addCount; ++k) {
            const int16_t* w = ftBase + size_t(addIdx[k]) * L1 + offset;
            r0 = _mm512_add_epi16(r0, _mm512_loadu_si512(reinterpret_cast<const void*>(w + 0)));
            r1 = _mm512_add_epi16(r1, _mm512_loadu_si512(reinterpret_cast<const void*>(w + 32)));
            r2 = _mm512_add_epi16(r2, _mm512_loadu_si512(reinterpret_cast<const void*>(w + 64)));
            r3 = _mm512_add_epi16(r3, _mm512_loadu_si512(reinterpret_cast<const void*>(w + 96)));
            r4 = _mm512_add_epi16(r4, _mm512_loadu_si512(reinterpret_cast<const void*>(w + 128)));
            r5 = _mm512_add_epi16(r5, _mm512_loadu_si512(reinterpret_cast<const void*>(w + 160)));
            r6 = _mm512_add_epi16(r6, _mm512_loadu_si512(reinterpret_cast<const void*>(w + 192)));
            r7 = _mm512_add_epi16(r7, _mm512_loadu_si512(reinterpret_cast<const void*>(w + 224)));
        }
        for (int k = 0; k < remCount; ++k) {
            const int16_t* w = ftBase + size_t(remIdx[k]) * L1 + offset;
            r0 = _mm512_sub_epi16(r0, _mm512_loadu_si512(reinterpret_cast<const void*>(w + 0)));
            r1 = _mm512_sub_epi16(r1, _mm512_loadu_si512(reinterpret_cast<const void*>(w + 32)));
            r2 = _mm512_sub_epi16(r2, _mm512_loadu_si512(reinterpret_cast<const void*>(w + 64)));
            r3 = _mm512_sub_epi16(r3, _mm512_loadu_si512(reinterpret_cast<const void*>(w + 96)));
            r4 = _mm512_sub_epi16(r4, _mm512_loadu_si512(reinterpret_cast<const void*>(w + 128)));
            r5 = _mm512_sub_epi16(r5, _mm512_loadu_si512(reinterpret_cast<const void*>(w + 160)));
            r6 = _mm512_sub_epi16(r6, _mm512_loadu_si512(reinterpret_cast<const void*>(w + 192)));
            r7 = _mm512_sub_epi16(r7, _mm512_loadu_si512(reinterpret_cast<const void*>(w + 224)));
        }

        _mm512_store_si512(reinterpret_cast<void*>(acc + offset + 0), r0);
        _mm512_store_si512(reinterpret_cast<void*>(acc + offset + 32), r1);
        _mm512_store_si512(reinterpret_cast<void*>(acc + offset + 64), r2);
        _mm512_store_si512(reinterpret_cast<void*>(acc + offset + 96), r3);
        _mm512_store_si512(reinterpret_cast<void*>(acc + offset + 128), r4);
        _mm512_store_si512(reinterpret_cast<void*>(acc + offset + 160), r5);
        _mm512_store_si512(reinterpret_cast<void*>(acc + offset + 192), r6);
        _mm512_store_si512(reinterpret_cast<void*>(acc + offset + 224), r7);
        if (copyDst) {
            _mm512_store_si512(reinterpret_cast<void*>(copyDst + offset + 0), r0);
            _mm512_store_si512(reinterpret_cast<void*>(copyDst + offset + 32), r1);
            _mm512_store_si512(reinterpret_cast<void*>(copyDst + offset + 64), r2);
            _mm512_store_si512(reinterpret_cast<void*>(copyDst + offset + 96), r3);
            _mm512_store_si512(reinterpret_cast<void*>(copyDst + offset + 128), r4);
            _mm512_store_si512(reinterpret_cast<void*>(copyDst + offset + 160), r5);
            _mm512_store_si512(reinterpret_cast<void*>(copyDst + offset + 192), r6);
            _mm512_store_si512(reinterpret_cast<void*>(copyDst + offset + 224), r7);
        }
    }
#elif defined(__AVX2__)
    constexpr int CHUNK = 128;  // 8 YMM registers
    static_assert(L1 % CHUNK == 0, "L1 must be a multiple of 128 for register-blocked Finny");
    for (int offset = 0; offset < L1; offset += CHUNK) {
        __m256i r0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + offset + 0));
        __m256i r1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + offset + 16));
        __m256i r2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + offset + 32));
        __m256i r3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + offset + 48));
        __m256i r4 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + offset + 64));
        __m256i r5 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + offset + 80));
        __m256i r6 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + offset + 96));
        __m256i r7 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + offset + 112));

        for (int k = 0; k < addCount; ++k) {
            if (k + 1 < addCount) {
                const char* nxt = reinterpret_cast<const char*>(ftBase + size_t(addIdx[k + 1]) * L1 + offset);
                __builtin_prefetch(nxt + 0, 0, 1);
                __builtin_prefetch(nxt + 64, 0, 1);
                __builtin_prefetch(nxt + 128, 0, 1);
                __builtin_prefetch(nxt + 192, 0, 1);
            }
            const int16_t* w = ftBase + size_t(addIdx[k]) * L1 + offset;
            r0 = _mm256_add_epi16(r0, FT_LOAD256(w + 0));
            r1 = _mm256_add_epi16(r1, FT_LOAD256(w + 16));
            r2 = _mm256_add_epi16(r2, FT_LOAD256(w + 32));
            r3 = _mm256_add_epi16(r3, FT_LOAD256(w + 48));
            r4 = _mm256_add_epi16(r4, FT_LOAD256(w + 64));
            r5 = _mm256_add_epi16(r5, FT_LOAD256(w + 80));
            r6 = _mm256_add_epi16(r6, FT_LOAD256(w + 96));
            r7 = _mm256_add_epi16(r7, FT_LOAD256(w + 112));
        }
        for (int k = 0; k < remCount; ++k) {
            if (k + 1 < remCount) {
                const char* nxt = reinterpret_cast<const char*>(ftBase + size_t(remIdx[k + 1]) * L1 + offset);
                __builtin_prefetch(nxt + 0, 0, 1);
                __builtin_prefetch(nxt + 64, 0, 1);
                __builtin_prefetch(nxt + 128, 0, 1);
                __builtin_prefetch(nxt + 192, 0, 1);
            }
            const int16_t* w = ftBase + size_t(remIdx[k]) * L1 + offset;
            r0 = _mm256_sub_epi16(r0, FT_LOAD256(w + 0));
            r1 = _mm256_sub_epi16(r1, FT_LOAD256(w + 16));
            r2 = _mm256_sub_epi16(r2, FT_LOAD256(w + 32));
            r3 = _mm256_sub_epi16(r3, FT_LOAD256(w + 48));
            r4 = _mm256_sub_epi16(r4, FT_LOAD256(w + 64));
            r5 = _mm256_sub_epi16(r5, FT_LOAD256(w + 80));
            r6 = _mm256_sub_epi16(r6, FT_LOAD256(w + 96));
            r7 = _mm256_sub_epi16(r7, FT_LOAD256(w + 112));
        }

        _mm256_store_si256(reinterpret_cast<__m256i*>(acc + offset + 0), r0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc + offset + 16), r1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc + offset + 32), r2);
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc + offset + 48), r3);
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc + offset + 64), r4);
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc + offset + 80), r5);
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc + offset + 96), r6);
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc + offset + 112), r7);
        if (copyDst) {
            _mm256_store_si256(reinterpret_cast<__m256i*>(copyDst + offset + 0), r0);
            _mm256_store_si256(reinterpret_cast<__m256i*>(copyDst + offset + 16), r1);
            _mm256_store_si256(reinterpret_cast<__m256i*>(copyDst + offset + 32), r2);
            _mm256_store_si256(reinterpret_cast<__m256i*>(copyDst + offset + 48), r3);
            _mm256_store_si256(reinterpret_cast<__m256i*>(copyDst + offset + 64), r4);
            _mm256_store_si256(reinterpret_cast<__m256i*>(copyDst + offset + 80), r5);
            _mm256_store_si256(reinterpret_cast<__m256i*>(copyDst + offset + 96), r6);
            _mm256_store_si256(reinterpret_cast<__m256i*>(copyDst + offset + 112), r7);
        }
    }
#else
    for (int k = 0; k < addCount; ++k) {
        const int16_t* w = ftBase + size_t(addIdx[k]) * L1;
        for (int i = 0; i < L1; ++i)
            acc[i] = int16_t(acc[i] + w[i]);
    }
    for (int k = 0; k < remCount; ++k) {
        const int16_t* w = ftBase + size_t(remIdx[k]) * L1;
        for (int i = 0; i < L1; ++i)
            acc[i] = int16_t(acc[i] - w[i]);
    }
    if (copyDst)
        std::memcpy(copyDst, acc, sizeof(int16_t) * L1);
#endif
}

#if defined(__AVX2__)
inline int32_t hsum_epi32(__m256i v) {
    __m128i lo  = _mm256_castsi256_si128(v);
    __m128i hi  = _mm256_extracti128_si256(v, 1);
    __m128i sum = _mm_add_epi32(lo, hi);
    sum         = _mm_add_epi32(sum, _mm_srli_si128(sum, 8));
    sum         = _mm_add_epi32(sum, _mm_srli_si128(sum, 4));
    return _mm_cvtsi128_si32(sum);
}
#endif

// Branchless 256-entry lookup table for 8-bit NNZ chunk mask -> offsets (0..7)
struct NnzTable {
    alignas(64) uint16_t indices[256][8]{};
    uint8_t              counts[256]{};
    NnzTable() {
        for (int m = 0; m < 256; ++m) {
            int c = 0;
            for (int b = 0; b < 8; ++b)
                if (m & (1 << b))
                    indices[m][c++] = uint16_t(b);
            counts[m] = uint8_t(c);
        }
    }
};
inline const NnzTable NNZ_LUT{};

template<int L1, bool PAIRWISE>
inline Value eval_deep_scalar(const int16_t* us,
                              const int16_t* them,
                              const Weights<L1, PAIRWISE>& W,
                              int                          b) {
    constexpr int HALF = L1 / 2;
    constexpr int L2   = Weights<L1, PAIRWISE>::DEEP_L2;
    constexpr int L3   = Weights<L1, PAIRWISE>::DEEP_L3;
    uint8_t       in[L1];
    for (int i = 0; i < HALF; ++i) {
        const int ua = std::clamp(int(us[i]), 0, 255);
        const int ub = std::clamp(int(us[HALF + i]), 0, 255);
        in[i]        = uint8_t((ua * ub) >> 9);
        const int ta = std::clamp(int(them[i]), 0, 255);
        const int tb = std::clamp(int(them[HALF + i]), 0, 255);
        in[HALF + i] = uint8_t((ta * tb) >> 9);
    }
    int32_t h2[L2];
    std::memcpy(h2, W.l2Bias[b], sizeof(h2));
    for (int c = 0; c < L1 / 4; ++c) {
        const uint8_t* x = in + c * 4;
        if ((x[0] | x[1] | x[2] | x[3]) == 0)
            continue;
        const int8_t* w = W.l2Weight[b][c];
        for (int j = 0; j < L2; ++j)
            h2[j] += int32_t(x[0]) * w[j * 4 + 0] + int32_t(x[1]) * w[j * 4 + 1]
                   + int32_t(x[2]) * w[j * 4 + 2] + int32_t(x[3]) * w[j * 4 + 3];
    }
    uint8_t a2[L2];
    for (int j = 0; j < L2; ++j) {
        const int v = std::clamp(h2[j] >> 6, 0, 127);
        a2[j]       = uint8_t((v * v) >> 7);
    }
    int32_t h3[L3];
    std::memcpy(h3, W.l3Bias[b], sizeof(h3));
    for (int c = 0; c < L2 / 4; ++c) {
        const uint8_t* x = a2 + c * 4;
        const int8_t*  w = W.l3WeightT[b][c];
        for (int o = 0; o < L3; ++o)
            h3[o] += int32_t(x[0]) * w[o * 4 + 0] + int32_t(x[1]) * w[o * 4 + 1]
                   + int32_t(x[2]) * w[o * 4 + 2] + int32_t(x[3]) * w[o * 4 + 3];
    }
    int64_t skip = 0;
    if (W.deepVer >= 2) {
        for (int i = 0; i < L1; ++i)
            skip += int64_t(in[i]) * int64_t(W.outWeight[b][i]);
    } else {
        skip = 2LL * int64_t(h2[L2 - 1]);
    }
    int64_t outRaw = int64_t(W.deepOutBias[b]) + skip;
    for (int o = 0; o < L3; ++o) {
        const int v = std::clamp(h3[o] >> 6, 0, 127);
        outRaw += int64_t((v * v) >> 7) * int64_t(W.deepOutWeight[b][o]);
    }
    const int cp = int((outRaw * W.evalScale) / (127 * 64));
    return Value(std::clamp(cp, -VALUE_MATE_IN_MAX_PLY + 1, VALUE_MATE_IN_MAX_PLY - 1));
}

template<int L1, bool PAIRWISE>
inline Value eval_deep_fast(const int16_t* __restrict us,
                            const int16_t* __restrict them,
                            const Weights<L1, PAIRWISE>& W,
                            int                          b) {
#if defined(__AVX2__)
    constexpr int        HALF = L1 / 2;
    alignas(64) uint8_t  in[L1];
    alignas(64) uint16_t nnz[L1 / 4 + 8];
    int                  nnzCount = 0;

    const __m256i zero = _mm256_setzero_si256();
    const __m256i vmax = _mm256_set1_epi16(255);

    auto pack_half = [&](const int16_t* src, uint8_t* dst, int chunkBase) {
        for (int i = 0; i < HALF; i += 32) {
            __m256i a0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(src + i)), zero), vmax);
            __m256i b0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(src + HALF + i)), zero), vmax);
            __m256i a1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 16)), zero), vmax);
            __m256i b1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(src + HALF + i + 16)), zero), vmax);

            __m256i p0     = _mm256_mulhi_epu16(_mm256_slli_epi16(a0, 7), b0);
            __m256i p1     = _mm256_mulhi_epu16(_mm256_slli_epi16(a1, 7), b1);
            __m256i packed = _mm256_permute4x64_epi64(_mm256_packus_epi16(p0, p1), 0xD8);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), packed);

            __m256i  eq0  = _mm256_cmpeq_epi32(packed, zero);
            uint32_t mask = (~uint32_t(_mm256_movemask_ps(_mm256_castsi256_ps(eq0)))) & 0xFFu;
            __m128i  base = _mm_set1_epi16(int16_t(chunkBase + (i >> 2)));
            __m128i  offs = _mm_load_si128(reinterpret_cast<const __m128i*>(NNZ_LUT.indices[mask]));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(nnz + nnzCount), _mm_add_epi16(offs, base));
            nnzCount += NNZ_LUT.counts[mask];
        }
    };
    pack_half(us, in, 0);
    pack_half(them, in + HALF, HALF / 4);

    // Layer 2: 4x-unrolled sparse vpdpbusd (saturates Alder Lake's 2x vpdpbusd/cycle!)
    __m256i acc0a = _mm256_load_si256(reinterpret_cast<const __m256i*>(W.l2Bias[b] + 0));
    __m256i acc1a = _mm256_load_si256(reinterpret_cast<const __m256i*>(W.l2Bias[b] + 8));
    __m256i acc0b = zero, acc1b = zero;
    __m256i acc0c = zero, acc1c = zero;
    __m256i acc0d = zero, acc1d = zero;
    const auto*   in32 = reinterpret_cast<const int32_t*>(in);
    const __m256i ones = _mm256_set1_epi16(1);
    (void) ones;

    auto mac = [&](int c, __m256i& a0, __m256i& a1) {
        const __m256i x  = _mm256_set1_epi32(in32[c]);
        const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(W.l2Weight[b][c] + 0));
        const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(W.l2Weight[b][c] + 32));
#if defined(__AVXVNNI__) || (defined(__AVX512VNNI__) && defined(__AVX512VL__))
        a0 = _mm256_dpbusd_epi32(a0, x, w0);
        a1 = _mm256_dpbusd_epi32(a1, x, w1);
#else
        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(x, w0), ones));
        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(x, w1), ones));
#endif
    };

    int k = 0;
    for (; k + 4 <= nnzCount; k += 4) {
        mac(nnz[k + 0], acc0a, acc1a);
        mac(nnz[k + 1], acc0b, acc1b);
        mac(nnz[k + 2], acc0c, acc1c);
        mac(nnz[k + 3], acc0d, acc1d);
    }
    for (; k < nnzCount; ++k)
        mac(nnz[k], acc0a, acc1a);

    __m256i h2_0 = _mm256_add_epi32(_mm256_add_epi32(acc0a, acc0b), _mm256_add_epi32(acc0c, acc0d));
    __m256i h2_1 = _mm256_add_epi32(_mm256_add_epi32(acc1a, acc1b), _mm256_add_epi32(acc1c, acc1d));

    int64_t skip = 0;
    if (W.deepVer >= 2) {
        __m256i sk0 = zero, sk1 = zero;
        const int16_t* sw = W.outWeight[b];
        for (int i = 0; i < L1; i += 32) {
            __m256i x0 = _mm256_cvtepu8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(in + i)));
            __m256i x1 = _mm256_cvtepu8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(in + i + 16)));
            sk0 = _mm256_add_epi32(sk0, _mm256_madd_epi16(x0, _mm256_load_si256(reinterpret_cast<const __m256i*>(sw + i))));
            sk1 = _mm256_add_epi32(sk1, _mm256_madd_epi16(x1, _mm256_load_si256(reinterpret_cast<const __m256i*>(sw + i + 16))));
        }
        skip = int64_t(hsum_epi32(_mm256_add_epi32(sk0, sk1)));
    } else {
        skip = 2LL * int64_t(_mm_extract_epi32(_mm256_extracti128_si256(h2_1, 1), 3));
    }

    // Vectorized L2 SCReLU -> 16 x uint8
    const __m256i v127 = _mm256_set1_epi16(127);
    __m256i       p16  = _mm256_permute4x64_epi64(_mm256_packs_epi32(_mm256_srai_epi32(h2_0, 6),
                                                                     _mm256_srai_epi32(h2_1, 6)),
                                                  0xD8);
    p16                = _mm256_min_epi16(_mm256_max_epi16(p16, zero), v127);
    __m256i sq16       = _mm256_srli_epi16(_mm256_mullo_epi16(p16, p16), 7);
    __m128i a2v        = _mm_packus_epi16(_mm256_castsi256_si128(sq16),
                                          _mm256_extracti128_si256(sq16, 1));
    alignas(16) int32_t a2_32[4];
    _mm_store_si128(reinterpret_cast<__m128i*>(a2_32), a2v);

    // Transposed L3: 4 chunks x 32 outputs in 4 YMM accumulators (zero hsum!)
    __m256i o0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(W.l3Bias[b] + 0));
    __m256i o1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(W.l3Bias[b] + 8));
    __m256i o2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(W.l3Bias[b] + 16));
    __m256i o3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(W.l3Bias[b] + 24));

    for (int c = 0; c < 4; ++c) {
        const __m256i x = _mm256_set1_epi32(a2_32[c]);
        const int8_t* w = W.l3WeightT[b][c];
#if defined(__AVXVNNI__) || (defined(__AVX512VNNI__) && defined(__AVX512VL__))
        o0 = _mm256_dpbusd_epi32(o0, x, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 0)));
        o1 = _mm256_dpbusd_epi32(o1, x, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 32)));
        o2 = _mm256_dpbusd_epi32(o2, x, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 64)));
        o3 = _mm256_dpbusd_epi32(o3, x, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 96)));
#else
        o0 = _mm256_add_epi32(o0, _mm256_madd_epi16(_mm256_maddubs_epi16(x, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 0))), ones));
        o1 = _mm256_add_epi32(o1, _mm256_madd_epi16(_mm256_maddubs_epi16(x, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 32))), ones));
        o2 = _mm256_add_epi32(o2, _mm256_madd_epi16(_mm256_maddubs_epi16(x, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 64))), ones));
        o3 = _mm256_add_epi32(o3, _mm256_madd_epi16(_mm256_maddubs_epi16(x, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 96))), ones));
#endif
    }

    // Vectorized L3 SCReLU + final dot with deepOutWeight[b][32]
    __m256i q01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(_mm256_srai_epi32(o0, 6), _mm256_srai_epi32(o1, 6)), 0xD8);
    __m256i q23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(_mm256_srai_epi32(o2, 6), _mm256_srai_epi32(o3, 6)), 0xD8);
    q01         = _mm256_min_epi16(_mm256_max_epi16(q01, zero), v127);
    q23         = _mm256_min_epi16(_mm256_max_epi16(q23, zero), v127);
    q01         = _mm256_srli_epi16(_mm256_mullo_epi16(q01, q01), 7);
    q23         = _mm256_srli_epi16(_mm256_mullo_epi16(q23, q23), 7);

    __m256i prod0 = _mm256_madd_epi16(q01, _mm256_load_si256(reinterpret_cast<const __m256i*>(W.deepOutWeight[b] + 0)));
    __m256i prod1 = _mm256_madd_epi16(q23, _mm256_load_si256(reinterpret_cast<const __m256i*>(W.deepOutWeight[b] + 16)));
    const int64_t outRaw = int64_t(W.deepOutBias[b]) + skip + int64_t(hsum_epi32(_mm256_add_epi32(prod0, prod1)));
    const int     cp     = int((outRaw * W.evalScale) / (127 * 64));
    const Value   res    = Value(std::clamp(cp, -VALUE_MATE_IN_MAX_PLY + 1, VALUE_MATE_IN_MAX_PLY - 1));
    assert((res == eval_deep_scalar<L1, PAIRWISE>(us, them, W, b)));
    return res;
#else
    return eval_deep_scalar<L1, PAIRWISE>(us, them, W, b);
#endif
}

inline void psqt_copy_add1_sub1(int32_t* __restrict dst,
                                const int32_t* __restrict src,
                                const int32_t* __restrict add0,
                                const int32_t* __restrict sub0) {
#if defined(__AVX2__)
    for (int i = 0; i < NUM_OUTPUT_BUCKETS; i += 8) {
        __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i));
        v         = _mm256_add_epi32(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(add0 + i)));
        v         = _mm256_sub_epi32(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sub0 + i)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), v);
    }
#else
    for (int i = 0; i < NUM_OUTPUT_BUCKETS; ++i)
        dst[i] = src[i] + add0[i] - sub0[i];
#endif
}

inline void psqt_copy_add1_sub2(int32_t* __restrict dst,
                                const int32_t* __restrict src,
                                const int32_t* __restrict add0,
                                const int32_t* __restrict sub0,
                                const int32_t* __restrict sub1) {
#if defined(__AVX2__)
    for (int i = 0; i < NUM_OUTPUT_BUCKETS; i += 8) {
        __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i));
        v         = _mm256_add_epi32(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(add0 + i)));
        v         = _mm256_sub_epi32(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sub0 + i)));
        v         = _mm256_sub_epi32(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sub1 + i)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), v);
    }
#else
    for (int i = 0; i < NUM_OUTPUT_BUCKETS; ++i)
        dst[i] = src[i] + add0[i] - sub0[i] - sub1[i];
#endif
}

inline void psqt_copy_add2_sub2(int32_t* __restrict dst,
                                const int32_t* __restrict src,
                                const int32_t* __restrict add0,
                                const int32_t* __restrict add1,
                                const int32_t* __restrict sub0,
                                const int32_t* __restrict sub1) {
#if defined(__AVX2__)
    for (int i = 0; i < NUM_OUTPUT_BUCKETS; i += 8) {
        __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i));
        v         = _mm256_add_epi32(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(add0 + i)));
        v         = _mm256_add_epi32(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(add1 + i)));
        v         = _mm256_sub_epi32(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sub0 + i)));
        v         = _mm256_sub_epi32(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sub1 + i)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), v);
    }
#else
    for (int i = 0; i < NUM_OUTPUT_BUCKETS; ++i)
        dst[i] = src[i] + add0[i] + add1[i] - sub0[i] - sub1[i];
#endif
}

inline void psqt_batch_update(int32_t* __restrict acc,
                              const int32_t* __restrict psqtBase,
                              const int* addIdx,
                              int        addCount,
                              const int* remIdx,
                              int        remCount,
                              int32_t* __restrict copyDst = nullptr) {
    for (int k = 0; k < addCount; ++k) {
        const int32_t* w = psqtBase + size_t(addIdx[k]) * NUM_OUTPUT_BUCKETS;
        for (int i = 0; i < NUM_OUTPUT_BUCKETS; ++i)
            acc[i] += w[i];
    }
    for (int k = 0; k < remCount; ++k) {
        const int32_t* w = psqtBase + size_t(remIdx[k]) * NUM_OUTPUT_BUCKETS;
        for (int i = 0; i < NUM_OUTPUT_BUCKETS; ++i)
            acc[i] -= w[i];
    }
    if (copyDst)
        std::memcpy(copyDst, acc, sizeof(int32_t) * NUM_OUTPUT_BUCKETS);
}

template<int L1, bool PAIRWISE>
inline Value evaluate_accumulators(const int16_t* __restrict us,
                                   const int16_t* __restrict them,
                                   const Weights<L1, PAIRWISE>& W,
                                   int                          bucket,
                                   const int32_t*               psqtUs   = nullptr,
                                   const int32_t*               psqtThem = nullptr) {
    if (W.isDeep)
        return eval_deep_fast<L1, PAIRWISE>(us, them, W, bucket);
    int32_t sum = 0;

    if constexpr (!PAIRWISE) {
        const int16_t* wUs   = W.outWeight[bucket];
        const int16_t* wThem = W.outWeight[bucket] + L1;
#if defined(__AVX512BW__)
        const __m512i zero = _mm512_setzero_si512();
        const __m512i qa   = _mm512_set1_epi16(QA);
        __m512i       acc0 = _mm512_setzero_si512();
        __m512i       acc1 = _mm512_setzero_si512();

        for (int i = 0; i < L1; i += 64) {
            __m512i u0 = _mm512_min_epi16(_mm512_max_epi16(_mm512_load_si512(reinterpret_cast<const void*>(us + i)), zero), qa);
            __m512i u1 = _mm512_min_epi16(_mm512_max_epi16(_mm512_load_si512(reinterpret_cast<const void*>(us + i + 32)), zero), qa);
            acc0       = _mm512_add_epi32(acc0, _mm512_madd_epi16(_mm512_mullo_epi16(u0, u0),
                                                                  _mm512_load_si512(reinterpret_cast<const void*>(wUs + i))));
            acc1       = _mm512_add_epi32(acc1, _mm512_madd_epi16(_mm512_mullo_epi16(u1, u1),
                                                                  _mm512_load_si512(reinterpret_cast<const void*>(wUs + i + 32))));

            __m512i t0 = _mm512_min_epi16(_mm512_max_epi16(_mm512_load_si512(reinterpret_cast<const void*>(them + i)), zero), qa);
            __m512i t1 = _mm512_min_epi16(_mm512_max_epi16(_mm512_load_si512(reinterpret_cast<const void*>(them + i + 32)), zero), qa);
            acc0       = _mm512_add_epi32(acc0, _mm512_madd_epi16(_mm512_mullo_epi16(t0, t0),
                                                                  _mm512_load_si512(reinterpret_cast<const void*>(wThem + i))));
            acc1       = _mm512_add_epi32(acc1, _mm512_madd_epi16(_mm512_mullo_epi16(t1, t1),
                                                                  _mm512_load_si512(reinterpret_cast<const void*>(wThem + i + 32))));
        }
        sum = _mm512_reduce_add_epi32(_mm512_add_epi32(acc0, acc1));
#elif defined(__AVX2__)
        const __m256i zero = _mm256_setzero_si256();
        const __m256i qa   = _mm256_set1_epi16(QA);
        __m256i       acc0 = _mm256_setzero_si256();
        __m256i       acc1 = _mm256_setzero_si256();

        for (int i = 0; i < L1; i += 32) {
            __m256i u0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(us + i)), zero), qa);
            __m256i u1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(us + i + 16)), zero), qa);
            acc0       = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_mullo_epi16(u0, u0),
                                                                  _mm256_load_si256(reinterpret_cast<const __m256i*>(wUs + i))));
            acc1       = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_mullo_epi16(u1, u1),
                                                                  _mm256_load_si256(reinterpret_cast<const __m256i*>(wUs + i + 16))));

            __m256i t0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(them + i)), zero), qa);
            __m256i t1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(them + i + 16)), zero), qa);
            acc0       = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_mullo_epi16(t0, t0),
                                                                  _mm256_load_si256(reinterpret_cast<const __m256i*>(wThem + i))));
            acc1       = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_mullo_epi16(t1, t1),
                                                                  _mm256_load_si256(reinterpret_cast<const __m256i*>(wThem + i + 16))));
        }
        sum = hsum_epi32(_mm256_add_epi32(acc0, acc1));
#else
        for (int i = 0; i < L1; ++i) {
            const int32_t u = std::clamp(int(us[i]), 0, QA);
            const int32_t t = std::clamp(int(them[i]), 0, QA);
            sum += (u * u) * int32_t(wUs[i]) + (t * t) * int32_t(wThem[i]);
        }
#endif
    } else {
        constexpr int  HALF  = L1 / 2;
        const int16_t* wUs   = W.outWeight[bucket];
        const int16_t* wThem = W.outWeight[bucket] + HALF;
#if defined(__AVX512BW__)
        const __m512i zero = _mm512_setzero_si512();
        const __m512i qa   = _mm512_set1_epi16(QA);
        __m512i       acc0 = _mm512_setzero_si512();
        __m512i       acc1 = _mm512_setzero_si512();

        for (int i = 0; i < HALF; i += 64) {
            __m512i ua0 = _mm512_min_epi16(_mm512_max_epi16(_mm512_load_si512(reinterpret_cast<const void*>(us + i)), zero), qa);
            __m512i ub0 = _mm512_min_epi16(_mm512_max_epi16(_mm512_load_si512(reinterpret_cast<const void*>(us + HALF + i)), zero), qa);
            __m512i ua1 = _mm512_min_epi16(_mm512_max_epi16(_mm512_load_si512(reinterpret_cast<const void*>(us + i + 32)), zero), qa);
            __m512i ub1 = _mm512_min_epi16(_mm512_max_epi16(_mm512_load_si512(reinterpret_cast<const void*>(us + HALF + i + 32)), zero), qa);

            acc0 = _mm512_add_epi32(acc0, _mm512_madd_epi16(_mm512_mullo_epi16(ua0, ub0),
                                                            _mm512_load_si512(reinterpret_cast<const void*>(wUs + i))));
            acc1 = _mm512_add_epi32(acc1, _mm512_madd_epi16(_mm512_mullo_epi16(ua1, ub1),
                                                            _mm512_load_si512(reinterpret_cast<const void*>(wUs + i + 32))));

            __m512i ta0 = _mm512_min_epi16(_mm512_max_epi16(_mm512_load_si512(reinterpret_cast<const void*>(them + i)), zero), qa);
            __m512i tb0 = _mm512_min_epi16(_mm512_max_epi16(_mm512_load_si512(reinterpret_cast<const void*>(them + HALF + i)), zero), qa);
            __m512i ta1 = _mm512_min_epi16(_mm512_max_epi16(_mm512_load_si512(reinterpret_cast<const void*>(them + i + 32)), zero), qa);
            __m512i tb1 = _mm512_min_epi16(_mm512_max_epi16(_mm512_load_si512(reinterpret_cast<const void*>(them + HALF + i + 32)), zero), qa);

            acc0 = _mm512_add_epi32(acc0, _mm512_madd_epi16(_mm512_mullo_epi16(ta0, tb0),
                                                            _mm512_load_si512(reinterpret_cast<const void*>(wThem + i))));
            acc1 = _mm512_add_epi32(acc1, _mm512_madd_epi16(_mm512_mullo_epi16(ta1, tb1),
                                                            _mm512_load_si512(reinterpret_cast<const void*>(wThem + i + 32))));
        }
        sum = _mm512_reduce_add_epi32(_mm512_add_epi32(acc0, acc1));
#elif defined(__AVX2__)
        const __m256i zero = _mm256_setzero_si256();
        const __m256i qa   = _mm256_set1_epi16(QA);
#ifdef C4_FAST_SIMD
        __m256i acc0 = _mm256_setzero_si256();
        __m256i acc1 = _mm256_setzero_si256();
        __m256i acc2 = _mm256_setzero_si256();
        __m256i acc3 = _mm256_setzero_si256();

        auto eval_side = [&](const int16_t* __restrict s, const int16_t* __restrict w) {
            for (int i = 0; i < HALF; i += 64) {
                __m256i a0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(s + i + 0)), zero), qa);
                __m256i b0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(s + HALF + i + 0)), zero), qa);
                __m256i a1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(s + i + 16)), zero), qa);
                __m256i b1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(s + HALF + i + 16)), zero), qa);
                __m256i a2 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(s + i + 32)), zero), qa);
                __m256i b2 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(s + HALF + i + 32)), zero), qa);
                __m256i a3 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(s + i + 48)), zero), qa);
                __m256i b3 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(s + HALF + i + 48)), zero), qa);
#if defined(__AVXVNNI__)
                acc0 = _mm256_dpwssd_epi32(acc0, _mm256_mullo_epi16(a0, b0), _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 0)));
                acc1 = _mm256_dpwssd_epi32(acc1, _mm256_mullo_epi16(a1, b1), _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 16)));
                acc2 = _mm256_dpwssd_epi32(acc2, _mm256_mullo_epi16(a2, b2), _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 32)));
                acc3 = _mm256_dpwssd_epi32(acc3, _mm256_mullo_epi16(a3, b3), _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 48)));
#else
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_mullo_epi16(a0, b0), _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 0))));
                acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_mullo_epi16(a1, b1), _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 16))));
                acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(_mm256_mullo_epi16(a2, b2), _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 32))));
                acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(_mm256_mullo_epi16(a3, b3), _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 48))));
#endif
            }
        };
        eval_side(us, wUs);
        eval_side(them, wThem);
        sum = hsum_epi32(_mm256_add_epi32(_mm256_add_epi32(acc0, acc1), _mm256_add_epi32(acc2, acc3)));
#else
        __m256i acc0 = _mm256_setzero_si256();
        __m256i acc1 = _mm256_setzero_si256();

        for (int i = 0; i < HALF; i += 32) {
            __m256i ua0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(us + i)), zero), qa);
            __m256i ub0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(us + HALF + i)), zero), qa);
            __m256i ua1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(us + i + 16)), zero), qa);
            __m256i ub1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(us + HALF + i + 16)), zero), qa);

            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_mullo_epi16(ua0, ub0),
                                                            _mm256_load_si256(reinterpret_cast<const __m256i*>(wUs + i))));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_mullo_epi16(ua1, ub1),
                                                            _mm256_load_si256(reinterpret_cast<const __m256i*>(wUs + i + 16))));

            __m256i ta0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(them + i)), zero), qa);
            __m256i tb0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(them + HALF + i)), zero), qa);
            __m256i ta1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(them + i + 16)), zero), qa);
            __m256i tb1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(them + HALF + i + 16)), zero), qa);

            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_mullo_epi16(ta0, tb0),
                                                            _mm256_load_si256(reinterpret_cast<const __m256i*>(wThem + i))));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_mullo_epi16(ta1, tb1),
                                                            _mm256_load_si256(reinterpret_cast<const __m256i*>(wThem + i + 16))));
        }
        sum = hsum_epi32(_mm256_add_epi32(acc0, acc1));
#endif
#else
        for (int i = 0; i < HALF; ++i) {
            const int32_t ua = std::clamp(int(us[i]), 0, QA);
            const int32_t ub = std::clamp(int(us[HALF + i]), 0, QA);
            const int32_t ta = std::clamp(int(them[i]), 0, QA);
            const int32_t tb = std::clamp(int(them[HALF + i]), 0, QA);
            sum += (ua * ub) * int32_t(wUs[i]) + (ta * tb) * int32_t(wThem[i]);
        }
#endif
    }

    const int64_t psqtTerm =
        (W.hasPsqt && psqtUs && psqtThem) ? (int64_t(psqtUs[bucket]) - int64_t(psqtThem[bucket])) / 2 : 0;
    const int64_t scaled = int64_t(sum / QA) + int64_t(W.outBias[bucket]) + psqtTerm;
    const int     cp     = int((scaled * W.evalScale) / (QA * QB));
    return Value(std::clamp(cp, -VALUE_MATE_IN_MAX_PLY + 1, VALUE_MATE_IN_MAX_PLY - 1));
}

// ------------------------------------------------------------ Lazy AccumStack + Finny Tables

struct Telemetry {
    uint64_t evalCalls        = 0;
    uint64_t incSinglePly     = 0;
    uint64_t incMultiPlySteps = 0;
    uint64_t finnyRefreshes   = 0;
    uint64_t finnyPieceDiffs  = 0;
};

template<int L1, bool PAIRWISE>
class AccumStack {
   public:
    static constexpr int CAPACITY = MAX_PLY + 16;

    struct Entry {
        alignas(64) int16_t values[COLOR_NB][L1];
        alignas(64) int32_t psqt[COLOR_NB][NUM_OUTPUT_BUCKETS];
        DirtyPieces dirty{};
        KingKey     kingKey[COLOR_NB]{};
        bool        computed[COLOR_NB]{};
    };

    struct FinnyEntry {
        alignas(64) int16_t values[L1];
        alignas(64) int32_t psqt[NUM_OUTPUT_BUCKETS];
        Bitboard pieces[12]{};  // [color*6 + (pt-1)]
        bool     valid = false;
    };

    const Weights<L1, PAIRWISE>* W = nullptr;
    std::vector<Entry>           stack;
    std::vector<FinnyEntry>      finny;  // [COLOR_NB * 2 * NUM_KING_BUCKETS] = 48 entries
    int                          top = 0;
    Telemetry                    stats{};

    explicit AccumStack(const Weights<L1, PAIRWISE>* weights = nullptr)
        : W(weights),
          stack(CAPACITY),
          finny(COLOR_NB * 2 * NUM_KING_BUCKETS) {}

    void set_weights(const Weights<L1, PAIRWISE>* weights) {
        if (W == weights)
            return;
        W = weights;
        reset_finny();
    }

    void reset_finny() {
        for (auto& fe : finny) {
            fe.valid = false;
            std::memset(fe.pieces, 0, sizeof(fe.pieces));
        }
    }

    void reset(const Position& pos) {
        top = 0;
        stack[0].dirty.clear();
        stack[0].kingKey[WHITE] = king_key(pos.king_square(WHITE), WHITE);
        stack[0].kingKey[BLACK] = king_key(pos.king_square(BLACK), BLACK);
        refresh_finny(pos, 0, WHITE);
        refresh_finny(pos, 0, BLACK);
    }

    void push(const Position& pos) {
        assert(top + 1 < CAPACITY);
        ++top;
        Entry& e            = stack[top];
        e.dirty             = pos.dirty_pieces();
        e.kingKey[WHITE]    = king_key(pos.king_square(WHITE), WHITE);
        e.kingKey[BLACK]    = king_key(pos.king_square(BLACK), BLACK);
        e.computed[WHITE]   = false;
        e.computed[BLACK]   = false;
    }

    void push_null() {
        assert(top + 1 < CAPACITY);
        ++top;
        Entry&       e = stack[top];
        const Entry& p = stack[top - 1];
        e.dirty.clear();
        e.kingKey[WHITE]  = p.kingKey[WHITE];
        e.kingKey[BLACK]  = p.kingKey[BLACK];
        e.computed[WHITE] = false;
        e.computed[BLACK] = false;
    }

    void pop() {
        assert(top > 0);
        --top;
    }

    Value evaluate(const Position& pos) {
        ++stats.evalCalls;
        ensure_computed(pos);
        const Color us = pos.side_to_move();
        return evaluate_accumulators<L1, PAIRWISE>(
            stack[top].values[us], stack[top].values[~us], *W, output_bucket(pos),
            W->hasPsqt ? stack[top].psqt[us] : nullptr,
            W->hasPsqt ? stack[top].psqt[~us] : nullptr);
    }

    // Independent full rebuild from scratch for exactness verification.
    Value evaluate_full(const Position& pos) const {
        alignas(64) int16_t acc[COLOR_NB][L1];
        alignas(64) int32_t psqt[COLOR_NB][NUM_OUTPUT_BUCKETS]{};
        for (Color v : {WHITE, BLACK}) {
            std::memcpy(acc[v], W->ftBias, sizeof(acc[v]));
            const KingKey kk = king_key(pos.king_square(v), v);
            int           addIdx[32];
            int           addCount = 0;
            for (Bitboard b = pos.pieces(); b;) {
                const Square sq = pop_lsb(b);
                const Piece  pc = pos.piece_on(sq);
                addIdx[addCount++] = feature_index(pc, sq, v, kk);
            }
            vec_batch_update<L1>(acc[v], W->ftWeight.data(), addIdx, addCount, nullptr, 0);
            if (W->hasPsqt)
                psqt_batch_update(psqt[v], W->psqtWeight.data(), addIdx, addCount, nullptr, 0);
        }
        const Color us = pos.side_to_move();
        return evaluate_accumulators<L1, PAIRWISE>(
            acc[us], acc[~us], *W, output_bucket(pos),
            W->hasPsqt ? psqt[us] : nullptr,
            W->hasPsqt ? psqt[~us] : nullptr);
    }

   private:
    FinnyEntry& finny_slot(Color v, KingKey kk) {
        return finny[(int(v) * 2 + int(kk.mirror)) * NUM_KING_BUCKETS + int(kk.bucket)];
    }

    void refresh_finny(const Position& pos, int idx, Color v) {
        const KingKey kk = stack[idx].kingKey[v];
        FinnyEntry&   fe = finny_slot(v, kk);
        if (!fe.valid) {
            std::memcpy(fe.values, W->ftBias, sizeof(fe.values));
            std::memset(fe.psqt, 0, sizeof(fe.psqt));
            std::memset(fe.pieces, 0, sizeof(fe.pieces));
            fe.valid = true;
        }

        int addIdx[32], remIdx[32];
        int addCount = 0, remCount = 0;

        for (int c = 0; c < 2; ++c) {
            const Color col = Color(c);
            for (int pt = PAWN; pt <= KING; ++pt) {
                const int      slot = c * 6 + (pt - 1);
                const Bitboard cur  = pos.pieces(col, PieceType(pt));
                const Bitboard old  = fe.pieces[slot];
                if (cur == old)
                    continue;
                const Piece pc = make_piece(col, PieceType(pt));
                for (Bitboard added = cur & ~old; added;) {
                    const Square sq    = pop_lsb(added);
                    addIdx[addCount++] = feature_index(pc, sq, v, kk);
                }
                for (Bitboard removed = old & ~cur; removed;) {
                    const Square sq    = pop_lsb(removed);
                    remIdx[remCount++] = feature_index(pc, sq, v, kk);
                }
                fe.pieces[slot] = cur;
            }
        }

        if (addCount || remCount) {
            vec_batch_update<L1>(fe.values, W->ftWeight.data(), addIdx, addCount, remIdx, remCount,
                                 stack[idx].values[v]);
            if (W->hasPsqt)
                psqt_batch_update(fe.psqt, W->psqtWeight.data(), addIdx, addCount, remIdx, remCount,
                                  stack[idx].psqt[v]);
        } else {
            std::memcpy(stack[idx].values[v], fe.values, sizeof(fe.values));
            if (W->hasPsqt)
                std::memcpy(stack[idx].psqt[v], fe.psqt, sizeof(fe.psqt));
        }
        stack[idx].computed[v] = true;
        ++stats.finnyRefreshes;
        stats.finnyPieceDiffs += uint64_t(addCount + remCount);
    }

    void ensure_computed(const Position& pos) {
        const int16_t* ftBase = W->ftWeight.data();

        for (Color v : {WHITE, BLACK}) {
            if (stack[top].computed[v])
                continue;

            int  p           = top;
            bool needRefresh = false;
            while (p > 0 && !stack[p].computed[v]) {
                if (stack[p].kingKey[v] != stack[p - 1].kingKey[v]) {
                    needRefresh = true;
                    break;
                }
                --p;
            }

            // If we'd have to walk > 4 plies, a Finny refresh can be cheaper; keep threshold at 6.
            if (needRefresh || !stack[p].computed[v] || (top - p) > 6) {
                refresh_finny(pos, top, v);
                continue;
            }

            if (top - p == 1)
                ++stats.incSinglePly;
            else
                stats.incMultiPlySteps += uint64_t(top - p);

            const KingKey  kk       = stack[top].kingKey[v];
            const int32_t* psqtBase = W->hasPsqt ? W->psqtWeight.data() : nullptr;
            for (int q = p + 1; q <= top; ++q) {
                const DirtyPieces& d   = stack[q].dirty;
                int16_t*           dst = stack[q].values[v];
                const int16_t*     src = stack[q - 1].values[v];

                if (d.addCount == 0 && d.remCount == 0) {
                    std::memcpy(dst, src, sizeof(stack[q].values[v]));
                    if (psqtBase)
                        std::memcpy(stack[q].psqt[v], stack[q - 1].psqt[v], sizeof(stack[q].psqt[v]));
                } else if (d.addCount == 1 && d.remCount == 1) {
                    const int a0 = feature_index(d.addPiece[0], d.addSq[0], v, kk);
                    const int r0 = feature_index(d.remPiece[0], d.remSq[0], v, kk);
                    vec_copy_add1_sub1<L1>(dst, src, ftBase + size_t(a0) * L1,
                                           ftBase + size_t(r0) * L1);
                    if (psqtBase)
                        psqt_copy_add1_sub1(stack[q].psqt[v], stack[q - 1].psqt[v],
                                            psqtBase + size_t(a0) * NUM_OUTPUT_BUCKETS,
                                            psqtBase + size_t(r0) * NUM_OUTPUT_BUCKETS);
                } else if (d.addCount == 1 && d.remCount == 2) {
                    const int a0 = feature_index(d.addPiece[0], d.addSq[0], v, kk);
                    const int r0 = feature_index(d.remPiece[0], d.remSq[0], v, kk);
                    const int r1 = feature_index(d.remPiece[1], d.remSq[1], v, kk);
                    vec_copy_add1_sub2<L1>(dst, src, ftBase + size_t(a0) * L1,
                                           ftBase + size_t(r0) * L1, ftBase + size_t(r1) * L1);
                    if (psqtBase)
                        psqt_copy_add1_sub2(stack[q].psqt[v], stack[q - 1].psqt[v],
                                            psqtBase + size_t(a0) * NUM_OUTPUT_BUCKETS,
                                            psqtBase + size_t(r0) * NUM_OUTPUT_BUCKETS,
                                            psqtBase + size_t(r1) * NUM_OUTPUT_BUCKETS);
                } else if (d.addCount == 2 && d.remCount == 2) {
                    const int a0 = feature_index(d.addPiece[0], d.addSq[0], v, kk);
                    const int a1 = feature_index(d.addPiece[1], d.addSq[1], v, kk);
                    const int r0 = feature_index(d.remPiece[0], d.remSq[0], v, kk);
                    const int r1 = feature_index(d.remPiece[1], d.remSq[1], v, kk);
                    vec_copy_add2_sub2<L1>(dst, src, ftBase + size_t(a0) * L1,
                                           ftBase + size_t(a1) * L1, ftBase + size_t(r0) * L1,
                                           ftBase + size_t(r1) * L1);
                    if (psqtBase)
                        psqt_copy_add2_sub2(stack[q].psqt[v], stack[q - 1].psqt[v],
                                            psqtBase + size_t(a0) * NUM_OUTPUT_BUCKETS,
                                            psqtBase + size_t(a1) * NUM_OUTPUT_BUCKETS,
                                            psqtBase + size_t(r0) * NUM_OUTPUT_BUCKETS,
                                            psqtBase + size_t(r1) * NUM_OUTPUT_BUCKETS);
                } else {
                    std::memcpy(dst, src, sizeof(stack[q].values[v]));
                    int addIdx[4], remIdx[4];
                    for (uint8_t i = 0; i < d.addCount; ++i)
                        addIdx[i] = feature_index(d.addPiece[i], d.addSq[i], v, kk);
                    for (uint8_t i = 0; i < d.remCount; ++i)
                        remIdx[i] = feature_index(d.remPiece[i], d.remSq[i], v, kk);
                    vec_batch_update<L1>(dst, ftBase, addIdx, d.addCount, remIdx, d.remCount);
                    if (psqtBase) {
                        std::memcpy(stack[q].psqt[v], stack[q - 1].psqt[v], sizeof(stack[q].psqt[v]));
                        psqt_batch_update(stack[q].psqt[v], psqtBase, addIdx, d.addCount, remIdx,
                                          d.remCount);
                    }
                }
                stack[q].computed[v] = true;
            }
        }
    }
};

// Active deployed Phase 2/4 architecture: (768xKB -> L1)x2 -> 1x8 (FGN2) or -> 16 -> 32 -> 1x8 (FGN3).
constexpr int  ACTIVE_L1       = CADENZA_L1;
constexpr bool ACTIVE_PAIRWISE = true;
using ActiveWeights            = Weights<ACTIVE_L1, ACTIVE_PAIRWISE>;
using ActiveStack              = AccumStack<ACTIVE_L1, ACTIVE_PAIRWISE>;

bool                 load_model(const std::string& path, std::string& error);
bool                 has_embedded();
bool                 load_embedded(std::string& error);
bool                 loaded();
const std::string&   model_path();
const ActiveWeights& weights();
Value                evaluate_full_global(const Position& pos);

}  // namespace boring::NNUEv2

#endif  // FORGE_NNUE_V2_H
