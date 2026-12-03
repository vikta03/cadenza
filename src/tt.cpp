// Cadenza 4.1 — Lazy SMP multi-threaded chess engine (GPL-3.0-or-later).
// tt.cpp — lock-free XOR-verified transposition table storage and replacement.

#include "tt.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <new>
#if defined(__linux__)
#include <sys/mman.h>
#endif
#if defined(_WIN32)
#include <malloc.h>
#endif

#if defined(__GNUC__) && (defined(__x86_64__) || defined(_M_X64) || defined(__i386__))
    #include <xmmintrin.h>
#endif

namespace boring {

TranspositionTable TT;

namespace {

inline uint64_t mul_hi64(uint64_t a, uint64_t b) {
    return uint64_t((__uint128_t(a) * __uint128_t(b)) >> 64);
}

}  // namespace

bool TTEntry::save(Key k, Value v, bool pv, Bound b, int d, Move m, Value ev, uint8_t generation) {
    const TTEntry  cur    = load_relaxed();
    const uint16_t k16    = uint16_t(k);
    const bool     sameK  = (cur.depth8 != 0) && (cur.decoded_key16() == k16);

    uint16_t newMove = cur.move16;
    if (m != MOVE_NONE || !sameK)
        newMove = uint16_t(m);

    if (b == BOUND_EXACT || !sameK || d - DEPTH_ENTRY_OFFSET + 2 * pv > int(cur.depth8) - 4) {
        assert(d > DEPTH_ENTRY_OFFSET);
        assert(d < 256 + DEPTH_ENTRY_OFFSET);

        const uint8_t  newDepth = uint8_t(d - DEPTH_ENTRY_OFFSET);
        const uint8_t  newGenB  = uint8_t(generation | (uint8_t(pv) << 2) | b);
        const int16_t  newVal   = int16_t(v);
        const int16_t  newEval  = int16_t(ev);
        const uint16_t encKey   = uint16_t(k16 ^ payload_xor(newMove, newVal, newEval, newDepth, newGenB));

        std::atomic_ref<uint16_t>(move16).store(newMove, std::memory_order_relaxed);
        std::atomic_ref<int16_t>(value16).store(newVal, std::memory_order_relaxed);
        std::atomic_ref<int16_t>(eval16).store(newEval, std::memory_order_relaxed);
        std::atomic_ref<uint8_t>(depth8).store(newDepth, std::memory_order_relaxed);
        std::atomic_ref<uint8_t>(genBound8).store(newGenB, std::memory_order_relaxed);
        std::atomic_ref<uint16_t>(key16).store(encKey, std::memory_order_relaxed);
        return true;
    } else if (newMove != cur.move16) {
        // Only move updated for an existing matching key: keep XOR checksum consistent.
        const uint16_t encKey =
            uint16_t(k16 ^ payload_xor(newMove, cur.value16, cur.eval16, cur.depth8, cur.genBound8));
        std::atomic_ref<uint16_t>(move16).store(newMove, std::memory_order_relaxed);
        std::atomic_ref<uint16_t>(key16).store(encKey, std::memory_order_relaxed);
    }
    return false;
}

TranspositionTable::~TranspositionTable() {
#if defined(_WIN32)
    _aligned_free(table);
#else
    std::free(table);
#endif
}

void TranspositionTable::resize(size_t mbSize) {
    const auto allocate = [&](size_t megabytes) {
        const size_t bytes           = megabytes * 1024 * 1024;
        const size_t bytesPerCluster = sizeof(Cluster);
        const size_t count           = std::max<size_t>(2, (bytes / bytesPerCluster) & ~size_t(1));
        const size_t allocBytes      = ((count * sizeof(Cluster) + (2ULL << 20) - 1) & ~((2ULL << 20) - 1));
#if defined(_WIN32)
        auto* replacement = static_cast<Cluster*>(_aligned_malloc(allocBytes, 64));
#else
        auto* replacement = static_cast<Cluster*>(std::aligned_alloc(2ULL << 20, allocBytes));
#endif
        if (!replacement)
            return false;
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        madvise(replacement, allocBytes, MADV_HUGEPAGE);
#endif
#if defined(_WIN32)
        _aligned_free(table);
#else
        std::free(table);
#endif
        table        = replacement;
        clusterCount = count;
        clear();
        return true;
    };

    if (!allocate(std::max<size_t>(1, mbSize))
        && !allocate(std::max<size_t>(1, std::min<size_t>(mbSize, 16))))
        throw std::bad_alloc();
}

void TranspositionTable::clear() {
    if (table)
        std::memset(table, 0, clusterCount * sizeof(Cluster));
    generation8 = 0;
}

TranspositionTable::Cluster* TranspositionTable::cluster_for(Key key) const {
    return &table[mul_hi64(key, clusterCount)];
}

void TranspositionTable::store_eval(TTEntry* entry, Value eval) {
    const TTEntry  cur    = entry->load_relaxed();
    const uint16_t k16    = cur.decoded_key16();
    const int16_t  newEv  = int16_t(eval);
    const uint16_t encKey =
        uint16_t(k16 ^ TTEntry::payload_xor(cur.move16, cur.value16, newEv, cur.depth8, cur.genBound8));
    std::atomic_ref<int16_t>(entry->eval16).store(newEv, std::memory_order_relaxed);
    std::atomic_ref<uint16_t>(entry->key16).store(encKey, std::memory_order_relaxed);
}

bool TranspositionTable::save(TTEntry* entry, Key k, Value v, bool pv, Bound b, int d, Move m,
                              Value ev, uint8_t generation) {
    return entry->save(k, v, pv, b, d, m, ev, generation);
}

void TranspositionTable::prefetch(Key key) const {
#if defined(__GNUC__)
    __builtin_prefetch(cluster_for(key));
#else
    (void) key;
#endif
}

TTEntry* TranspositionTable::probe(Key key, bool& found, TTEntry& outData) const {
    TTEntry* const tte   = cluster_for(key)->entry;
    const uint16_t key16 = uint16_t(key);

    TTEntry snaps[CLUSTER_SIZE];
    for (int i = 0; i < CLUSTER_SIZE; ++i) {
        snaps[i] = tte[i].load_relaxed();
        if (!snaps[i].depth8) {
            found   = false;
            outData = TTEntry{};
            return &tte[i];
        }
        if (snaps[i].decoded_key16() == key16) {
            const uint8_t refreshed = uint8_t(generation8 | (snaps[i].genBound8 & (GENERATION_DELTA - 1)));
            // Avoid dirtying shared cache lines when generation already matches.
            if (refreshed != snaps[i].genBound8) {
                std::atomic_ref<uint8_t>(tte[i].genBound8).store(refreshed, std::memory_order_relaxed);
                snaps[i].genBound8 = refreshed;
            }
            found   = true;
            outData = snaps[i];
            return &tte[i];
        }
    }

    int replaceIdx = 0;
    for (int i = 1; i < CLUSTER_SIZE; ++i)
        if (snaps[replaceIdx].depth8
                - ((GENERATION_CYCLE + generation8 - snaps[replaceIdx].genBound8) & GENERATION_MASK)
            > snaps[i].depth8
                  - ((GENERATION_CYCLE + generation8 - snaps[i].genBound8) & GENERATION_MASK))
            replaceIdx = i;

    found   = false;
    outData = snaps[replaceIdx];
    return &tte[replaceIdx];
}

int TranspositionTable::hashfull() const {
    int cnt = 0;
    for (int i = 0; i < 1000; ++i)
        for (int j = 0; j < CLUSTER_SIZE; ++j)
            cnt += std::atomic_ref<uint8_t>(const_cast<uint8_t&>(table[i].entry[j].depth8))
                       .load(std::memory_order_relaxed)
                != 0;
    return cnt / CLUSTER_SIZE;
}

}  // namespace boring
