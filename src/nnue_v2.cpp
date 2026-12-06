// Cadenza 4.2 — NNUE global model holder with optional .incbin embedded weights (GPL-3.0-or-later).

#include "nnue_v2.h"

#include <cstddef>
#include <cstdint>
#include <memory>

#ifdef CADENZA_EMBED_NET
#if defined(__APPLE__)
__asm__(
    ".section __DATA,__const\n"
    ".balign 64\n"
    ".globl _cadenza_embedded_net_start\n"
    "_cadenza_embedded_net_start:\n"
    ".incbin \"" CADENZA_EMBED_NET "\"\n"
    ".globl _cadenza_embedded_net_end\n"
    "_cadenza_embedded_net_end:\n"
    ".text\n"
);
#elif defined(_WIN32)
__asm__(
    ".section .rdata,\"dr\"\n"
    ".balign 64\n"
    ".globl cadenza_embedded_net_start\n"
    "cadenza_embedded_net_start:\n"
    ".incbin \"" CADENZA_EMBED_NET "\"\n"
    ".globl cadenza_embedded_net_end\n"
    "cadenza_embedded_net_end:\n"
    ".text\n"
);
#else
__asm__(
    ".section .rodata\n"
    ".balign 64\n"
    ".globl cadenza_embedded_net_start\n"
    "cadenza_embedded_net_start:\n"
    ".incbin \"" CADENZA_EMBED_NET "\"\n"
    ".globl cadenza_embedded_net_end\n"
    "cadenza_embedded_net_end:\n"
    ".text\n"
);
#endif
extern "C" {
extern const uint8_t cadenza_embedded_net_start[];
extern const uint8_t cadenza_embedded_net_end[];
}
#endif

namespace boring::NNUEv2 {

namespace {
std::unique_ptr<ActiveWeights> GlobalWeights;
std::string                    LoadedPath;
}  // namespace

bool has_embedded() {
#ifdef CADENZA_EMBED_NET
    return true;
#else
    return false;
#endif
}

bool load_embedded(std::string& error) {
#ifdef CADENZA_EMBED_NET
    auto         next = std::make_unique<ActiveWeights>();
    const size_t sz   = size_t(cadenza_embedded_net_end - cadenza_embedded_net_start);
    if (!next->load_fgn2_memory(cadenza_embedded_net_start, sz, error))
        return false;
    GlobalWeights = std::move(next);
    LoadedPath    = "<embedded>";
    return true;
#else
    error = "binary built without embedded weights";
    return false;
#endif
}

bool load_model(const std::string& path, std::string& error) {
    if (path == "<embedded>")
        return load_embedded(error);
    auto next = std::make_unique<ActiveWeights>();
    if (!next->load_fgn2(path, error))
        return false;
    GlobalWeights = std::move(next);
    LoadedPath    = path;
    return true;
}

bool                 loaded() { return GlobalWeights != nullptr; }
const std::string&   model_path() { return LoadedPath; }
const ActiveWeights& weights() { return *GlobalWeights; }

Value evaluate_full_global(const Position& pos) {
    assert(loaded());
    ActiveStack tmp(GlobalWeights.get());
    return tmp.evaluate_full(pos);
}

}  // namespace boring::NNUEv2
