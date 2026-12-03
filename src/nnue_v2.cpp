// FORGE v2 — Phase 2 Modern NNUE global model holder (GPL-3.0-or-later).

#include "nnue_v2.h"

#include <memory>

namespace boring::NNUEv2 {

namespace {
std::unique_ptr<ActiveWeights> GlobalWeights;
std::string                    LoadedPath;
}  // namespace

bool load_model(const std::string& path, std::string& error) {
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
