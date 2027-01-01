#!/usr/bin/env bash
# Gets Stockfish's training-data reader (GPL-3.0, exact version used for Cadenza 6) and compiles the tools.
set -euo pipefail; cd "$(dirname "$0")"; V=17d9a8f6830655e2a98218f1548973f518255cc0
if [ ! -f sf_lib/binpack.h ]; then
  T=$(mktemp -d); trap 'rm -rf "$T"' EXIT; curl -fsSL "https://codeload.github.com/official-stockfish/nnue-pytorch/tar.gz/$V" | tar xz -C "$T" --strip-components=1; mkdir -p sf_lib; C="$T/data_loader/cpp"
  cp "$C"/lib/{arithmetic,binpack,chess,nodchip,rng,training_data_entry}.h "$T/LICENSE" sf_lib/; cp "$C/training_data_loader_structs.h" .
  awk '/^std::function<bool\(const TrainingDataEntry&\)> make_skip_predicate\(/{on=1} on{print} on&&/^}/{exit}' "$C/training_data_loader.cpp" > sf_pred.inc   # their filter, only for check_filter
fi
CXX=${CXX:-g++}; F="-std=c++20 -O3 -march=native -w"; mkdir -p bin
$CXX $F -DNDEBUG -pthread prep.cpp -o bin/prep & $CXX $F yield.cpp -o bin/yield & $CXX $F -Isf_lib check_filter.cpp -o bin/check_filter &
$CXX $F -fopenmp -shared -fPIC feat.cpp -o libc6feat.so & $CXX $F -fopenmp -shared -fPIC feat2.cpp -o libfeat2.so & for p in $(jobs -p); do wait "$p"; done; echo "tools are ready in training/bin"
