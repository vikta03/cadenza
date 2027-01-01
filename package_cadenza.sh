#!/usr/bin/env bash
# Release builds of Cadenza 6: a fast one (Clang, whole program, speed profile from real searches) and a checked one (asserts on),
# every release check, and the Cute Chess entry.     ./package_cadenza.sh VERSION [--no-register]
# Needs clang++, g++ and llvm-profdata of the same version as clang++ (Fedora package "llvm", or PROFDATA=/path/to/it).
set -euo pipefail
VER="${1:?Usage: $0 VERSION [--no-register]}"; REG="${2:-}"; [[ "$VER" =~ ^[0-9]+\.[0-9]+(\.[0-9]+)?$ ]] || { echo "FAIL: version must look like 6.0"; exit 1; }
LAB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"; ENG="${ENG_ROOT:-$LAB/dist}"; NET="$LAB/models/cadenza60.c6"
mkdir -p "$ENG"; OPT="$ENG/cadenza-$VER-opt"; CHK="$ENG/cadenza-$VER-verify"; PROFDATA="${PROFDATA:-$(command -v llvm-profdata || echo llvm-profdata)}"
fail() { echo "FAIL: $*"; exit 1; }
[ -f "$NET" ] || fail "no network at $NET"; "$PROFDATA" --version >/dev/null || fail "llvm-profdata not found"
T="$(mktemp -d "/tmp/cadenza_$VER.XXXXXX")"; trap 'rm -rf "$T"' EXIT; cd "$LAB"; M=(nice make -s VERSION="$VER" NET="$NET" -j6)

echo "=== [1/5] Zen 4 (AVX-512) cross-check with -Werror, checked build, profiling build (side by side) ==="
DEF=(-std=c++20 -pthread -Wall -Wextra -Wno-unused-parameter -Werror -DOPT_PEXT '-DFORGE_TUNE_HEADER="spsa_params_v5_macro.h"' '-DFORGE_V2_TUNE_HEADER="spsa_v2_params_v5_macro.h"' "-DCADENZA_EMBED_NET=\"$NET\"" -Isrc -Isrc/syzygy -march=znver4 -fsyntax-only)
(nice g++ -O3 -DNDEBUG "${DEF[@]}" src/*.cpp && nice g++ -O2 "${DEF[@]}" src/*.cpp && nice g++ -O2 -DFORGE_TUNE "${DEF[@]}" src/search.cpp src/movepick.cpp src/uci.cpp) & P1=$!
"${M[@]}" CXX=g++ D="$T/v" Y=-Werror "$T/v/cadenza-verify" & P2=$!
"${M[@]}" CXX=clang++ D="$T/g" X="-Werror -flto -fprofile-generate=$T/prof -fprofile-update=atomic" "$T/g/cadenza" & P3=$!
wait $P1 || fail "Zen 4 cross-check"; echo "PASS: Zen 4 syntax clean (-Werror; release, checked and tuning variants)"; wait $P2 || fail "checked build"; wait $P3 || fail "profiling build"
asserts() { nm -u "$1" > "$T/nm" && grep -c __assert_fail "$T/nm" || true; }   # through a file: with pipefail, "nm | grep -q" fails although it finds something
[ "$(asserts "$T/v/cadenza-verify")" -ge 1 ] || fail "asserts are missing in the checked build"; echo "PASS: asserts are on in the checked build"

echo "=== [2/5] Speed profile from real searches, then the fast build ==="
(echo "setoption name Hash value 64"; while read -r f; do echo "position fen $f"; echo "go nodes 60000"; sleep .22; done < tools/profile.fen; echo quit) | "$T/g/cadenza" > "$T/log"
n=$(grep -c '^bestmove' "$T/log"); [ "$n" -ge 28 ] || fail "only $n profiled searches"
"$PROFDATA" merge -o "$T/profile" "$T"/prof/*.profraw; "${M[@]}" CXX=clang++ D="$T/r" X="-Werror -flto -fprofile-use=$T/profile" "$T/r/cadenza"
[ "$(asserts "$T/r/cadenza")" = 0 ] || fail "the fast build still has asserts"; echo "PASS: fast build, profiled on $n searches"

echo "=== [3/5] Self-test, same search in both builds ==="
launcher() { printf '#!/usr/bin/env bash\nset -euo pipefail\nroot="$(cd -- "$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")" && pwd -P)"\nexec "$root/bin/%s" "$@"\n' "$1" > "$2"; chmod +x "$2"; }
mkdir -p "$T/opt/bin" "$T/verify/bin"; cp "$T/r/cadenza" "$T/opt/bin/cadenza-$VER-opt"; cp "$T/v/cadenza-verify" "$T/verify/bin/cadenza-$VER-verify"
launcher "cadenza-$VER-opt" "$T/opt/cadenza-$VER"; launcher "cadenza-$VER-verify" "$T/verify/cadenza-$VER-verify"; A="$T/opt/cadenza-$VER"; B="$T/verify/cadenza-$VER-verify"
"$A" selftest > "$T/sa" & PA=$!; "$B" selftest > "$T/sb" & PB=$!; wait $PA || fail "self-test of the fast build"; wait $PB || fail "self-test of the checked build"
for s in "$T/sa" "$T/sb"; do for w in "perft suite" "incremental NNUE exactness" "tactical" "fortress" "crowded"; do grep -q "^PASS.*$w" "$s" || fail "self-test: $w"; done; done; cat "$T/sa"
"$A" bench 11 > "$T/ba" & PA=$!; "$B" bench 11 > "$T/bb" & PB=$!; wait $PA; wait $PB; diff <(grep -v total "$T/ba") <(grep -v total "$T/bb") || fail "the two builds search differently (bench 11)"
N10=$("$A" bench 10 | sed -n 's/.*bench_total.*nodes=\([0-9]*\).*/\1/p'); V10=$("$B" bench 10 | sed -n 's/.*bench_total.*nodes=\([0-9]*\).*/\1/p'); [ -n "$N10" ] && [ "$N10" = "$V10" ] || fail "bench 10: $N10 against $V10"; echo "PASS: bench 10 = $N10 positions in both builds, bench 11 identical move by move"

echo "=== [4/5] Moved to another folder: clocks, pondering, options ==="
cp -r "$T/opt" "$T/moved elsewhere"; python3 -I tools/smoke.py "$T/moved elsewhere/cadenza-$VER" "Cadenza $VER" || fail "smoke test"

echo "=== [5/5] Installing ==="
for x in "opt $OPT cadenza-$VER" "verify $CHK cadenza-$VER-verify"; do set -- $x; s=$1; d=$2; l=$3
  [ -e "$d" ] && { mv "$d" "$d.old.$(date +%Y%m%d-%H%M%S)"; echo "kept the previous $d as .old"; }
  cp LICENSE README.md "$T/$s/"; (cd "$T/$s" && find . -type f ! -name SHA256SUMS -printf '%P\n' | sort | xargs -d '\n' sha256sum > SHA256SUMS); cp -r "$T/$s" "$d"; (cd "$d" && sha256sum -c --quiet SHA256SUMS) || fail "check sums in $d"; echo "PASS: $d"; done
if [ "$REG" != --no-register ]; then
  pgrep -x cutechess >/dev/null && fail "installed, but Cute Chess is open: close it and run tools/register.py '$VER' '$OPT'"
  python3 -I tools/register.py "$VER" "$OPT" || fail "Cute Chess entry"
fi
echo "=== DONE: Cadenza $VER, bench 10 = $N10 ==="
