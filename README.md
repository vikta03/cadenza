# Cadenza 4.1

A self-trained NNUE UCI chess engine written in C++20, featuring **Lazy SMP multi-threading (`Threads 1..256`)**, a **1280-wide pairwise quantized NNUE (32 king buckets, 16 output buckets)** with Finny-table incremental refresh, **6-table correction history**, and **full Chess960 (`UCI_Chess960`)** support.

> **Author:** Remmy Victor  
> **License:** GPL-3.0-or-later  
> **Weights (`cadenza40.fgn2`, 60 MB):** Distributed in [GitHub Releases](https://github.com/vikta03/cadenza/releases) — place next to the binary (auto-discovered) or pass via `--model` / UCI `EvalFile`.

---

## Architecture Highlights

- **NNUE (`FGN2` pairwise quantized):** `1280` L1 hidden units, `32` king buckets, `16` output buckets, AVX-VNNI / AVX2 / portable scalar kernels, Finny-table king-bucket cache, trained end-to-end on curated Lc0 + Stockfish/self-play + Syzygy-oracle datasets (`champ_v4_cos2`).
- **Lazy SMP Multi-Threading (`4.1`):**
  - Lock-free, C++20 `std::atomic_ref` **XOR-verified 32-byte cluster TT** (eliminates torn reads and skips dirty cache-line writes on matching-generation read hits).
  - Persistent `alignas(64)` per-thread worker pools (warm histories & correction history across moves), Stockfish-style `SkipSize`/`SkipPhase` depth diversity, aspiration jitter, and **best-thread voting**.
  - **Bit-identical `Threads=1` determinism** (`bench 10` = `232,815` nodes, identical to single-thread `Cadenza 4.0`).
- **Search & Time Management:** S1A ProbCut/aspiration fixes, M2 SPSA-tuned search parameters, 6-table `S1B_V2` correction history (pawn, minor, major, W/B non-pawn, 2-ply continuation, prev-move), `CADENZA_V2_TM` + `C4_TM_SAFE` negative-clock protection, `Ponder`, `MultiPV`, `Contempt`, `UCI_Chess960`.

---

## Measured Benchmarks (Controlled Paired-Opening Matches)

All matches run with `book_sprt.epd` (color-reversed opening pairs), `0` forfeits, `0` illegal moves:

| Match | TC | Games | W / D / L | Score | Elo (95% CI) | Notes |
|---|---|---:|---:|---:|---:|---|
| **Cadenza 4.1 (`4T` vs `1T`)** | `4+0.04` | 40 | `+12 =27 −1` | `63.75%` | **`+98.1`** (`[+61, +137]`) | `2.84×` in-game NPS, `+1.0` ply median depth |
| **Cadenza 4.0 (`1T`) vs Stockfish 19 AVX2 (`1T`)** | `4+0.04` | 100 | `+1 =50 −49` | `26.00%` | **`−181.7`** (`[−230, −139]`) | Matched `15.0` vs `15.0` median depth |
| **Cadenza 4.0 (`1T`) vs Stockfish 18 (`UCI_Elo=3190`)** | `4+0.04` | 40 | `+35 =1 −4` | `88.75%` | **`+358.8`** (`[+241, +636]`) | Above Stockfish's `UCI_LimitStrength` ceiling |
| **Cadenza 4.0 (`1T`) vs Tensegrity 4.0 (HCE, `1T`)** | `4+0.04` | 100 | `+90 =10 −0` | `95.00%` | **`+511.5`** (`[+424, +636]`) | Shared search backbone; isolates NNUE vs HCE |

> *Note:* Against native AVX2 Stockfish 19 (`−182 Elo` on a balanced opening book), single-thread `Cadenza 4.0/4.1` sits in the approximate **Stockfish 14–15** strength neighborhood. These are controlled local measurements, not official CCRL/TCEC ratings.

---

## Build & Run

### Standard build (`Makefile`)
```bash
# Native CPU (auto-detects AVX2/VNNI/BMI2)
make ARCH=native

# Explicit x86-64 targets
make ARCH=avxvnni      # Intel 12th+ gen / Zen 4+
make ARCH=avx2         # Haswell+ with BMI2 PEXT
make ARCH=avx2-nopext  # AMD Zen 1/2 (fast AVX2 without slow PEXT)
make ARCH=portable     # Universal x86-64 / ARM64

# Assertion-enabled verification build
make verify
```

### Single-file standalone build
```bash
g++ -std=c++20 -O3 -DNDEBUG -flto -march=native -pthread standalone/cadenza41.cpp -o cadenza
```

### Usage
Place `cadenza40.fgn2` next to the binary (or inside `models/cadenza40.fgn2`), or pass `--model`:
```bash
./cadenza selftest
./cadenza bench 10          # 232,815 nodes (1T deterministic)
./cadenza bench 12 4        # 4-thread Lazy SMP benchmark
./cadenza --model /path/to/cadenza40.fgn2
```

### UCI Options
- `Hash` (`1..32768` MB, default `64`)
- `Threads` (`1..256`, default `1`)
- `Move Overhead` (`0..5000` ms, default `30`)
- `MultiPV` (`1..256`, default `1`)
- `Ponder` (`true`/`false`, default `false`)
- `AdaptiveTime` (`true`/`false`, default `true`)
- `Contempt` (`-100..100`, default `0`)
- `UCI_Chess960` (`true`/`false`, default `false`)
- `EvalFile` / `NetPath` (path to `.fgn2` weights file)
- `Clear Hash` (button)
