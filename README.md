<p align="center">
  <img src="logo.png" alt="Cadenza Logo" width="128" height="128">
</p>

# Cadenza 4.2

An original C++20 NNUE UCI chess engine evolving from the **FORGE / Boring** codebase — featuring **embedded zero-config NNUE weights**, **Lazy SMP multi-threading (`Threads 1..256`)**, **Syzygy tablebase probing (`SyzygyPath` via Fathom)**, and **full Chess960 (`UCI_Chess960`)** support.

- **Author:** Sserwanja Remmy Victor (Uganda 🇺🇬)
- **License:** GPL-3.0-or-later *(vendored Fathom Syzygy probing retains its MIT notice)*
- **Releases (zero-config embedded Windows `.exe` & Linux binaries):** [GitHub Releases](https://github.com/vikta03/cadenza/releases)

---

## Originality & Lineage

- Original C++20 chess engine evolving from the author's **FORGE / Boring** codebase (`GPL-3.0-or-later`).
- Original **`FGN2`** single-layer pairwise quantized NNUE architecture (`1280` L1 hidden units, `32` king buckets, `16` output buckets, AVX-VNNI / AVX2 / scalar kernels, Finny-table incremental refresh) trained from scratch by the author on curated **Lc0 + Stockfish/self-play + Syzygy-oracle** data.
- **Zero-config releases:** Release binaries embed `cadenza40.fgn2` directly in read-only memory (`EvalFile` defaults to `<embedded>`) — no external files required, while still supporting runtime `--model` or UCI `EvalFile` overrides.

---

## Engine Highlights

- **Lazy SMP (`Threads 1..256`):** Lock-free C++20 `std::atomic_ref` **XOR-verified 32-byte cluster TT** (zero torn reads, zero dirty cache-line writes on matching-generation read hits), persistent `alignas(64)` per-thread workers, Stockfish-style depth diversity, and best-thread voting. **Bit-identical `Threads=1` determinism** (`bench 10` = `232,815` nodes).
- **Syzygy Tablebases (Fathom):** Thread-safe root DTZ/WDL + interior WDL probing (`SyzygyPath`, `SyzygyProbeDepth`, `SyzygyProbeLimit`, `Syzygy50MoveRule`).
- **Search & Time Management:** S1A ProbCut/aspiration fixes, M2 SPSA-tuned search parameters, 6-table `S1B_V2` correction history, `CADENZA_V2_TM` + `C4_TM_SAFE` negative-clock protection, `Ponder`, `MultiPV`, `Contempt`, `UCI_Chess960`.

---

## Measured Benchmarks (Controlled Paired-Opening Matches)

All matches run with `book_sprt.epd` (color-reversed opening pairs), `0` forfeits, `0` illegal moves:

| Match | TC | Games | W / D / L | Score | Elo (95% CI) | Notes |
|---|---|---:|---:|---:|---:|---|
| **Cadenza 4.1 (`4T` vs `1T`)** | `4+0.04` | 40 | `+12 =27 −1` | `63.75%` | **`+98.1`** (`[+61, +137]`) | `2.84×` in-game NPS, `+1.0` ply median depth |
| **Cadenza 4.0 (`1T`) vs Stockfish 19 AVX2 (`1T`)** | `4+0.04` | 100 | `+1 =50 −49` | `26.00%` | **`−181.7`** (`[−230, −139]`) | Matched `15.0` vs `15.0` median depth |
| **Cadenza 4.0 (`1T`) vs Stockfish 18 (`UCI_Elo=3190`)** | `4+0.04` | 40 | `+35 =1 −4` | `88.75%` | **`+358.8`** (`[+241, +636]`) | Above Stockfish's `UCI_LimitStrength` ceiling |
| **Cadenza 4.0 (`1T`) vs Tensegrity 4.0 (HCE, `1T`)** | `4+0.04` | 100 | `+90 =10 −0` | `95.00%` | **`+511.5`** (`[+424, +636]`) | Shared search backbone; isolates NNUE vs HCE |

> *Note:* Against native AVX2 Stockfish 19 (`−182 Elo` on a balanced opening book), single-thread `Cadenza 4.x` sits in the approximate **Stockfish 14–15** neighborhood (`~3400–3500` CCRL 1CPU ballpark). These are controlled local measurements, not official rating-list figures.

---

## Build & Run

```bash
# Build with embedded weights (download cadenza40.fgn2 from Releases first)
make ARCH=native EMBED_NET=cadenza40.fgn2

# Or build with external weights auto-discovery
make ARCH=native      # or avxvnni / avx2 / avx2-nopext / portable

# Assertion-enabled verification build
make verify EMBED_NET=cadenza40.fgn2

# Verification & benchmarks
./cadenza selftest
./cadenza bench 10          # 232,815 nodes (1T deterministic)
./cadenza bench 12 4        # 4-thread Lazy SMP benchmark
```

### UCI Options
`Hash` (`1..32768`), `Threads` (`1..256`), `Move Overhead` (`0..5000`), `MultiPV` (`1..256`), `Ponder`, `AdaptiveTime`, `Contempt` (`-100..100`), `UCI_Chess960`, `SyzygyPath`, `SyzygyProbeDepth` (`1..100`), `SyzygyProbeLimit` (`0..7`), `Syzygy50MoveRule`, `EvalFile` / `NetPath` (default `<embedded>`), `Clear Hash`.
