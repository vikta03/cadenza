<p align="center">
  <img src="logo.png" alt="Cadenza Logo" width="128" height="128">
</p>

# Cadenza 6.0

A C++20 UCI chess engine with its own neural network, trained from scratch on 40 billion positions.

- **Author:** Sserwanja Remmy Victor (Uganda 🇺🇬)
- **License:** GPL-3.0-or-later *(the vendored Fathom tablebase reader keeps its MIT notice)*
- **Download:** [v6.0.0](https://github.com/vikta03/cadenza/releases/tag/v6.0.0) has the engine as built for my own PC, and the network on its own.

> This repository is my engine library. The 6.0 build is made for my laptop (Intel i5-12450H, Linux) and will not start on processors without the same instructions. For any other PC, build it from source as shown below. Earlier versions stay as they were: [4.2](https://github.com/vikta03/cadenza/tree/v4.2.0) and [4.1](https://github.com/vikta03/cadenza/tree/v4.1.0), with ready builds for Windows, Linux and macOS.

---

## What is new since 4.2

**A new network.** Cadenza 4.2 and 5.x looked at where the pieces stand. Cadenza 6 sees three things:

| Input | Possible inputs | What it tells the network |
|---|---:|---|
| Piece placement | 24,576 | which piece stands where, seen from each king's square |
| Threats | 59,808 | which piece attacks or defends which other piece |
| Pawn pairs | 4,560 | how neighbouring pawns stand to each other |

Each input owns 768 numbers, 68.3 million in all. The rows that fit the position are added up once for each side, each sum is folded in half and multiplied with itself, and one of 16 output sections (chosen by the number of pieces) turns the result into a score. After a move, only the rows that changed are added or taken away.

**A retuned search.** 79 search settings were tuned together with this network, in 78,000 games.

**Faster code.** Earlier requests to memory, 2 MB memory pages for the move-ordering tables, and a Clang build that is optimised with a speed profile.

---

## Measured strength

Both colours of every opening, no tablebases, no time forfeits or illegal moves. These are my own matches, not rating-list results.

| Match | Conditions | Games | Elo (95% range) |
|---|---|---:|---:|
| Cadenza 6 with its first tuning against Cadenza 5.2 | 146,000 against 200,000 positions per move (makes up for 6's lower speed) | 2,000 | **+35.7** (+28.6 to +43.0) |
| Second tuning (this release) against the first tuning | 100,000 positions per move each | 4,000 | **+8.6** (+3.7 to +13.5) |

Cadenza 5.0 to 5.2 were not released here. Cadenza 6.0 has not been matched directly against 4.2 or 5.2, and not on a real clock.

---

## Build

```bash
# 1. put cadenza60.c6 from the v6.0.0 release into models/
make -j                          # build/cadenza (fast) and build/cadenza-verify (internal checks on)
./build/cadenza selftest
./build/cadenza bench 10         # 217,085 positions

./package_cadenza.sh 6.0 --no-register   # the release build: Clang, speed profile, every check -> dist/
```

It needs a C++20 compiler and a processor with AVX2 and BMI2. `package_cadenza.sh` also needs `clang++` and `llvm-profdata` of the same version.

**UCI options:** `Hash`, `Threads`, `Move Overhead`, `MultiPV`, `Ponder`, `AdaptiveTime`, `Contempt`, `UCI_Chess960`, `SyzygyPath`, `SyzygyProbeDepth`, `SyzygyProbeLimit`, `Syzygy50MoveRule`, `EvalFile` / `NetPath` (default: the built-in network).

## Training

The trainer, the data filter and the download tool are in [`training/`](training/README.md).

## Lineage and credits

Cadenza grew out of my earlier engines **FORGE** and **Boring**. Its network and training are my work, built on ideas and data that deserve their names:

- **[Stockfish](https://github.com/official-stockfish/Stockfish):** the idea and the piece map of the threat inputs, and the rules of the training-data filter ([nnue-pytorch](https://github.com/official-stockfish/nnue-pytorch)).
- **[Leela Chess Zero](https://lczero.org)** and the Stockfish community: the public training data.
- **[Fathom](https://github.com/jdart1/Fathom):** tablebase probing.
