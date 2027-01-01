# How the Cadenza 6 network was trained
Forty billion positions, a 768-wide network, one RTX 5090 for about five hours (1 January 2027).

1. `./setup.sh` fetches Stockfish's binpack reader and compiles the tools.
2. `python3 fetch.py SPOOL` downloads public training data in random pieces (`fetch.py list` shows the collections).
3. `bin/prep SPOOL OUT` decodes, filters and mixes them into 32-byte records while the download is still running.
4. `python3 c6train.py --data OUT --out NETS --total 40e9 "768:l1=768"` trains. Each record is used once. It can be stopped and continued.
5. The finished `.c6p` file plays as it is: `setoption name EvalFile value NETS/FILE.c6p`.

`train.py`, `feat.cpp` and `feat2.cpp` hold the network definition and its inputs; `check_feat.py` proves that the fast and the plain input code agree, `check_filter.cpp` does the same for our filter against Stockfish's own. The engine repeats the input code in `src/c6_feat.h`.

**Credits.** The filter follows the rules, order and random numbers of `make_skip_predicate` in [nnue-pytorch](https://github.com/official-stockfish/nnue-pytorch) (GPL-3.0). The "threats" inputs use the piece map of Stockfish 19. The data comes from the public collections of the Stockfish and Leela Chess Zero communities.
