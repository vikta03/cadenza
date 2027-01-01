// Runs Stockfish's own filter code and ours over the same positions. Every decision must match.
#define C6_PLAIN_CAST
#include <functional>
#include "filter.h"
#include "training_data_loader_structs.h"
using namespace binpack; constexpr int TREE_SAMPLE_PLY = 9999;
#include "sf_pred.inc"
int main(int a, char** v) {
    for (int m = 0; m < 5; ++m) {
        DataloaderSkipConfig s{}; FilterConfig f; s.filtered = s.wld_filtered = true; s.random_fen_skipping = f.random_skip = m == 1 ? 0 : m == 2 ? 10 : 3; s.early_fen_skipping = f.early = m == 2 ? 28 : 18; s.soft_early_fen_skipping = f.soft_early = m == 3 ? 0 : 32; s.simple_eval_skipping = -1;
        if (m == 1) { f.pc[1] = .6893201149773951; f.pc[2] = 2.9285769485515805; f.pc[3] = 1.4386005301749225; } if (m == 4) f.wld = s.wld_filtered = false, f.decided = 0;
        s.pc_y0 = f.pc[0]; s.pc_y1 = f.pc[1]; s.pc_y2 = f.pc[2]; s.pc_y3 = f.pc[3]; s.pc_y4 = f.pc[4]; s.ply_x1 = f.plyx[0]; s.ply_x2 = f.plyx[1]; s.ply_x3 = f.plyx[2]; s.ply_x4 = f.plyx[3]; s.ply_y1 = f.plyy[0]; s.ply_y2 = f.plyy[1]; s.ply_y3 = f.plyy[2]; s.ply_y4 = f.plyy[3];
        s.tree_sample_accept = f.tree_accept; s.decided_score = f.decided; s.decided_accept = f.decided_accept;
        if (a > 2) f.decided_accept = .31;   // deliberate fault: the check must notice it
        auto ref = make_skip_predicate(s); Filter me(f); long n = 0, keep = 0, diff = 0; FILE* fp = fopen(v[1], "rb"); unsigned char h[8]; std::vector<unsigned char> c;
        while (fread(h, 1, 8, fp) == 8) { c.resize(h[4] | h[5] << 8 | h[6] << 16 | uint32_t(h[7]) << 24); if (fread(c.data(), 1, c.size(), fp) != c.size()) break; ChunkReader r; while (r.hasNext(c)) { auto e = r.next(c); bool x = ref(e), y = me(e) != Filter::Keep; ++n; keep += !x; diff += x != y; } }
        fclose(fp); printf("setting %d: %ld positions, Stockfish keeps %ld (%.1f%%), different decisions %ld\n", m, n, keep, 100. * keep / n, diff);
    }
}
