// How many positions does each rule remove, and what is left, for several settings?
#include <cstdio>
#include "filter.h"
using namespace binpack;
int main(int a, char** v) {
    const char* nm[] = {"kept","no score","placeholder","early ply","random","tactical","result mismatch","decided","soft early","piece balance","50-move","tree"};
    for (double mx : {.975, .9, .75, .5, 0.}) {
        FilterConfig f; f.random_skip = 0; f.q_labels = std::string(v[1]).find("_q") != std::string::npos; f.max_piece_skip = mx; f.promotions = true; if (mx == 0.) f.pc[0] = f.pc[1] = f.pc[2] = f.pc[3] = f.pc[4] = 0;
        Filter F(f); long n = 0, why[Filter::N] = {}, pcs[33] = {}; FILE* fp = fopen(v[1], "rb"); unsigned char h[8]; std::vector<unsigned char> c; double q = 0; long big = 0, draw = 0;
        while (fread(h, 1, 8, fp) == 8) { c.resize(h[4] | h[5] << 8 | h[6] << 16 | uint32_t(h[7]) << 24); if (fread(c.data(), 1, c.size(), fp) != c.size()) break; ChunkReader r; while (r.hasNext(c)) { auto e = r.next(c); auto w = F(e); ++n; ++why[w]; if (w == Filter::Keep) { ++pcs[e.pos.piecesBB().count()]; draw += e.result == 0; } } }
        fclose(fp); if (mx == .975) { printf("%s: %ld positions |", v[1], n); for (int i = 1; i < Filter::N; ++i) if (why[i]) printf(" %s %.1f%%", nm[i], 100. * why[i] / n); puts(""); }
        printf("  strongest piece-balance skip %.3f%s: kept %.1f%% = %.0fM per GB, draws %.2f, pieces 3-8 %.2f 9-16 %.2f 17-24 %.2f 25-32 %.2f\n", mx, mx == 0. ? " (no balancing)" : "", 100. * why[0] / n, why[0] / 41.9e6 * 1e3, double(draw) / why[0], [&]{long s=0;for(int i=0;i<9;++i)s+=pcs[i];return double(s)/why[0];}(), [&]{long s=0;for(int i=9;i<17;++i)s+=pcs[i];return double(s)/why[0];}(), [&]{long s=0;for(int i=17;i<25;++i)s+=pcs[i];return double(s)/why[0];}(), [&]{long s=0;for(int i=25;i<33;++i)s+=pcs[i];return double(s)/why[0];}());
    }
}
