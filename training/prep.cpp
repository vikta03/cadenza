// Binpack pieces -> filtered, mixed 32-byte training records. Every thread decodes, filters and packs its own chunks.
//   prep SPOOL OUT [options]
// Follow mode: takes *.binpack from SPOOL as they appear, deletes each one it finishes (--keep: does not), stops at SPOOL/DONE.
// OUT receives s000000.bin, s000001.bin ... (complete files only) and val.bin (whole chunks never used for training).
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <memory>
#include <mutex>
#include <set>
#include <thread>
#include "filter.h"
namespace fs = std::filesystem; using namespace binpack; using Clock = std::chrono::steady_clock;
struct Rec { uint64_t occ; uint8_t pcs[16]; int16_t q, d; uint8_t stm, result, n, ply; }; static_assert(sizeof(Rec) == 32);
static uint64_t mix(uint64_t x) { x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL; x ^= x >> 27; x *= 0x94d049bb133111ebULL; return x ^ (x >> 31); }
static bool pack(const TrainingDataEntry& e, bool q, Rec& r) {
    const bool b = e.pos.sideToMove() == chess::Color::Black; uint8_t at[64]; uint64_t occ = 0; int n = 0;
    for (chess::Square s : e.pos.piecesBB()) { auto p = e.pos.pieceAt(s); int t = int(p.type()); if (t < 0 || t > 5) return false; int k = b ? int(s) ^ 56 : int(s); at[k] = uint8_t(t | (p.color() == e.pos.sideToMove() ? 0 : 8)); occ |= 1ULL << k; ++n; }
    if (n < 3 || n > 32) return false; r = Rec{}; r.occ = occ; int i = 0;
    for (uint64_t x = occ; x; x &= x - 1, ++i) r.pcs[i >> 1] |= uint8_t(at[std::countr_zero(x)] << (4 * (i & 1)));
    r.q = q ? int16_t(std::clamp<int>(e.score, -32000, 32000)) : int16_t(std::lrint(std::tanh(e.score / 410.) * 32000)); r.stm = b; r.result = e.result > 0 ? 2 : e.result < 0 ? 0 : 1; r.n = uint8_t(n); r.ply = uint8_t(std::min<int>(e.ply, 255)); return true;
}
static uint64_t key(const Rec& r) { uint64_t a, b; memcpy(&a, r.pcs, 8); memcpy(&b, r.pcs + 8, 8); return mix(r.occ + 0x9e3779b97f4a7c15ULL * (r.stm + 1)) ^ mix(a * 3 + 1) ^ mix(b * 5 + 7); }
// exact board identity for repetitions: piece placement by colour and type plus side to move
static uint64_t board(const chess::Position& p) { uint64_t h = p.sideToMove() == chess::Color::Black; for (int c = 0; c < 2; ++c) for (int t = 0; t < 6; ++t) h = mix(h * 0x9e3779b97f4a7c15ULL + p.piecesBB(chess::Piece(chess::PieceType(t), c ? chess::Color::Black : chess::Color::White)).bits()); return h; }
struct Input { FILE* f; fs::path p; std::string name; std::atomic<int> users{0}; std::atomic<bool> end{false}; ~Input() { if (f) fclose(f); } };
int main(int ac, char** av) {
    if (ac < 3) { fprintf(stderr, "prep SPOOL OUT [--threads N --shard POSITIONS --open N --max-ready N --val-every CHUNKS --max-val N --limit N --max-piece-skip X --random-skip N --rule50 N --cp --old --keep --keep-rep --no-dedupe --seed N]\n"); return 1; }
    fs::path in = av[1], out = av[2]; FilterConfig fc; fc.random_skip = 0; fc.q_labels = true; fc.promotions = true; fc.max_piece_skip = .9; fc.max_rule50 = 89;
    int nt = 4, open = 16, ready = 40; uint64_t shard = 10'000'000, limit = 0, maxval = 2'000'000, seed = 1; int vale = 400; bool keep = false, norep = true, dedupe = true, old = false;
    for (int i = 3; i < ac; ++i) { std::string a = av[i]; auto nx = [&] { if (++i >= ac) { fprintf(stderr, "missing value for %s\n", a.c_str()); exit(1); } return std::atof(av[i]); };
        if (a == "--threads") nt = int(nx()); else if (a == "--shard") shard = uint64_t(nx()); else if (a == "--open") open = int(nx()); else if (a == "--max-ready") ready = int(nx()); else if (a == "--val-every") vale = int(nx()); else if (a == "--max-val") maxval = uint64_t(nx()); else if (a == "--limit") limit = uint64_t(nx());
        else if (a == "--max-piece-skip") fc.max_piece_skip = nx(); else if (a == "--random-skip") fc.random_skip = int(nx()); else if (a == "--rule50") fc.max_rule50 = int(nx()); else if (a == "--cp") fc.q_labels = false; else if (a == "--old") old = true; else if (a == "--keep") keep = true; else if (a == "--keep-rep") norep = false; else if (a == "--no-dedupe") dedupe = false; else if (a == "--seed") seed = uint64_t(nx()); else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 1; } }
    if (old) { fc.early = 7; fc.random_skip = fc.soft_early = fc.decided = fc.max_rule50 = 0; fc.wld = fc.balance = fc.placeholders = false; norep = dedupe = false; }   // the converter used for 5.2 and the pilots
    fs::create_directories(out); for (auto& e : fs::directory_iterator(out)) if (e.path().extension() == ".tmp") { fprintf(stderr, "%s holds unfinished files from another run; use an empty folder\n", out.c_str()); return 1; }
    std::vector<uint32_t> seen; if (dedupe) seen.assign(1u << 26, 0);
    std::mutex qm, vm; std::vector<std::shared_ptr<Input>> live; std::set<std::string> taken; std::atomic<bool> stop{false}, fail{false}; std::atomic<uint64_t> pos{0}, kept{0}, vals{0}, dup{0}, rep{0}, chunks{0}, damaged{0}, files{0}; std::atomic<uint64_t> why[Filter::N]{}; std::atomic<int> nextid{0};
    struct Shard { FILE* f = nullptr; int id = 0; uint64_t n = 0; std::mutex m; }; std::vector<Shard> sh(open); FILE* vf = nullptr;
    auto nm = [&](int id, bool tmp) { char b[32]; snprintf(b, 32, "s%06d.bin%s", id, tmp ? ".tmp" : ""); return out / b; };
    auto wr = [&](const void* p, size_t n, FILE* f) { if (fwrite(p, 32, n, f) != n) { fprintf(stderr, "write failed (disk full?)\n"); fail = stop = true; } };
    auto start = [&](Shard& s) { s.id = nextid++; s.n = 0; s.f = fopen(nm(s.id, true).c_str(), "wb"); if (!s.f) { fprintf(stderr, "cannot create %s\n", nm(s.id, true).c_str()); fail = stop = true; } else setvbuf(s.f, nullptr, _IOFBF, 1 << 20); };
    auto finish = [&](Shard& s) { if (!s.f) return; if (fclose(s.f)) { fail = stop = true; } s.f = nullptr; if (s.n && !fail) fs::rename(nm(s.id, true), nm(s.id, false)); else fs::remove(nm(s.id, true)); };
    // shards fill to different sizes at first, so that they do not all complete at the same moment
    std::vector<uint64_t> cap(open); for (int i = 0; i < open; ++i) { start(sh[i]); cap[i] = std::max<uint64_t>(1, shard * (i + 1) / open); } if (vale) { vf = fopen((out / "val.bin.tmp").c_str(), "wb"); if (!vf) return 1; }
    auto count_ready = [&] { int n = 0; std::error_code ec; for (auto& e : fs::directory_iterator(out, ec)) { auto s = e.path().filename().string(); n += s[0] == 's' && e.path().extension() == ".bin"; } return n; };
    auto chunk = [&](std::vector<unsigned char>& c) -> bool {   // next chunk of any waiting file
        for (;;) {
            if (stop) return false; { std::lock_guard<std::mutex> l(qm);
                for (size_t i = 0; i < live.size();) { auto& L = *live[i]; unsigned char h[8]; bool ok = fread(h, 1, 8, L.f) == 8 && !memcmp(h, "BINP", 4); uint32_t z = ok ? h[4] | h[5] << 8 | h[6] << 16 | uint32_t(h[7]) << 24 : 0;
                    if (ok && z >= 34 && z < (64u << 20)) { c.resize(z); if (fread(c.data(), 1, z, L.f) == z) { ++chunks; if (live.size() > 1) std::rotate(live.begin(), live.begin() + 1, live.end()); return true; } ++damaged; } else if (!feof(L.f)) ++damaged;
                    if (!keep) fs::remove(L.p); ++files; live.erase(live.begin() + i); }
                std::vector<fs::path> f; std::error_code ec; bool done = fs::exists(in / "DONE"); for (auto& e : fs::directory_iterator(in, ec)) if (e.path().extension() == ".binpack" && !taken.count(e.path().filename())) f.push_back(e.path()); std::sort(f.begin(), f.end());
                for (auto& p : f) { if (live.size() >= 8) break; auto L = std::make_shared<Input>(); L->f = fopen(p.c_str(), "rb"); L->p = p; if (!L->f) continue; taken.insert(p.filename()); live.push_back(L); }
                if (!live.empty()) continue; if (done || keep) return false; }
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
        } };
    auto t0 = Clock::now(); std::vector<std::thread> th;
    for (int id = 0; id < nt; ++id) th.emplace_back([&, id] {
        Filter F(fc, mix(seed * 1000 + id)); rng::SplitMix64 g{mix(seed * 7919 + id)}; std::vector<std::vector<Rec>> buf(open); std::vector<Rec> vb; std::vector<unsigned char> c; std::vector<uint64_t> hist; uint64_t w[Filter::N];
        auto flush = [&](int i) { auto& s = sh[i]; std::lock_guard<std::mutex> l(s.m); size_t o = 0; auto& B = buf[i]; while (o < B.size() && !fail) { size_t k = std::min<uint64_t>(B.size() - o, cap[i] - s.n); wr(&B[o], k, s.f); s.n += k; o += k; if (s.n >= cap[i]) { finish(s); cap[i] = shard; if (!fail) start(s); } } B.clear(); };
        while (chunk(c)) {
            uint64_t ch = 0; for (size_t i = 0; i + 8 <= std::min<size_t>(c.size(), 64); i += 8) { uint64_t x; memcpy(&x, &c[i], 8); ch = mix(ch ^ x); } bool val = vale && ch % vale == 0; memset(w, 0, sizeof w); uint64_t n = 0, k = 0, du = 0, re = 0; F.new_file(); ChunkReader r; int lastply = 1 << 30;
            while (r.hasNext(c)) {
                auto e = r.next(c); ++n; bool again = false;
                if (norep) { if (e.ply != lastply + 1 || e.pos.rule50Counter() == 0) hist.clear(); lastply = e.ply; uint64_t b = board(e.pos); for (size_t i = 0; i < hist.size(); ++i) if (hist[i] == b) { again = true; break; } hist.push_back(b); }
                auto y = F(e); ++w[y]; if (y != Filter::Keep) continue; if (again) { ++re; continue; }
                Rec x; if (!pack(e, fc.q_labels, x)) continue;
                if (dedupe) { uint64_t h = key(x); uint32_t tag = uint32_t(h >> 32) | 1; std::atomic_ref<uint32_t> t(seen[h & (seen.size() - 1)]); if (t.load(std::memory_order_relaxed) == tag) { ++du; continue; } t.store(tag, std::memory_order_relaxed); }
                ++k; if (val) { vb.push_back(x); continue; } int i = int(g() % open); buf[i].push_back(x); if (buf[i].size() >= 4096) flush(i);
            }
            pos += n; dup += du; rep += re; for (int i = 0; i < Filter::N; ++i) why[i] += w[i];
            if (val) { std::lock_guard<std::mutex> l(vm); if (vals < maxval && vf) { wr(vb.data(), vb.size(), vf); vals += vb.size(); if (vals >= maxval) { fclose(vf); vf = nullptr; if (!fail) fs::rename(out / "val.bin.tmp", out / "val.bin"); } } vb.clear(); } else kept += k;
            if (limit && kept >= limit) stop = true;
            while (!stop && ready && count_ready() >= ready) std::this_thread::sleep_for(std::chrono::milliseconds(300));   // training is behind: wait instead of filling the disk
        }
        for (int i = 0; i < open; ++i) flush(i);
    });
    std::atomic<bool> over{false}; std::thread rpt([&] { int s = 0; while (!over) { std::this_thread::sleep_for(std::chrono::milliseconds(250)); if (++s % 80 == 0) { double t = std::chrono::duration<double>(Clock::now() - t0).count(); fprintf(stderr, "[prep] %.0f s: read %.1fM, kept %.1fM (%.2fM/s), %d files ready\n", t, pos / 1e6, kept / 1e6, kept / 1e6 / t, count_ready()); } } });
    for (auto& t : th) t.join(); over = true; rpt.join(); for (auto& s : sh) finish(s); if (vf) { fclose(vf); if (!fail) fs::rename(out / "val.bin.tmp", out / "val.bin"); }
    double t = std::chrono::duration<double>(Clock::now() - t0).count(); const char* nn[] = {"", "no score", "placeholder", "early", "random", "tactical", "result mismatch", "decided", "soft early", "piece balance", "50-move", "tree"};
    if (!fail) if (FILE* e = fopen((out / "END").c_str(), "wb")) fclose(e);   // tells the trainer that no more data will come
    printf("%s files %lu chunks %lu damaged %lu positions %lu kept %lu validation %lu repeated boards %lu duplicates %lu |", fail ? "FAILED" : "OK", files.load(), chunks.load(), damaged.load(), pos.load(), kept.load(), vals.load(), rep.load(), dup.load());
    for (int i = 1; i < Filter::N; ++i) if (why[i]) printf(" %s %.1f%%", nn[i], 100. * why[i] / pos); printf(" | %.1f s, %.1fM read/s, %.2fM kept/s\n", t, pos / 1e6 / t, kept / 1e6 / t); return fail;
}
