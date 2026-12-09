// Copyright (C) Damian Koba.
// SPDX-License-Identifier: GPL-3.0-or-later
//
// P-1 before the Proth test on the card (pm1.h). All values live on the card in the scaled form of the engine
// (Y = X*2^n mod N, gpu_proth_engine.h): products and squares keep it, and so do differences (linear), so the scaled
// 1 (= 2^n mod N) is the start of every product and gcd(Y, N) = gcd(X, N).
//
// Slots: GPU_X = x (stage 1: the running power), GPU_V0 = the product of stage 2, GPU_D = G = x^((kD)^2),
// GPU_W = S = x^((2k+1) D^2) (G(k+1) = G(k) S(k), S(k+1) = S(k) x^(2 D^2)); the baby table also uses GPU_D / GPU_W.
// Checkpoint pm1_k<k>_n<n>.bin every 5 minutes (stage, position, the values); a value read back with digits out of
// their bounds sends the run back to the last checkpoint (5 times in a row: an error, the card hands the candidate back).
// The gcd of stage 1 runs on the CPU while the card goes on with stage 2.
// LOTR_PM1_VERIFY=1: both stages recomputed with GMP and compared (small n only), LOTR_PM1_MAXBUF=n: at most n stored
// transforms in stage 2.

#include "pm1.h"
#include "gpu_proth_engine.h"
#include "storage_core.h"
#include <gmpxx.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <future>
#include <mutex>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <vector>
#include <fcntl.h>
#include <unistd.h>

namespace {

uint64_t s_B1 = 0, s_B2 = 0;
const double CK_SECS = 300.0;           // checkpoint interval
const uint64_t NOSTART = ~(uint64_t)0;  // stage 2 position: not started yet

typedef std::chrono::steady_clock Clk;
double secs_since(Clk::time_point t) { return std::chrono::duration<double>(Clk::now() - t).count(); }

std::string fmt_time(double s) {
    char b[64];
    const long t = (long)(std::max(0.0, s) + 0.5);
    if (t >= 86400) std::snprintf(b, sizeof b, "%ldd %02ldh %02ldm", t / 86400, t % 86400 / 3600, t % 3600 / 60);
    else if (t >= 3600) std::snprintf(b, sizeof b, "%ldh %02ldm %02lds", t / 3600, t % 3600 / 60, t % 60);
    else if (t >= 60) std::snprintf(b, sizeof b, "%ldm %02lds", t / 60, t % 60);
    else std::snprintf(b, sizeof b, "%lds", t);
    return b;
}
std::string fmt_pct(double f) {
    char b[32];
    std::snprintf(b, sizeof b, "%.2f%%", 100.0 * f);
    return b;
}

// ---- primes
std::vector<uint32_t> small_primes(uint32_t lim) {
    std::vector<uint8_t> c((size_t)lim + 1, 1);
    std::vector<uint32_t> ps;
    for (uint32_t i = 2; i <= lim; ++i) {
        if (!c[i]) continue;
        ps.push_back(i);
        for (uint64_t j = (uint64_t)i * i; j <= lim; j += i) c[j] = 0;
    }
    return ps;
}
uint32_t sqrt_lim(uint64_t x) { return (uint32_t)std::sqrt((double)x) + 2; }
// isp[x - lo] = 1 for the primes lo <= x <= hi; base = the primes up to at least sqrt(hi)
void prime_segment(uint64_t lo, uint64_t hi, const std::vector<uint32_t>& base, std::vector<uint8_t>& isp) {
    isp.assign(hi - lo + 1, 1);
    for (uint64_t x = lo; x <= hi && x < 2; ++x) isp[x - lo] = 0;
    for (uint32_t p : base) {
        const uint64_t pp = (uint64_t)p * p;
        if (pp > hi) break;
        for (uint64_t x = std::max(pp, (lo + p - 1) / p * p); x <= hi; x += p) isp[x - lo] = 0;
    }
}
// E = the product of the largest power <= B1 of every prime <= B1 (a product tree)
void stage1_exponent(uint64_t B1, mpz_class& E) {
    const std::vector<uint32_t> base = small_primes(sqrt_lim(B1));
    std::vector<mpz_class> v;
    unsigned __int128 acc = 1;
    const uint64_t SEG = (uint64_t)1 << 22;
    std::vector<uint8_t> isp;
    for (uint64_t lo = 2; lo <= B1; lo += SEG) {
        const uint64_t hi = std::min(B1, lo + SEG - 1);
        prime_segment(lo, hi, base, isp);
        for (uint64_t q = lo; q <= hi; ++q) {
            if (!isp[q - lo]) continue;
            uint64_t pe = q;
            while ((unsigned __int128)pe * q <= B1) pe *= q;
            if (acc * pe >> 64) { v.emplace_back((unsigned long)(uint64_t)acc); acc = 1; }
            acc *= pe;
        }
    }
    if (acc > 1) v.emplace_back((unsigned long)(uint64_t)acc);
    if (v.empty()) v.emplace_back(1ul);
    while (v.size() > 1) {
        std::vector<mpz_class> w;
        for (size_t i = 0; i + 1 < v.size(); i += 2) w.push_back(v[i] * v[i + 1]);
        if (v.size() & 1) w.push_back(v.back());
        v.swap(w);
    }
    E = v[0];
}
// odd j < D/2 with gcd(j, D) = 1 (D even): half of phi(D)
std::vector<unsigned> baby_list(unsigned D) {
    std::vector<unsigned> b;
    for (unsigned j = 1; j < D / 2; j += 2)
        if (std::gcd(j, D) == 1) b.push_back(j);
    return b;
}

// ---- checkpoint: header + values (scaled, < N) as 64-bit words
struct Hdr {
    char magic[8];     // "PLPM1v1"
    uint64_t k, B1, B2, pos, D;
    uint32_t n, stage, nvals, pad;
    double secs;
};
bool save_state(const std::string& file, const Hdr& h, const std::vector<mpz_class>& vals) {
    const std::string tmp = file + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) return false;
    bool ok = std::fwrite(&h, sizeof h, 1, f) == 1;
    for (const mpz_class& v : vals) {
        const uint64_t cnt = (mpz_sizeinbase(v.get_mpz_t(), 2) + 63) / 64;
        std::vector<uint64_t> w(cnt + 1, 0);
        size_t got = 0;
        mpz_export(w.data(), &got, -1, 8, 0, 0, v.get_mpz_t());
        ok = ok && std::fwrite(&cnt, 8, 1, f) == 1 && std::fwrite(w.data(), 8, cnt, f) == cnt;
    }
    ok = ok && std::fflush(f) == 0 && fsync(fileno(f)) == 0;
    ok = (std::fclose(f) == 0) && ok;
    if (!ok || std::rename(tmp.c_str(), file.c_str()) != 0) {
        std::remove(tmp.c_str());
        return false;
    }
    const int dfd = open(".", O_RDONLY | O_DIRECTORY);
    if (dfd >= 0) { fsync(dfd); close(dfd); }
    return true;
}
bool load_state(const std::string& file, uint64_t k, unsigned n, Hdr& h, std::vector<mpz_class>& vals) {
    FILE* f = std::fopen(file.c_str(), "rb");
    if (!f) return false;
    bool ok = std::fread(&h, sizeof h, 1, f) == 1 && std::memcmp(h.magic, "PLPM1v1", 8) == 0 && h.k == k && h.n == n &&
              h.nvals >= 1 && h.nvals <= 4;
    vals.clear();
    for (uint32_t i = 0; ok && i < h.nvals; ++i) {
        uint64_t cnt = 0;
        ok = std::fread(&cnt, 8, 1, f) == 1 && cnt <= ((uint64_t)n / 64 + 4);
        std::vector<uint64_t> w(cnt + 1, 0);
        ok = ok && std::fread(w.data(), 8, cnt, f) == cnt;
        mpz_class v;
        if (ok) mpz_import(v.get_mpz_t(), cnt, -1, 8, 0, 0, w.data());
        vals.push_back(v);
    }
    std::fclose(f);
    return ok;
}

bool already_done(const std::string& key, uint64_t B1, uint64_t B2) {
    std::ifstream f("pm1_done.txt");
    std::string line;
    const std::string pre = key + " P-1 B1=";
    while (std::getline(f, line)) {
        if (line.compare(0, pre.size(), pre) != 0) continue;
        unsigned long long b1 = 0, b2 = 0;
        if (std::sscanf(line.c_str() + pre.size(), "%llu B2=%llu", &b1, &b2) == 2 && b1 >= B1 && b2 >= B2) return true;
    }
    return false;
}

// Several P-1 run side by side on the card (as many as the candidates at once, from the quick test) while the table of
// stage 2 of the next one fits the free memory (small n: the table is small); otherwise the next one waits for the
// running ones (100M: one table takes the card). A P-1 takes 16 stored transforms for stage 1 and the rest of its table
// only in stage 2 (by then the engines of the other candidates exist), but its whole table is reserved when it starts:
// the free memory a next P-1 counts on is the card's free memory minus what the running ones will still take. All the
// stored transforms of P-1 are taken and freed under the gate's lock; GATE_MARGIN stays free for the engines.
class GateSlot;
struct Gate {
    std::mutex m;
    std::condition_variable cv;
    std::vector<GateSlot*> run;   // the running P-1
};
Gate& the_gate() {
    static Gate G;
    return G;
}
const size_t GATE_MARGIN = (size_t)768 << 20;

class GateSlot {   // the turn of one P-1 and its stored transforms (freed on every return, also after an error)
public:
    // need: the stored transforms wanted; need_min: the fewest worth running next to another P-1
    GateSlot(GpuEngine* g, int need, int need_min) : g_(g), bytes_(std::max<size_t>(gpu_tbuf_bytes(g), 1)) {
        Gate& G = the_gate();
        std::unique_lock<std::mutex> lk(G.m);
        size_t r = 0;
        while (!G.run.empty() && (r = room(G)) < (size_t)need_min * bytes_ + GATE_MARGIN)
            G.cv.wait_for(lk, std::chrono::seconds(2));
        resv_ = need;   // alone on the card: in stage 2 as many as fit
        if (!G.run.empty()) resv_ = (int)std::min<size_t>((size_t)need, (r - GATE_MARGIN) / bytes_);
        held_ = gpu_tbuf_grow(g_, std::min(16, resv_));   // stage 1
        G.run.push_back(this);
        in_ = true;
    }
    int grow() {   // stage 2: the rest of the reserved table (fewer when the card is full); returns how many are held
        std::lock_guard<std::mutex> lk(the_gate().m);
        held_ = gpu_tbuf_grow(g_, resv_);
        return held_;
    }
    void trim(int count) {   // keeps the first count (the rest freed, no longer reserved)
        std::lock_guard<std::mutex> lk(the_gate().m);
        gpu_tbuf_trim(g_, count);
        held_ = gpu_tbuf_count(g_);
        resv_ = held_;
    }
    void release() {
        if (!in_) return;
        in_ = false;
        Gate& G = the_gate();
        {
            std::lock_guard<std::mutex> lk(G.m);
            try { gpu_tbuf_free(g_); } catch (...) {}
            held_ = resv_ = 0;
            G.run.erase(std::remove(G.run.begin(), G.run.end(), this), G.run.end());
        }
        G.cv.notify_all();
    }
    ~GateSlot() { release(); }
    GateSlot(const GateSlot&) = delete;
    GateSlot& operator=(const GateSlot&) = delete;

private:
    size_t room(const Gate& G) const {   // the free memory minus what the running P-1 will still take
        const size_t fr = gpu_free_bytes(g_);
        size_t pend = 0;
        for (const GateSlot* s : G.run) pend += (size_t)std::max(0, s->resv_ - s->held_) * s->bytes_;
        return fr > pend ? fr - pend : 0;
    }
    GpuEngine* g_;
    size_t bytes_;
    int resv_ = 0, held_ = 0;
    bool in_ = false;
};

}  // namespace

void pm1_set_bounds(uint64_t B1, uint64_t B2) {
    s_B1 = B1;
    s_B2 = B1 ? (B2 ? std::max(B2, B1) : B1 * 30) : 0;
}
bool pm1_enabled() { return s_B1 != 0; }
static bool s_only = false;
void pm1_set_only(bool on) { s_only = on; }
bool pm1_only() { return s_only; }
uint64_t pm1_b1() { return s_B1; }
uint64_t pm1_b2() { return s_B2; }

namespace {
double pi_est(double x) {   // the count of primes <= x (an estimate)
    if (x < 3) return 0;
    const double l = std::log(x);
    return x / l * (1 + 1 / l + 2.51 / (l * l));
}
// stage 1: ~1.4427 B1 squarings + a product (~1.4 squarings) per 6 bits; stage 2: ~0.87 products per prime in (B1, B2]
// (the pairs kD +- j) + 2 products per giant step (D ~1050)
uint64_t units1(uint64_t B1) { return (uint64_t)(1.4427 * (double)B1 * (1 + 1.4 / 6)); }
uint64_t units2(uint64_t B1, uint64_t B2) {
    if (B2 <= B1) return 0;
    return (uint64_t)(1.4 * (0.87 * (pi_est((double)B2) - pi_est((double)B1)) + 2.0 * (double)(B2 - B1) / 1050.0));
}
}  // namespace

uint64_t pm1_units() { return s_B1 ? units1(s_B1) + units2(s_B1, s_B2) : 0; }
bool pm1_done_before(uint64_t k, unsigned n) {
    return s_B1 && already_done(std::to_string(k) + "*2^" + std::to_string(n) + "+1", s_B1, s_B2);
}

int pm1_run_gpu(GpuEngine* g, uint64_t k, unsigned n, const mpz_t Nm, const Pm1Out& out) {
    const uint64_t B1 = s_B1, B2 = s_B2;
    if (B1 == 0) return 0;
    const std::string key = std::to_string(k) + "*2^" + std::to_string(n) + "+1";
    const std::string bounds = "B1=" + std::to_string(B1) + ", B2=" + std::to_string(B2);
    if (already_done(key, B1, B2)) {
        out.line("[P-1] " + key + ": already done with these bounds (pm1_done.txt) - skipped");
        return 0;
    }
    const std::string file = "pm1_k" + std::to_string(k) + "_n" + std::to_string(n) + ".bin";
    const bool verify = std::getenv("LOTR_PM1_VERIFY") != nullptr;
    // the stored transforms: 16 for stage 1, the baby table of stage 2 (D up to 2310); next to another P-1 at least
    // the table of D = 1050 (the other candidates on the card meanwhile run their Proth tests or wait here)
    int want2 = (int)baby_list(2310).size() + 4;
    if (const char* e = std::getenv("LOTR_PM1_MAXBUF")) want2 = std::max(28, std::min(want2, std::atoi(e)));
    const int need = B2 > B1 ? std::max(16, want2) : 16;
    const int need_min = B2 > B1 ? std::min(need, (int)baby_list(1050).size() + 4) : 16;
    GateSlot slot(g, need, need_min);
    if (already_done(key, B1, B2)) {   // (again: another engine may have done it while this one waited)
        out.line("[P-1] " + key + ": already done with these bounds (pm1_done.txt) - skipped");
        return 0;
    }

    const mpz_class N(Nm);
    mpz_class one_s;   // the scaled 1 = 2^n mod N
    mpz_setbit(one_s.get_mpz_t(), n);
    one_s %= N;
    auto scaled = [&](const mpz_class& v) { mpz_class t = v; t <<= n; t %= N; return t; };
    auto plain = [&](const mpz_class& y) {   // X = -k*Y mod N
        mpz_class t = y * (unsigned long)k;
        t %= N;
        if (t != 0) t = N - t;
        return t;
    };
    // the progress: in place in a terminal (out.live), else a line every 10 %
    auto progress = [&](const std::string& what, double frac, double el, double done0, double& next) {
        const double rate = (frac > done0 && el > 0) ? (frac - done0) / el : 0;
        const std::string eta = rate > 0 ? fmt_time((1.0 - frac) / rate) : "?";
        if (out.live) out.live("P-1 " + what + " | " + fmt_pct(frac) + " | ETA " + eta);
        else if (frac >= next) {
            out.line("[P-1] " + key + " " + what + " " + fmt_pct(frac) + " | ETA " + eta);
            while (next <= frac) next += 0.1;
        }
    };

    const auto t_all = Clk::now();
    // the work units for the batch ETA (out.work): stage 1 up to U1, stage 2 up to U, all of U when the candidate ends
    const uint64_t U1 = units1(B1), U = U1 + units2(B1, B2);
    uint64_t reported = 0;
    auto work_to = [&](uint64_t upto) {
        upto = std::min(upto, U);
        if (out.work && upto > reported) {
            out.work(upto - reported);
            reported = upto;
        }
    };
    double prev_secs = 0;
    Hdr st{};
    std::vector<mpz_class> vals;
    bool resumed = load_state(file, k, n, st, vals);
    if (resumed && st.B1 != B1) {
        out.line("[P-1] WARNING " + key + ": checkpoint " + file + " was made with B1=" + std::to_string(st.B1) +
                 " - starting again with B1=" + std::to_string(B1));
        resumed = false;
    }
    if (resumed) prev_secs = st.secs;
    auto elapsed = [&] { return prev_secs + secs_since(t_all); };
    auto make_hdr = [&](uint32_t stage, uint64_t pos, uint64_t D, uint32_t nv) {
        Hdr h{};
        std::memcpy(h.magic, "PLPM1v1", 8);
        h.k = k; h.n = n; h.B1 = B1; h.B2 = B2; h.pos = pos; h.D = D; h.stage = stage; h.nvals = nv;
        h.secs = elapsed();
        return h;
    };
    auto read_ok = [&](int slot, mpz_class& v) { return gpu_get(g, slot, v.get_mpz_t()); };

    auto report_factor = [&](const mpz_class& f, int stage) {
        const std::string fs = f.get_str();
        char ts[64];
        std::snprintf(ts, sizeof ts, "%.3f", elapsed());
        append_line_txt("composite.txt", key + " is not prime. P-1 factor: " + fs + " (stage " + std::to_string(stage) + ", " +
                                             bounds + ") Time : " + ts + " sec.");
        out.line("[!] FACTOR FOUND: " + key + " is divisible by " + fs + " (P-1 stage " + std::to_string(stage) + ", " +
                 bounds + ") Time : " + ts + " sec.");
        std::remove(file.c_str());
        work_to(U);
        return 1;
    };
    // a gcd result: 1 = no factor, N = all factors at once (no factor reported), else a factor
    auto is_factor = [&](const mpz_class& gg) { return gg > 1 && gg < N && mpz_divisible_p(N.get_mpz_t(), gg.get_mpz_t()); };

    // ================= stage 1: x = 3^E
    mpz_class E;
    stage1_exponent(B1, E);
    const long nb = (long)mpz_sizeinbase(E.get_mpz_t(), 2);
    mpz_class Y1;   // x (scaled) after stage 1
    double t_s1 = 0;
    const bool s1_done = resumed && st.stage == 2;
    if (s1_done) {
        Y1 = vals[0];
        out.line("[P-1] " + key + ": " + bounds + ", stage 1 done before (" + file + ")");
    }
    else {
        int w = 5, ntab = 16;
        const int got = gpu_tbuf_count(g);   // (16 taken at the start; the rest of the table in stage 2)
        while (w > 1 && got < ntab) { --w; ntab >>= 1; }
        if (got < 1) throw std::runtime_error("P-1: no card memory for a stored transform");
        long i = nb - 1;
        bool started = false;
        if (resumed && st.stage == 1 && (long)st.pos < nb) {
            i = (long)st.pos;
            started = true;
            gpu_set(g, GPU_X, vals[0].get_mpz_t());
        }
        {
            std::ostringstream s;
            s << "[P-1] " << key << ": " << bounds << " | stage 1: " << nb << " squarings + ~" << nb / (w + 1)
              << " products (window " << w << ")";
            if (started) s << ", resumed at " << fmt_pct((double)(nb - 1 - i) / nb);
            out.line(s.str());
        }
        for (int t = 0; t < ntab; ++t) {   // T[t] = 3^(2t+1)
            mpz_class v;
            mpz_ui_pow_ui(v.get_mpz_t(), 3, 2 * t + 1);
            gpu_set(g, GPU_W, scaled(v).get_mpz_t());
            gpu_fwd(g, t, GPU_W);
        }
        const auto t1 = Clk::now();
        auto t_ck = t1, t_live = t1;
        const double f0 = (double)(nb - 1 - i) / nb;
        double next_line = std::floor(f0 * 10) / 10 + 0.1;
        mpz_class good = started ? vals[0] : mpz_class(0);
        long good_i = i;
        int fails = 0;
        unsigned pend = 0;
        unsigned long ops = 0;
        for (;;) {
            while (i >= 0) {
                if (!mpz_tstbit(E.get_mpz_t(), i)) { ++pend; --i; continue; }
                long j = std::max(i - w + 1, 0L);
                while (!mpz_tstbit(E.get_mpz_t(), j)) ++j;
                unsigned v = 0;
                for (long t = i; t >= j; --t) v = (v << 1) | (unsigned)mpz_tstbit(E.get_mpz_t(), t);
                pend += (unsigned)(i - j + 1);
                if (!started) {   // the top window: x = 3^v (the squares of 1 skipped)
                    mpz_class t;
                    mpz_ui_pow_ui(t.get_mpz_t(), 3, v);
                    gpu_set(g, GPU_X, scaled(t).get_mpz_t());
                    started = true;
                }
                else {
                    gpu_square(g, GPU_X, pend);
                    gpu_mul_t(g, GPU_X, GPU_X, (int)(v - 1) / 2);
                }
                pend = 0;
                i = j - 1;
                if (++ops % 32) continue;
                gpu_pace(g);
                const double frac = (double)(nb - 1 - i) / nb;
                work_to((uint64_t)(frac * (double)U1));
                if (secs_since(t_live) >= 1.0) {
                    t_live = Clk::now();
                    progress("stage 1", frac, secs_since(t1), f0, next_line);
                }
                if (secs_since(t_ck) < CK_SECS) continue;
                t_ck = Clk::now();
                mpz_class y;
                if (!read_ok(GPU_X, y)) {
                    if (++fails >= 5) throw std::runtime_error("P-1 stage 1: 5 read-backs in a row with digits out of bounds");
                    out.line("[P-1] WARNING " + key + ": digits out of bounds in stage 1 - back to the last checkpoint");
                    gpu_set(g, GPU_X, good.get_mpz_t());
                    i = good_i;
                    started = good != 0;
                    pend = 0;
                    continue;
                }
                fails = 0;
                good = y;
                good_i = i;
                save_state(file, make_hdr(1, (uint64_t)i, 0, 1), { y });
            }
            if (pend) gpu_square(g, GPU_X, pend);
            pend = 0;
            if (read_ok(GPU_X, Y1)) break;
            if (++fails >= 5) throw std::runtime_error("P-1 stage 1: 5 read-backs in a row with digits out of bounds");
            out.line("[P-1] WARNING " + key + ": digits out of bounds at the end of stage 1 - back to the last checkpoint");
            i = good_i;
            started = good != 0;
            if (started) gpu_set(g, GPU_X, good.get_mpz_t());
        }
        t_s1 = secs_since(t1);
        save_state(file, make_hdr(2, NOSTART, 0, 1), { Y1 });
    }
    work_to(U1);
    const mpz_class x1 = plain(Y1);
    if (verify) {
        mpz_class ref;
        const mpz_class three(3);
        mpz_powm(ref.get_mpz_t(), three.get_mpz_t(), E.get_mpz_t(), N.get_mpz_t());
        out.line(std::string("[P-1 VERIFY] stage 1 (GMP 3^E mod N): ") + (ref == x1 ? "equal" : "DIFFERENT"));
    }
    // the gcd of stage 1 on the CPU, while the card goes on
    std::future<mpz_class> f1 = std::async(std::launch::async, [N, x1] {
        mpz_class t = x1 - 1, r;
        mpz_gcd(r.get_mpz_t(), t.get_mpz_t(), N.get_mpz_t());
        return r;
    });
    auto s1_factor = [&](bool wait) -> int {   // 1: stage 1 found a factor (reported)
        if (!f1.valid()) return 0;
        if (!wait && f1.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return 0;
        const mpz_class r = f1.get();
        return is_factor(r) ? report_factor(r, 1) : 0;
    };
    std::string s1_time = s1_done ? std::string("before") : fmt_time(t_s1);
    if (B2 <= B1) {
        if (s1_factor(true)) return 1;
    }
    else {
        // ================= stage 2: B1 < q <= B2
        static const unsigned DL[] = { 210, 420, 630, 840, 1050, 1260, 1470, 1680, 1890, 2310 };
        const int got = slot.grow();
        const bool resume2 = s1_done && st.pos != NOSTART;
        unsigned D = 0;
        for (unsigned d : DL)
            if ((int)baby_list(d).size() + 4 <= got && (d == 210 || (B2 - B1) / d >= 8)) D = d;
        bool cont = false;
        if (resume2 && (int)baby_list((unsigned)st.D).size() + 4 <= got) { D = (unsigned)st.D; cont = true; }
        else if (resume2) out.line("[P-1] WARNING " + key + ": stage 2 checkpoint with D=" + std::to_string(st.D) +
                                   " does not fit the card now - stage 2 starts again");
        if (D == 0) throw std::runtime_error("P-1 stage 2: no card memory for 28 stored transforms");
        const std::vector<unsigned> bj = baby_list(D);
        const int NB = (int)bj.size(), TX = NB, T8 = NB + 1, TT = NB + 2, T2 = NB + 3, TG = TX, TS = T8;
        slot.trim(NB + 4);   // exactly that many (the rest freed)
        const uint64_t k_lo = B1 / D, k_hi = (B2 + D / 2) / D;
        uint64_t kk = cont ? st.pos : k_lo;
        {
            std::ostringstream s;
            s << "[P-1] " << key << ": stage 1 " << s1_time << " | stage 2: D=" << D << ", " << NB + 4 << " stored transforms ("
              << std::fixed;
            s.precision(1);
            s << (double)gpu_tbuf_bytes(g) * (NB + 4) / 1e9 << " GB), " << (k_hi - k_lo + 1) << " giant steps";
            if (cont) s << ", resumed at " << fmt_pct((double)(kk - k_lo) / (double)(k_hi - k_lo + 1));
            out.line(s.str());
        }
        // x and its transform; the baby table T[t] = x^(j^2) (A = x^(j^2), dA = x^(4j+4): A(j+2) = A dA, dA(j+2) = dA x^8)
        gpu_set(g, GPU_X, Y1.get_mpz_t());
        gpu_fwd(g, TX, GPU_X);
        gpu_copy(g, GPU_D, GPU_X);
        gpu_copy(g, GPU_W, GPU_X);
        gpu_square(g, GPU_W, 3);
        gpu_fwd(g, T8, GPU_W);
        for (unsigned j = 1, t = 0; j < D / 2; j += 2) {
            if (t < bj.size() && bj[t] == j) gpu_fwd(g, (int)t++, GPU_D);
            if (j + 2 < D / 2) {
                gpu_fwd(g, TT, GPU_W);
                gpu_mul_t(g, GPU_D, GPU_D, TT);
                gpu_mul_t(g, GPU_W, GPU_W, T8);
            }
            if (j % 64 == 1) gpu_pace(g);
        }
        auto gpow = [&](int dst, const mpz_class& e) {   // dst = x^e (left to right, the products with T[TX])
            if (e == 0) { gpu_set(g, dst, one_s.get_mpz_t()); return; }
            gpu_copy(g, dst, GPU_X);
            unsigned pend = 0;
            for (long t = (long)mpz_sizeinbase(e.get_mpz_t(), 2) - 2; t >= 0; --t) {
                ++pend;
                if (mpz_tstbit(e.get_mpz_t(), t)) {
                    gpu_square(g, dst, pend);
                    pend = 0;
                    gpu_mul_t(g, dst, dst, TX);
                }
            }
            if (pend) gpu_square(g, dst, pend);
        };
        const mpz_class Dz((unsigned long)D);
        gpow(GPU_V0, 2 * Dz * Dz);   // x^(2 D^2) -> T[T2]
        gpu_fwd(g, T2, GPU_V0);
        if (cont) {
            gpu_set(g, GPU_V0, vals[1].get_mpz_t());
            gpu_set(g, GPU_D, vals[2].get_mpz_t());
            gpu_set(g, GPU_W, vals[3].get_mpz_t());
        }
        else {
            const mpz_class kz((unsigned long)kk);
            gpow(GPU_D, kz * kz * Dz * Dz);
            gpow(GPU_W, (2 * kz + 1) * Dz * Dz);
            gpu_set(g, GPU_V0, one_s.get_mpz_t());
        }
        // the primes of the giant steps: a segment [lo, hi] around k D, refilled ahead
        const std::vector<uint32_t> base = small_primes(sqrt_lim(B2 + D));
        std::vector<uint8_t> isp;
        uint64_t seg_lo = 1, seg_hi = 0;
        auto prime_at = [&](uint64_t q) { return isp[q - seg_lo] != 0; };
        std::vector<mpz_class> good = cont ? std::vector<mpz_class>{ vals[1], vals[2], vals[3] } : std::vector<mpz_class>{};
        uint64_t good_k = kk;
        bool good_ok = cont;
        int fails = 0;
        unsigned long long muls = 0;
        const auto t2 = Clk::now();
        auto t_ck = t2, t_live = t2;
        const double f0 = (double)(kk - k_lo) / (double)(k_hi - k_lo + 1);
        double next_line = std::floor(f0 * 10) / 10 + 0.1;
        auto snapshot = [&](std::vector<mpz_class>& v) {
            v.assign(3, mpz_class());
            return read_ok(GPU_V0, v[0]) & read_ok(GPU_D, v[1]) & read_ok(GPU_W, v[2]);
        };
        mpz_class acc;
        for (;;) {
            for (; kk <= k_hi; ++kk) {
                const uint64_t c = kk * D;
                const uint64_t need_lo = c > D / 2 ? c - D / 2 : 0, need_hi = c + D / 2;
                if (need_lo < seg_lo || need_hi > seg_hi) {
                    seg_lo = need_lo;
                    seg_hi = std::max(need_hi, seg_lo + ((uint64_t)1 << 22));
                    prime_segment(seg_lo, seg_hi, base, isp);
                }
                gpu_fwd(g, TG, GPU_D);
                for (int t = 0; t < NB; ++t) {
                    const uint64_t j = bj[t], q1 = c > j ? c - j : 0, q2 = c + j;
                    const bool need = (q1 > B1 && q1 <= B2 && prime_at(q1)) || (q2 > B1 && q2 <= B2 && prime_at(q2));
                    if (!need) continue;
                    gpu_mul_td(g, GPU_V0, GPU_V0, TG, t);
                    ++muls;
                }
                gpu_fwd(g, TS, GPU_W);
                gpu_mul_t(g, GPU_D, GPU_D, TS);
                gpu_mul_t(g, GPU_W, GPU_W, T2);
                gpu_pace(g);
                const double frac = (double)(kk + 1 - k_lo) / (double)(k_hi - k_lo + 1);
                work_to(U1 + (uint64_t)(frac * (double)(U - U1)));
                if (secs_since(t_live) >= 1.0) {
                    t_live = Clk::now();
                    progress("stage 2", frac, secs_since(t2), f0, next_line);
                }
                if (s1_factor(false)) return 1;
                if (secs_since(t_ck) < CK_SECS) continue;
                t_ck = Clk::now();
                std::vector<mpz_class> v;
                if (!snapshot(v)) {
                    if (++fails >= 5) throw std::runtime_error("P-1 stage 2: 5 read-backs in a row with digits out of bounds");
                    out.line("[P-1] WARNING " + key + ": digits out of bounds in stage 2 - back to the last checkpoint");
                    if (!good_ok) throw std::runtime_error("P-1 stage 2: digits out of bounds before the first checkpoint");
                    gpu_set(g, GPU_V0, good[0].get_mpz_t());
                    gpu_set(g, GPU_D, good[1].get_mpz_t());
                    gpu_set(g, GPU_W, good[2].get_mpz_t());
                    kk = good_k - 1;   // (++kk)
                    continue;
                }
                fails = 0;
                good = v;
                good_k = kk + 1;
                good_ok = true;
                save_state(file, make_hdr(2, kk + 1, D, 4), { Y1, v[0], v[1], v[2] });
            }
            if (read_ok(GPU_V0, acc)) break;
            if (++fails >= 5 || !good_ok) throw std::runtime_error("P-1 stage 2: digits out of bounds at the end");
            out.line("[P-1] WARNING " + key + ": digits out of bounds at the end of stage 2 - back to the last checkpoint");
            gpu_set(g, GPU_V0, good[0].get_mpz_t());
            gpu_set(g, GPU_D, good[1].get_mpz_t());
            gpu_set(g, GPU_W, good[2].get_mpz_t());
            kk = good_k;
        }
        const double t_s2 = secs_since(t2);
        slot.release();   // the card is done: its memory and the turn go to the next P-1 during the gcd
        if (verify) {   // the same products with GMP (the plain values)
            std::vector<mpz_class> b(NB);
            for (int t = 0; t < NB; ++t) {
                const mpz_class e((unsigned long)bj[t] * bj[t]);
                mpz_powm(b[t].get_mpz_t(), x1.get_mpz_t(), e.get_mpz_t(), N.get_mpz_t());
            }
            mpz_class ref(1), G;
            std::vector<uint8_t> ip;
            for (uint64_t q = k_lo; q <= k_hi; ++q) {
                const uint64_t c = q * D;
                const uint64_t lo = c > D / 2 ? c - D / 2 : 0;
                prime_segment(lo, c + D / 2, base, ip);
                const mpz_class cz((unsigned long)c), e = cz * cz;
                mpz_powm(G.get_mpz_t(), x1.get_mpz_t(), e.get_mpz_t(), N.get_mpz_t());
                for (int t = 0; t < NB; ++t) {
                    const uint64_t j = bj[t], q1 = c > j ? c - j : 0, q2 = c + j;
                    if (!((q1 > B1 && q1 <= B2 && ip[q1 - lo]) || (q2 > B1 && q2 <= B2 && ip[q2 - lo]))) continue;
                    ref = ref * (G - b[t]) % N;
                }
            }
            if (ref < 0) ref += N;
            out.line(std::string("[P-1 VERIFY] stage 2 (GMP, the same ") + std::to_string(muls) + " products): " +
                     (ref == plain(acc) ? "equal" : "DIFFERENT"));
        }
        if (s1_factor(true)) return 1;
        mpz_class r;
        mpz_gcd(r.get_mpz_t(), acc.get_mpz_t(), N.get_mpz_t());
        if (is_factor(r)) return report_factor(r, 2);
        std::ostringstream s;
        s << "[P-1] " << key << ": no factor (" << bounds << ") in " << fmt_time(elapsed()) << " (stage 1 " << s1_time
          << ", stage 2 " << fmt_time(t_s2) << ", " << muls << " products)";
        out.line(s.str());
    }
    if (B2 <= B1)
        out.line("[P-1] " + key + ": no factor (" + bounds + ") in " + fmt_time(elapsed()));
    char ts[64];
    std::snprintf(ts, sizeof ts, "%.3f", elapsed());
    append_line_txt("pm1_done.txt", key + " P-1 B1=" + std::to_string(B1) + " B2=" + std::to_string(B2) +
                                        " no factor Time : " + ts + " sec.");
    std::remove(file.c_str());
    work_to(U);
    return 0;
}
