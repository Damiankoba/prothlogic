// Copyright (C) Damian Koba.
// SPDX-License-Identifier: GPL-3.0-or-later
//
// ECM before the Proth test on the card (ecm.h). All values live on the card in the scaled form of the engine
// (Y = X*2^n mod N, as pm1.cpp): products keep it (gpu_tcomb: -k Y1 Y2 = (X1 X2) 2^n), so do sums and differences,
// and gcd(Y, N) = gcd(X, N). The sums and differences of the curve formulas are taken on the stored transforms (they
// are linear), the products by gpu_tcomb (a combination of stored transforms, inverse into a slot), and every value
// needed again is transformed into a T buffer (gpu_fwd): the points live in T buffers, the slots are the outputs.
//   xDBL: S = (X+Z)^2, D = (X-Z)^2, T = S - D, W = T a24 + D:   2P = (S D : T W)
//   xADD: U = (X1-Z1)(X2+Z2), V = (X1+Z1)(X2-Z2):   P1 + P2 = (Zd (U+V)^2 : Xd (U-V)^2), (Xd : Zd) = P1 - P2
// Curves (Suyama, sigma = 6, 7, ...): u = sigma^2 - 5, v = 4 sigma, P = (u^3 : v^3), a24 = (A+2)/4 = (v-u)^3 (3u+v) / (16 u^3 v).
// Stage 1: the Montgomery ladder over E (the prime powers <= B1), the difference P normalized to (xb : 1): a bit costs
// 10 combinations + 10 forward transforms. Stage 2 (B1 < q <= B2): babies j Q (odd j < D/2, gcd(j, D) = 1; the chain
// (j)Q = (j-2)Q + 2Q), giants G_m = m D Q (the ladder over m, then G_(m+2) = G_(m+1) + DQ with the difference G_m), a
// product of X_m Z_j - X_j Z_m per pair m D +- j with a prime in (B1, B2]. The gcd of stage 1 (Z of Q) and of stage 2
// (the product) on the CPU while the card goes on.
// Slots: GPU_X = the scratch (stage 1: R0.X at the end of a step), GPU_V0 = R0.Z / the product of stage 2,
// GPU_D, GPU_W = R1 / the outputs of the stage 2 formulas. Checkpoint ecm_k<k>_n<n>.bin every 5 minutes (curve, stage,
// position, values); a read-back with digits out of their bounds sends the curve back to the last checkpoint (5 in a
// row: an error, the card hands the candidate back). LOTR_ECM_VERIFY=1: every curve recomputed with GMP (the same
// formulas: the same projective values) and compared (small n only); LOTR_ECM_CK=s: a checkpoint every s seconds (tests).

#include "ecm.h"
#include "gpu_proth_engine.h"
#include "storage_core.h"
#include <gmpxx.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <future>
#include <mutex>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>
#include <fcntl.h>
#include <unistd.h>

namespace {

uint64_t s_B1 = 0, s_B2 = 0;
unsigned s_curves = 0;
const unsigned SIGMA0 = 6;      // the first sigma: sigma = 6, 7, ... (5 and 5/3 are singular)
// the checkpoint interval: 5 minutes; LOTR_ECM_CK=s (a test of the resume: e.g. 1 s)
double ck_secs() {
    static const double v = [] {
        const char* e = std::getenv("LOTR_ECM_CK");
        const double s = e ? std::atof(e) : 0.0;
        return s > 0 ? s : 300.0;
    }();
    return v;
}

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

// ---- primes (as pm1.cpp)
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
void prime_segment(uint64_t lo, uint64_t hi, const std::vector<uint32_t>& base, std::vector<uint8_t>& isp) {
    isp.assign(hi - lo + 1, 1);
    for (uint64_t x = lo; x <= hi && x < 2; ++x) isp[x - lo] = 0;
    for (uint32_t p : base) {
        const uint64_t pp = (uint64_t)p * p;
        if (pp > hi) break;
        for (uint64_t x = std::max(pp, (lo + p - 1) / p * p); x <= hi; x += p) isp[x - lo] = 0;
    }
}
void stage1_exponent(uint64_t B1, mpz_class& E) {   // the product of the largest power <= B1 of every prime <= B1
    const std::vector<uint32_t> ps = small_primes((uint32_t)B1);
    std::vector<mpz_class> v;
    unsigned __int128 acc = 1;
    for (uint32_t q : ps) {
        uint64_t pe = q;
        while ((unsigned __int128)pe * q <= B1) pe *= q;
        if (acc * pe >> 64) { v.emplace_back((unsigned long)(uint64_t)acc); acc = 1; }
        acc *= pe;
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
std::vector<unsigned> baby_list(unsigned D) {   // odd j < D/2 with gcd(j, D) = 1: half of phi(D)
    std::vector<unsigned> b;
    for (unsigned j = 1; j < D / 2; j += 2)
        if (std::gcd(j, D) == 1) b.push_back(j);
    return b;
}
double pi_est(double x) {
    if (x < 3) return 0;
    const double l = std::log(x);
    return x / l * (1 + 1 / l + 2.51 / (l * l));
}

// D of stage 2: D/2 odd, so the chain of odd multiples ends at (D/2) Q and DQ = 2 (D/2) Q
const unsigned DL[] = { 210, 630, 1050, 1470, 2310 };

// the stored transforms (T buffers); stage 1 uses 0 .. 13, stage 2 all
enum {
    TA24 = 0, TONE = 1, TXB = 2, TTERM = 2,       // a24, the scaled 1, xb (stage 1) / a term of stage 2
    TU = 3, TV = 4, TW1 = 5, TW2 = 6, TS = 7, TD = 8, TW = 9,
    S0X = 10, S0Z = 11, S1X = 12, S1Z = 13,       // stage 1: the ladder R0, R1
    TQ2 = 10,                                     // stage 2: 2Q (10, 11)
    TROLL = 12,                                   // 3 pairs (12 .. 17): the odd multiples outside the table
    TDQ = 18,                                     // DQ (18, 19)
    TG = 20,                                      // 3 pairs (20 .. 25): the giants
    TBABY = 26                                    // the table: X_j, Z_j per baby
};
int tneed(unsigned D) { return TBABY + 2 * (int)baby_list(D).size(); }
const int SCR = GPU_X, ACC = GPU_V0, OX = GPU_D, OZ = GPU_W;

// ---- the curve
struct Curve { mpz_class x0, z0, a, b; };   // P = (x0 : z0), a24 = a / b (exact integers)
Curve suyama(unsigned sigma) {
    const mpz_class s((unsigned long)sigma);
    const mpz_class u = s * s - 5, v = 4 * s, vu = v - u;
    Curve c;
    c.x0 = u * u * u;
    c.z0 = v * v * v;
    c.a = vu * vu * vu * (3 * u + v);
    c.b = 16 * u * u * u * v;
    mpz_class g;
    mpz_gcd(g.get_mpz_t(), c.a.get_mpz_t(), c.b.get_mpz_t());
    if (g > 1) {
        mpz_divexact(c.a.get_mpz_t(), c.a.get_mpz_t(), g.get_mpz_t());
        mpz_divexact(c.b.get_mpz_t(), c.b.get_mpz_t(), g.get_mpz_t());
    }
    return c;
}

// ---- the same formulas with GMP (LOTR_ECM_VERIFY): plain values mod N
struct Pt { mpz_class X, Z; };
struct Ref {
    mpz_class N, a24;
    mpz_class md(const mpz_class& x) const {
        mpz_class r;
        mpz_mod(r.get_mpz_t(), x.get_mpz_t(), N.get_mpz_t());
        return r;
    }
    Pt dbl(const Pt& p) const {
        const mpz_class S = md((p.X + p.Z) * (p.X + p.Z)), D = md((p.X - p.Z) * (p.X - p.Z)), T = md(S - D);
        const mpz_class W = md(T * a24 + D);
        return { md(S * D), md(T * W) };
    }
    Pt add(const Pt& p, const Pt& q, const Pt& d) const {
        const mpz_class U = md((p.X - p.Z) * (q.X + q.Z)), V = md((p.X + p.Z) * (q.X - q.Z));
        return { md(d.Z * md((U + V) * (U + V))), md(d.X * md((U - V) * (U - V))) };
    }
    std::pair<Pt, Pt> ladder(const mpz_class& m, const Pt& P) const {   // (m P, (m+1) P), m >= 1
        Pt R0 = P, R1 = dbl(P);
        for (long b = (long)mpz_sizeinbase(m.get_mpz_t(), 2) - 2; b >= 0; --b) {
            const Pt s = add(R0, R1, P);
            if (mpz_tstbit(m.get_mpz_t(), b)) { R1 = dbl(R1); R0 = s; }
            else { R0 = dbl(R0); R1 = s; }
        }
        return { R0, R1 };
    }
};

// ---- checkpoint: header + values (scaled, < N) as 64-bit words
struct Hdr {
    char magic[8];     // "PLECM1"
    uint64_t k, B1, B2, pos;   // stage 1: pos = the next bit of E (counting down); stage 2: the next giant m
    uint32_t n, curve, stage, nvals;   // stage 0: the curve not started yet
    uint32_t psig, pad;   // psig != 0: the last value is the product of the values whose gcd was still running (an
                          // earlier stage or curve, psig its sigma): its gcd is taken again after a resume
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
    bool ok = std::fread(&h, sizeof h, 1, f) == 1 && std::memcmp(h.magic, "PLECM1", 7) == 0 && h.k == k && h.n == n &&
              h.nvals <= 5;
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

// ecm_done.txt: "<key> ECM B1=<b1> B2=<b2> curves=<c> no factor ..."; done = a line with bounds and curves at least
// these; the curves of a line with the same bounds are not run again (more curves later go on from there)
void done_lines(const std::string& key, uint64_t B1, uint64_t B2, unsigned C, bool& done, unsigned& same) {
    done = false;
    same = 0;
    std::ifstream f("ecm_done.txt");
    std::string line;
    const std::string pre = key + " ECM B1=";
    while (std::getline(f, line)) {
        if (line.compare(0, pre.size(), pre) != 0) continue;
        unsigned long long b1 = 0, b2 = 0;
        unsigned c = 0;
        if (std::sscanf(line.c_str() + pre.size(), "%llu B2=%llu curves=%u", &b1, &b2, &c) != 3) continue;
        if (b1 >= B1 && b2 >= B2 && c >= C) done = true;
        if (b1 == B1 && b2 == B2) same = std::max(same, c);
    }
}

std::mutex& the_turn() {   // one ECM on the card at a time (its table of stage 2 takes the card's memory at 100M)
    static std::mutex m;
    return m;
}

// the work units: stage 1 ~10 squarings a bit; stage 2 ~2.2 a pair (0.83 pairs a prime) + ~6 a giant step (D = 210)
uint64_t units1(uint64_t B1) { return (uint64_t)(1.4427 * (double)B1 * 10.0); }
uint64_t units2(uint64_t B1, uint64_t B2) {
    if (B2 <= B1) return 0;
    return (uint64_t)(2.2 * 0.83 * (pi_est((double)B2) - pi_est((double)B1)) + 6.0 * (double)(B2 - B1) / 210.0);
}

}  // namespace

void ecm_set(uint64_t B1, uint64_t B2, unsigned curves) {
    s_B1 = B1;
    s_B2 = B1 ? (B2 ? std::max(B2, B1) : B1 * 100) : 0;
    s_curves = B1 ? (curves ? curves : 40) : 0;
}
bool ecm_enabled() { return s_B1 != 0; }
uint64_t ecm_b1() { return s_B1; }
uint64_t ecm_b2() { return s_B2; }
unsigned ecm_curves() { return s_curves; }
uint64_t ecm_units() { return s_B1 ? (uint64_t)s_curves * (units1(s_B1) + units2(s_B1, s_B2)) : 0; }
bool ecm_done_before(uint64_t k, unsigned n) {
    if (!s_B1) return false;
    bool done = false;
    unsigned same = 0;
    done_lines(std::to_string(k) + "*2^" + std::to_string(n) + "+1", s_B1, s_B2, s_curves, done, same);
    return done;
}

int ecm_run_gpu(GpuEngine* g, uint64_t k, unsigned n, const mpz_t Nm, const Pm1Out& out) {
    const uint64_t B1 = s_B1, B2 = s_B2;
    const unsigned C = s_curves;
    if (B1 == 0) return 0;
    const std::string key = std::to_string(k) + "*2^" + std::to_string(n) + "+1";
    const std::string bounds = "B1=" + std::to_string(B1) + ", B2=" + std::to_string(B2);
    bool done = false;
    unsigned c_first = 0;
    done_lines(key, B1, B2, C, done, c_first);
    if (done) {
        out.line("[ECM] " + key + ": already done with these bounds and curves (ecm_done.txt) - skipped");
        return 0;
    }
    std::unique_lock<std::mutex> turn(the_turn());
    done_lines(key, B1, B2, C, done, c_first);   // (again: another engine may have done it while this one waited)
    if (done) {
        out.line("[ECM] " + key + ": already done with these bounds and curves (ecm_done.txt) - skipped");
        return 0;
    }
    const std::string file = "ecm_k" + std::to_string(k) + "_n" + std::to_string(n) + ".bin";
    const bool verify = std::getenv("LOTR_ECM_VERIFY") != nullptr;

    // the stored transforms: the table of the largest D that fits (D <= B1 / 2, at least 8 giant steps); freed on
    // every return (also after an error)
    struct TFree {
        GpuEngine* g;
        ~TFree() { try { gpu_tbuf_free(g); } catch (...) {} }
    } tfree{ g };
    const bool st2 = B2 > B1;
    auto d_ok = [&](unsigned d) { return d == 210 || (2 * d <= B1 && (B2 - B1) / d >= 8); };
    int want = st2 ? tneed(210) : S1Z + 1;
    if (st2)
        for (unsigned d : DL)
            if (d_ok(d)) want = std::max(want, tneed(d));
    const int got = gpu_tbuf_alloc(g, want);
    unsigned D = 0;
    if (st2) {
        for (unsigned d : DL)
            if (d_ok(d) && tneed(d) <= got) D = d;
        if (D == 0) throw std::runtime_error("ECM: no card memory for " + std::to_string(tneed(210)) + " stored transforms");
        gpu_tbuf_trim(g, tneed(D));
    }
    else if (got < S1Z + 1) throw std::runtime_error("ECM: no card memory for 14 stored transforms");
    const std::vector<unsigned> bj = st2 ? baby_list(D) : std::vector<unsigned>();
    const int NB = (int)bj.size();
    std::vector<int> bidx(D / 2 + 1, -1);
    for (int t = 0; t < NB; ++t) bidx[bj[t]] = t;
    auto loc = [&](unsigned j) {   // the T pair of j Q in the chain: the table, or one of 3 rolling pairs
        return (j < D / 2 && bidx[j] >= 0) ? TBABY + 2 * bidx[j] : TROLL + 2 * (int)((j >> 1) % 3);
    };

    const mpz_class N(Nm);
    mpz_class one_s;   // the scaled 1 = 2^n mod N
    mpz_setbit(one_s.get_mpz_t(), n);
    one_s %= N;
    auto md = [&](const mpz_class& x) {
        mpz_class r;
        mpz_mod(r.get_mpz_t(), x.get_mpz_t(), N.get_mpz_t());
        return r;
    };
    auto scaled = [&](const mpz_class& v) { mpz_class t = md(v); t <<= n; return md(t); };
    auto plain = [&](const mpz_class& y) { return md(-(y * (unsigned long)k)); };   // X = -k Y mod N
    auto is_factor = [&](const mpz_class& gg) { return gg > 1 && gg < N && mpz_divisible_p(N.get_mpz_t(), gg.get_mpz_t()); };
    auto read_ok = [&](int slot, mpz_class& v) { return gpu_get(g, slot, v.get_mpz_t()); };
    auto setv = [&](int slot, const mpz_class& v) { gpu_set(g, slot, v.get_mpz_t()); };

    // ---- the formulas on the card (in, out: the X of a T pair, its Z = +1; out may be an input)
    auto comb = [&](int dst, int a, int sb, int b, int c, int sd, int d, int se = 0, int e = -1, int f = -1) {
        gpu_tcomb(g, dst, a, sb, b, c, sd, d, se, e, f);
    };
    auto fwd = [&](int tb, int slot) { gpu_fwd(g, tb, slot); };
    auto xdbl = [&](int P, int out_t, int out2 = -1) {   // out = 2P (also out2 when >= 0); the values left in OX, OZ
        comb(SCR, P, +1, P + 1, P, +1, P + 1);
        fwd(TS, SCR);
        comb(SCR, P, -1, P + 1, P, -1, P + 1);
        fwd(TD, SCR);
        comb(SCR, TS, -1, TD, TA24, 0, -1, +1, TD, TONE);   // W = (S - D) a24 + D
        fwd(TW, SCR);
        comb(OX, TS, 0, -1, TD, 0, -1);                     // S D
        comb(OZ, TS, -1, TD, TW, 0, -1);                    // (S - D) W
        fwd(out_t, OX);
        fwd(out_t + 1, OZ);
        if (out2 >= 0) {
            fwd(out2, OX);
            fwd(out2 + 1, OZ);
        }
    };
    auto xadd = [&](int P, int Q, int Dif, int out_t) {   // out = P + Q, Dif = P - Q (out must not be Dif... read first)
        comb(SCR, P, -1, P + 1, Q, +1, Q + 1);
        fwd(TU, SCR);
        comb(SCR, P, +1, P + 1, Q, -1, Q + 1);
        fwd(TV, SCR);
        comb(SCR, TU, +1, TV, TU, +1, TV);
        fwd(TW1, SCR);
        comb(SCR, TU, -1, TV, TU, -1, TV);
        fwd(TW2, SCR);
        comb(OX, TW1, 0, -1, Dif + 1, 0, -1);               // Zd (U+V)^2
        comb(OZ, TW2, 0, -1, Dif, 0, -1);                   // Xd (U-V)^2
        fwd(out_t, OX);
        fwd(out_t + 1, OZ);
    };
    // stage 1, one bit: the ladder R0 (S0X), R1 (S1X); bit 1: R0 = R0 + R1, R1 = 2 R1; bit 0: R1 = R0 + R1, R0 = 2 R0.
    // The difference R1 - R0 = P = (xb : 1): X = (U+V)^2, Z = xb (U-V)^2. Afterwards R0 in GPU_X, GPU_V0, R1 in GPU_D, GPU_W.
    auto lstep = [&](bool bit) {
        const int P = bit ? S1X : S0X, Q = bit ? S0X : S1X;   // P is doubled
        comb(SCR, P, -1, P + 1, Q, +1, Q + 1);
        fwd(TU, SCR);
        comb(SCR, P, +1, P + 1, Q, -1, Q + 1);
        fwd(TV, SCR);
        comb(SCR, P, +1, P + 1, P, +1, P + 1);
        fwd(TS, SCR);
        comb(SCR, P, -1, P + 1, P, -1, P + 1);
        fwd(TD, SCR);
        comb(SCR, TU, -1, TV, TU, -1, TV);
        fwd(TW1, SCR);
        comb(SCR, TS, -1, TD, TA24, 0, -1, +1, TD, TONE);
        fwd(TW, SCR);
        const int AX = bit ? GPU_X : GPU_D, AZ = bit ? GPU_V0 : GPU_W;   // the sum
        const int DX = bit ? GPU_D : GPU_X, DZ = bit ? GPU_W : GPU_V0;   // the double
        comb(AX, TU, +1, TV, TU, +1, TV);
        comb(AZ, TW1, 0, -1, TXB, 0, -1);
        comb(DX, TS, 0, -1, TD, 0, -1);
        comb(DZ, TS, -1, TD, TW, 0, -1);
        fwd(S0X, GPU_X);
        fwd(S0Z, GPU_V0);
        fwd(S1X, GPU_D);
        fwd(S1Z, GPU_W);
    };
    auto read4 = [&](std::vector<mpz_class>& v) {
        v.assign(4, mpz_class());
        return read_ok(GPU_X, v[0]) & read_ok(GPU_V0, v[1]) & read_ok(GPU_D, v[2]) & read_ok(GPU_W, v[3]);
    };
    auto load4 = [&](const std::vector<mpz_class>& v) {
        setv(GPU_X, v[0]);
        setv(GPU_V0, v[1]);
        setv(GPU_D, v[2]);
        setv(GPU_W, v[3]);
        fwd(S0X, GPU_X);
        fwd(S0Z, GPU_V0);
        fwd(S1X, GPU_D);
        fwd(S1Z, GPU_W);
    };

    // ---- time, work, progress
    const auto t_all = Clk::now();
    double prev_secs = 0;
    Hdr st{};
    std::vector<mpz_class> vals;
    bool resumed = load_state(file, k, n, st, vals);
    if (resumed && (st.B1 != B1 || st.B2 != B2)) {
        out.line("[ECM] WARNING " + key + ": checkpoint " + file + " was made with B1=" + std::to_string(st.B1) + ", B2=" +
                 std::to_string(st.B2) + " - starting again with " + bounds);
        resumed = false;
    }
    if (resumed && (st.curve < c_first || st.curve > C)) resumed = false;
    mpz_class pend0;   // the gcd still running when the checkpoint was written (taken again below)
    unsigned pend0_sigma = 0;
    if (resumed && st.psig && !vals.empty()) {
        pend0 = vals.back();
        vals.pop_back();
        pend0_sigma = st.psig;
    }
    if (resumed) prev_secs = st.secs;
    auto elapsed = [&] { return prev_secs + secs_since(t_all); };
    const unsigned c0 = resumed ? st.curve : c_first;
    const uint64_t U1 = units1(B1), U2 = units2(B1, B2), UC = U1 + U2, U = (uint64_t)(C - c0) * UC;
    uint64_t reported = 0;
    auto work_to = [&](uint64_t upto) {
        upto = std::min(upto, U);
        if (out.work && upto > reported) {
            out.work(upto - reported);
            reported = upto;
        }
    };
    const double f_start = 0.0;   // (the rate counts the work of this run)
    double next_line = 0.1;
    const auto t_run = Clk::now();
    auto progress = [&](unsigned c, const std::string& what, double frac_all) {
        const double el = secs_since(t_run);
        const double rate = (frac_all > f_start && el > 0) ? (frac_all - f_start) / el : 0;
        const std::string eta = rate > 0 ? fmt_time((1.0 - frac_all) / rate) : "?";
        const std::string s = "curve " + std::to_string(c + 1) + "/" + std::to_string(C) + " " + what;
        if (out.live) out.live("ECM " + s + " | " + fmt_pct(frac_all) + " | ETA " + eta);
        else if (frac_all >= next_line) {
            out.line("[ECM] " + key + " " + s + " | " + fmt_pct(frac_all) + " | ETA " + eta);
            while (next_line <= frac_all) next_line += 0.1;
        }
    };
    auto report_factor = [&](const mpz_class& f, unsigned sigma, int stage) {
        const std::string fs = f.get_str();
        char ts[64];
        std::snprintf(ts, sizeof ts, "%.3f", elapsed());
        const std::string how = "(ECM curve sigma=" + std::to_string(sigma) + ", " +
                                (stage > 0 ? "stage " + std::to_string(stage) : std::string("before a resume")) + ", " + bounds + ")";
        append_line_txt("composite.txt", key + " is not prime. ECM factor: " + fs + " " + how + " Time : " + ts + " sec.");
        out.line("[!] FACTOR FOUND: " + key + " is divisible by " + fs + " " + how + " Time : " + ts + " sec.");
        std::remove(file.c_str());
        work_to(U);
        return 1;
    };
    // the gcds on the CPU (stage 1: Z of Q, stage 2: the product), polled while the card goes on
    struct Pend { std::future<mpz_class> f; mpz_class v; unsigned sigma; int stage; };
    std::vector<Pend> pend;
    auto gcd_async = [&](const mpz_class& v, unsigned sigma, int stage) {
        pend.push_back({ std::async(std::launch::async, [N, v] {
                             mpz_class r;
                             mpz_gcd(r.get_mpz_t(), v.get_mpz_t(), N.get_mpz_t());
                             return r;
                         }), v, sigma, stage });
    };
    // a checkpoint: the values, then the product of the values whose gcd is still running (Hdr::psig)
    auto ck_save = [&](unsigned curve, uint32_t stage, uint64_t pos, std::vector<mpz_class> v) {
        Hdr h{};
        std::memcpy(h.magic, "PLECM1", 7);
        h.k = k; h.n = n; h.B1 = B1; h.B2 = B2; h.pos = pos; h.curve = curve; h.stage = stage;
        if (!pend.empty()) {
            mpz_class p(1);
            for (const Pend& q : pend) p = md(p * q.v);
            v.push_back(p);
            h.psig = pend.front().sigma;
        }
        h.nvals = (uint32_t)v.size();
        h.secs = elapsed();
        save_state(file, h, v);
    };
    if (pend0_sigma) gcd_async(pend0, pend0_sigma, 0);
    auto poll = [&](bool wait) -> int {   // 1: a factor (reported)
        for (size_t i = 0; i < pend.size();) {
            if (!wait && pend[i].f.wait_for(std::chrono::seconds(0)) != std::future_status::ready) { ++i; continue; }
            const mpz_class r = pend[i].f.get();
            const unsigned s = pend[i].sigma;
            const int sg = pend[i].stage;
            pend.erase(pend.begin() + (long)i);
            if (is_factor(r)) return report_factor(r, s, sg);
            if (r == N) out.line("[ECM] " + key + ": curve sigma=" + std::to_string(s) + " stage " + std::to_string(sg) +
                                 ": gcd = N (all factors at once, none reported)");
        }
        return 0;
    };

    mpz_class E;
    stage1_exponent(B1, E);
    const long nb = (long)mpz_sizeinbase(E.get_mpz_t(), 2);
    const uint64_t m_lo = st2 ? std::max<uint64_t>(2, B1 / D) : 0, m_hi = st2 ? (B2 + D / 2) / D : 0;
    const std::vector<uint32_t> base = st2 ? small_primes(sqrt_lim(B2 + D)) : std::vector<uint32_t>();
    {
        std::ostringstream s;
        s << "[ECM] " << key << ": " << bounds << ", curves " << c0 + 1 << ".." << C << " (sigma " << SIGMA0 + c0 << ".."
          << SIGMA0 + C - 1 << ") | stage 1: " << nb << " bits";
        if (st2) {
            s << " | stage 2: D=" << D << ", " << NB << " babies, " << (m_hi - m_lo + 1) << " giant steps, " << tneed(D)
              << " stored transforms (" << std::fixed;
            s.precision(1);
            s << (double)gpu_tbuf_bytes(g) * tneed(D) / 1e9 << " GB)";
        }
        if (resumed) s << ", resumed (curve " << st.curve + 1 << ", stage " << st.stage << ")";
        out.line(s.str());
    }

    for (unsigned c = c0; c < C; ++c) {
        const unsigned sigma = SIGMA0 + c;
        const Curve cv = suyama(sigma);
        const auto t_c = Clk::now();
        const uint64_t W0 = (uint64_t)(c - c0) * UC;   // the work before this curve
        {   // a constant sharing a factor with N (a tiny N only): the factor, or the curve is skipped
            mpz_class gk;
            const mpz_class chk = md(cv.z0 * cv.b * (cv.a - cv.b));
            mpz_gcd(gk.get_mpz_t(), chk.get_mpz_t(), N.get_mpz_t());
            if (gk != 1) {
                if (is_factor(gk)) return report_factor(gk, sigma, 0);
                out.line("[ECM] " + key + ": curve sigma=" + std::to_string(sigma) + " singular mod N - skipped");
                continue;
            }
        }
        mpz_class zi, bi;
        mpz_invert(zi.get_mpz_t(), md(cv.z0).get_mpz_t(), N.get_mpz_t());
        mpz_invert(bi.get_mpz_t(), md(cv.b).get_mpz_t(), N.get_mpz_t());
        const mpz_class xb = md(cv.x0 * zi), a24 = md(cv.a * bi);
        Ref ref{ N, a24 };
        setv(SCR, scaled(a24));
        fwd(TA24, SCR);
        setv(SCR, one_s);
        fwd(TONE, SCR);
        const bool here = resumed && st.curve == c;
        const bool s1_done = here && st.stage == 2;

        // ================= stage 1: Q = E P
        mpz_class QX, QZ;   // scaled
        double t_s1 = 0;
        if (s1_done) {
            QX = vals[0];
            QZ = vals[1];
        }
        else {
            setv(SCR, scaled(xb));
            fwd(TXB, SCR);
            std::vector<mpz_class> good;
            long i = nb - 2;
            const long sp = (long)(int64_t)st.pos;   // (-1: all bits done)
            if (here && st.stage == 1 && sp >= -1 && sp < nb - 1 && vals.size() == 4) {
                i = sp;
                good = vals;
            }
            else {   // R0 = P = (x0 : z0), R1 = 2P = (b S D : T (b D + a T)) (exact integers)
                const mpz_class S0 = (cv.x0 + cv.z0) * (cv.x0 + cv.z0), D0 = (cv.x0 - cv.z0) * (cv.x0 - cv.z0), T0 = S0 - D0;
                good = { scaled(cv.x0), scaled(cv.z0), scaled(cv.b * S0 * D0), scaled(T0 * (cv.b * D0 + cv.a * T0)) };
            }
            load4(good);
            long good_i = i;
            int fails = 0;
            const auto t1 = Clk::now();
            auto t_ck = t1, t_live = t1;
            for (;;) {
                for (; i >= 0; --i) {
                    lstep(mpz_tstbit(E.get_mpz_t(), i) != 0);
                    if (i & 7) continue;
                    gpu_pace(g);
                    const double fr = (double)(nb - 1 - i) / (double)(nb - 1);
                    work_to(W0 + (uint64_t)(fr * (double)U1));
                    if (secs_since(t_live) >= 1.0) {
                        t_live = Clk::now();
                        progress(c, "stage 1", (double)(W0 + fr * U1) / (double)U);
                    }
                    if (poll(false)) return 1;
                    if (secs_since(t_ck) < ck_secs()) continue;
                    t_ck = Clk::now();
                    std::vector<mpz_class> v;
                    if (!read4(v)) {
                        if (++fails >= 5) throw std::runtime_error("ECM stage 1: 5 read-backs in a row with digits out of bounds");
                        out.line("[ECM] WARNING " + key + ": digits out of bounds in stage 1 - back to the last checkpoint");
                        load4(good);
                        i = good_i + 1;   // (--i)
                        continue;
                    }
                    fails = 0;
                    good = v;
                    good_i = i - 1;
                    ck_save(c, 1, (uint64_t)(int64_t)(i - 1), v);
                }
                if (read_ok(GPU_X, QX) & read_ok(GPU_V0, QZ)) break;
                if (++fails >= 5) throw std::runtime_error("ECM stage 1: 5 read-backs in a row with digits out of bounds");
                out.line("[ECM] WARNING " + key + ": digits out of bounds at the end of stage 1 - back to the last checkpoint");
                load4(good);
                i = good_i;
            }
            t_s1 = secs_since(t1);
            if (verify) {
                Pt R0{ md(cv.x0), md(cv.z0) };
                const mpz_class S0 = (cv.x0 + cv.z0) * (cv.x0 + cv.z0), D0 = (cv.x0 - cv.z0) * (cv.x0 - cv.z0), T0 = S0 - D0;
                Pt R1{ md(cv.b * S0 * D0), md(T0 * (cv.b * D0 + cv.a * T0)) };
                const Pt P{ xb, mpz_class(1) };
                for (long b = nb - 2; b >= 0; --b) {
                    const Pt s = ref.add(R0, R1, P);
                    if (mpz_tstbit(E.get_mpz_t(), b)) { R1 = ref.dbl(R1); R0 = s; }
                    else { R0 = ref.dbl(R0); R1 = s; }
                }
                out.line(std::string("[ECM VERIFY] curve sigma=") + std::to_string(sigma) + " stage 1 (GMP, the same ladder): " +
                         (plain(QX) == R0.X && plain(QZ) == R0.Z ? "equal" : "DIFFERENT"));
            }
        }
        work_to(W0 + U1);
        if (!s1_done) {
            gcd_async(QZ, sigma, 1);
            ck_save(c, 2, m_lo, { QX, QZ, one_s });
        }
        else gcd_async(QZ, sigma, 1);   // (again: the gcd of a stage 1 before the resume may not have finished)

        // ================= stage 2: B1 < q <= B2
        unsigned long long muls = 0;
        double t_s2 = 0;
        if (st2) {
            const auto t2 = Clk::now();
            // the babies j Q (the chain of odd multiples up to D/2), 2Q, DQ
            setv(OX, QX);
            setv(OZ, QZ);
            const int L1 = loc(1);
            fwd(L1, OX);
            fwd(L1 + 1, OZ);
            xdbl(L1, TQ2);
            for (unsigned j = 3; j <= D / 2; j += 2) {
                if (j == 3) xadd(TQ2, L1, L1, loc(3));
                else xadd(loc(j - 2), TQ2, loc(j - 4), loc(j));
                if (j % 32 == 1) gpu_pace(g);
            }
            int gA = TG, gB = TG + 2, gC = TG + 4;   // G_m, G_(m+1), a spare
            xdbl(loc(D / 2), TDQ, gA);
            mpz_class DQX, DQZ;
            if (!(read_ok(OX, DQX) & read_ok(OZ, DQZ)))
                throw std::runtime_error("ECM stage 2: digits out of bounds in DQ");
            // G_m, G_(m+1) by the ladder over m on DQ (gA must hold DQ: the start and after an error)
            auto giants_at = [&](uint64_t m) {
                setv(OX, DQX);
                setv(OZ, DQZ);
                fwd(gA, OX);
                fwd(gA + 1, OZ);
                xdbl(gA, gB);
                for (int b = 62 - __builtin_clzll(m); b >= 0; --b) {   // (the bits below the top one)
                    xadd(gA, gB, TDQ, gC);
                    if ((m >> b) & 1) { xdbl(gB, gB); std::swap(gA, gC); }
                    else { xdbl(gA, gA); std::swap(gB, gC); }
                }
            };
            uint64_t m = m_lo;
            mpz_class acc0 = one_s;
            if (s1_done && st.pos >= m_lo && st.pos <= m_hi + 1 && vals.size() == 3) {
                m = st.pos;
                acc0 = vals[2];
            }
            setv(ACC, acc0);
            if (m <= m_hi) giants_at(m);
            mpz_class good = acc0;
            uint64_t good_m = m;
            int fails = 0;
            uint64_t seg_lo = 1, seg_hi = 0;
            std::vector<uint8_t> isp;
            auto prime_at = [&](uint64_t q) { return isp[q - seg_lo] != 0; };
            auto t_ck = t2, t_live = t2;
            mpz_class acc;
            for (;;) {
                while (m <= m_hi) {
                    const uint64_t cc = m * D;
                    const uint64_t need_lo = cc - D / 2, need_hi = cc + D / 2;
                    if (need_lo < seg_lo || need_hi > seg_hi) {
                        seg_lo = need_lo;
                        seg_hi = std::max(need_hi, seg_lo + ((uint64_t)1 << 22));
                        prime_segment(seg_lo, seg_hi, base, isp);
                    }
                    for (int t = 0; t < NB; ++t) {
                        const uint64_t j = bj[t], q1 = cc - j, q2 = cc + j;
                        if (!((q1 > B1 && q1 <= B2 && prime_at(q1)) || (q2 > B1 && q2 <= B2 && prime_at(q2)))) continue;
                        const int Bt = TBABY + 2 * t;
                        comb(SCR, gA, 0, -1, Bt + 1, 0, -1, -1, Bt, gA + 1);   // X_m Z_j - X_j Z_m
                        fwd(TTERM, SCR);
                        gpu_mul_t(g, ACC, ACC, TTERM);
                        ++muls;
                    }
                    if (m < m_hi) {   // G_(m+2) = G_(m+1) + DQ, the difference G_m
                        xadd(gB, TDQ, gA, gC);
                        const int o = gA;
                        gA = gB;
                        gB = gC;
                        gC = o;
                    }
                    ++m;
                    gpu_pace(g);
                    const double fr = (double)(m - m_lo) / (double)(m_hi - m_lo + 1);
                    work_to(W0 + U1 + (uint64_t)(fr * (double)U2));
                    if (secs_since(t_live) >= 1.0) {
                        t_live = Clk::now();
                        progress(c, "stage 2", (double)(W0 + U1 + fr * U2) / (double)U);
                    }
                    if (poll(false)) return 1;
                    if (secs_since(t_ck) < ck_secs()) continue;
                    t_ck = Clk::now();
                    mpz_class v;
                    if (!read_ok(ACC, v)) {
                        if (++fails >= 5) throw std::runtime_error("ECM stage 2: 5 read-backs in a row with digits out of bounds");
                        out.line("[ECM] WARNING " + key + ": digits out of bounds in stage 2 - back to the last checkpoint");
                        m = good_m;
                        setv(ACC, good);
                        if (m <= m_hi) giants_at(m);
                        continue;
                    }
                    fails = 0;
                    good = v;
                    good_m = m;
                    ck_save(c, 2, m, { QX, QZ, v });
                }
                if (read_ok(ACC, acc)) break;
                if (++fails >= 5) throw std::runtime_error("ECM stage 2: digits out of bounds at the end");
                out.line("[ECM] WARNING " + key + ": digits out of bounds at the end of stage 2 - back to the last checkpoint");
                m = good_m;
                setv(ACC, good);
                if (m <= m_hi) giants_at(m);
            }
            t_s2 = secs_since(t2);
            if (verify) {   // the same chain, giants and products with GMP (plain values)
                const Pt Q{ plain(QX), plain(QZ) };
                std::vector<Pt> pt(D / 2 + 1);
                pt[1] = Q;
                const Pt Q2 = ref.dbl(Q);
                for (unsigned j = 3; j <= D / 2; j += 2) pt[j] = j == 3 ? ref.add(Q2, Q, Q) : ref.add(pt[j - 2], Q2, pt[j - 4]);
                const Pt DQ = ref.dbl(pt[D / 2]);
                const bool dq_eq = plain(DQX) == DQ.X && plain(DQZ) == DQ.Z;
                auto G = ref.ladder(mpz_class((unsigned long)m_lo), DQ);
                mpz_class r(1);
                std::vector<uint8_t> ip;
                for (uint64_t mm = m_lo; mm <= m_hi; ++mm) {
                    const uint64_t cc = mm * D;
                    prime_segment(cc - D / 2, cc + D / 2, base, ip);
                    for (int t = 0; t < NB; ++t) {
                        const uint64_t j = bj[t], q1 = cc - j, q2 = cc + j, lo = cc - D / 2;
                        if (!((q1 > B1 && q1 <= B2 && ip[q1 - lo]) || (q2 > B1 && q2 <= B2 && ip[q2 - lo]))) continue;
                        r = ref.md(r * ref.md(G.first.X * pt[bj[t]].Z - pt[bj[t]].X * G.first.Z));
                    }
                    const Pt nx = ref.add(G.second, DQ, G.first);
                    G = { G.second, nx };
                }
                out.line(std::string("[ECM VERIFY] curve sigma=") + std::to_string(sigma) + " stage 2 (GMP, DQ " +
                         (dq_eq ? "equal" : "DIFFERENT") + ", the same " + std::to_string(muls) + " products): " +
                         (plain(acc) == r ? "equal" : "DIFFERENT"));
            }
            gcd_async(acc, sigma, 2);
        }
        work_to(W0 + UC);
        {
            std::ostringstream s;
            s << "[ECM] " << key << ": curve " << c + 1 << "/" << C << " (sigma=" << sigma << ") in " << fmt_time(secs_since(t_c))
              << " (stage 1 " << (s1_done ? std::string("before") : fmt_time(t_s1));
            if (st2) s << ", stage 2 " << fmt_time(t_s2) << ", " << muls << " products";
            s << ")";
            out.line(s.str());
        }
        if (poll(false)) return 1;
        ck_save(c + 1, 0, 0, {});
        resumed = false;
    }
    if (poll(true)) return 1;
    char ts[64];
    std::snprintf(ts, sizeof ts, "%.3f", elapsed());
    out.line("[ECM] " + key + ": no factor (" + bounds + ", " + std::to_string(C) + " curves) in " + fmt_time(elapsed()));
    append_line_txt("ecm_done.txt", key + " ECM B1=" + std::to_string(B1) + " B2=" + std::to_string(B2) + " curves=" +
                                        std::to_string(C) + " no factor Time : " + ts + " sec.");
    std::remove(file.c_str());
    work_to(U);
    return 0;
}
