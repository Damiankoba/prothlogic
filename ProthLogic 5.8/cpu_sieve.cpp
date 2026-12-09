// Copyright (C) Damian Koba.
// SPDX-License-Identifier: GPL-3.0-or-later

// Sieve of a list of k*2^n+1 on the CPU (cores idle while the card tests). Every odd m in [pstart, pmax) with no
// factor below 2^20 is checked; such a composite m that divides a candidate removes it just as well as a prime.
//   k*2^n+1 == 0 (mod m)  <=>  k == -2^-n (mod m)  <=>  k == m - (2^-n mod m)   (k < m)
// 2^-n0 mod m by binary powering in Montgomery form (square, and halve for a 1 bit), the next N by halving.
// LANES moduli side by side: the multiplications of different m are independent.

#include "cpu_sieve.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace {

typedef unsigned __int128 u128;

constexpr uint32_t SMALL_LIM = 1u << 20;          // an m with a factor below this is sieved out
constexpr uint32_t SEG = 1u << 18;                // odd numbers per segment (a byte each: 256 KB, fits L2)
constexpr uint64_t CHUNK = 1ull << 31;            // numbers per unit of work (~2.1e9, ~10 s of a thread at 1e16)
constexpr uint32_t PAT = 3u * 5 * 7 * 11 * 13;    // pre-sieve pattern period (in odd indices)
constexpr int FIRST_SIEVED = 5;                   // small_primes[5] = 17: the first prime not in the pattern
constexpr int LANES = 4;
constexpr double CK_SECS = 300.0;

inline uint64_t neg_inv(uint64_t m) {             // -m^-1 mod 2^64
    uint64_t x = m;                               // m*m == 1 (mod 8)
    for (int i = 0; i < 5; ++i) x *= 2 - m * x;
    return 0 - x;
}
// REDC of a*b, a, b < m < 2^63: hi(ab) + hi(qm) + carry < 2m
inline uint64_t mmul(uint64_t a, uint64_t b, uint64_t m, uint64_t mi) {
    const u128 t = (u128)a * b;
    const uint64_t lo = (uint64_t)t, q = lo * mi;
    const uint64_t u = (uint64_t)(t >> 64) + (uint64_t)(((u128)q * m) >> 64) + (lo != 0);
    return u >= m ? u - m : u;
}
inline uint64_t half(uint64_t x, uint64_t m) { return (x + ((0 - (x & 1)) & m)) >> 1; }
inline uint64_t r_mod(uint64_t m) {               // 2^64 mod m
    const int L = 64 - __builtin_clzll(m);        // 2^(L-1) <= m < 2^L, L <= 63
    uint64_t x = (1ull << L) - m;
    for (int i = L; i < 64; ++i) {
        x <<= 1;
        if (x >= m) x -= m;
    }
    return x;
}

struct List {
    std::vector<unsigned> ns;                     // distinct N, ascending
    std::vector<std::vector<uint64_t>> ks;        // per N: k ascending
    std::vector<std::vector<uint32_t>> idx;       // per N: the index of the pair
    uint64_t kmax = 0;
};

struct Shared {
    const List* L = nullptr;
    std::vector<uint8_t> pat;                     // PAT + SEG bytes: 1 = no factor 3..13
    std::vector<uint32_t> primes;                 // 3 .. SMALL_LIM
    std::unique_ptr<std::atomic<uint8_t>[]> active;
    size_t npairs = 0;
    std::mutex mu;
    std::vector<std::pair<uint32_t, uint64_t>> found;   // (pair, m)
    const std::vector<std::pair<uint64_t, unsigned>>* pairs = nullptr;
    int prof = 0;
    std::atomic<uint64_t> ncand{0};
};

void report(Shared& S, uint32_t pi, uint64_t m) {
    std::lock_guard<std::mutex> g(S.mu);
    S.found.emplace_back(pi, m);
    const auto& p = (*S.pairs)[pi];
    // over the progress line (\r, padded), so the factors form a plain list without empty lines
    char line[160];
    std::snprintf(line, sizeof line, "[CPU SIEVE] %llu*2^%u+1 has the factor %llu", (unsigned long long)p.first, p.second,
                  (unsigned long long)m);
    std::printf("\r%-90s\n", line);
    std::fflush(stdout);
}

void lookup(Shared& S, size_t j, uint64_t r, uint64_t m) {
    const auto& ks = S.L->ks[j];
    const auto it = std::lower_bound(ks.begin(), ks.end(), r);
    if (it == ks.end() || *it != r) return;
    const uint32_t pi = S.L->idx[j][it - ks.begin()];
    if (S.active[pi].exchange(0) == 1) report(S, pi, m);
}

void check_lanes(Shared& S, const uint64_t* mm) {
    const List& L = *S.L;
    const unsigned n0 = L.ns[0];
    uint64_t m[LANES], mi[LANES], x[LANES];
    for (int l = 0; l < LANES; ++l) {
        m[l] = mm[l];
        mi[l] = neg_inv(m[l]);
        x[l] = r_mod(m[l]);                       // 1 in Montgomery form
    }
    for (int b = 31 - __builtin_clz(n0); b >= 0; --b) {
        for (int l = 0; l < LANES; ++l) x[l] = mmul(x[l], x[l], m[l], mi[l]);
        if ((n0 >> b) & 1)
            for (int l = 0; l < LANES; ++l) x[l] = half(x[l], m[l]);
    }
    for (int l = 0; l < LANES; ++l) {
        uint64_t h = mmul(x[l], 1, m[l], mi[l]);  // 2^-n0 mod m
        unsigned n = n0;
        for (size_t j = 0; j < L.ns.size(); ++j) {
            for (; n < L.ns[j]; ++n) h = half(h, m[l]);
            const uint64_t r = m[l] - h;          // -2^-n mod m (h != 0: m odd)
            if (r <= L.kmax) lookup(S, j, r, m[l]);
        }
    }
}

// The odd numbers of [a, b) (a odd)
void sieve_range(Shared& S, uint64_t a, uint64_t b, std::vector<uint8_t>& buf, std::vector<uint32_t>& off,
                 std::vector<uint64_t>& cand) {
    const size_t np = S.primes.size();
    for (size_t i = FIRST_SIEVED; i < np; ++i) {
        const uint64_t q = S.primes[i];
        const uint64_t r = a % q;
        uint64_t x = a + (r ? q - r : 0);
        if ((x & 1) == 0) x += q;
        off[i] = (uint32_t)((x - a) >> 1);
    }
    for (uint64_t lo = a; lo < b; lo += 2ull * SEG) {
        const uint32_t cnt = (uint32_t)std::min<uint64_t>(SEG, (b - lo + 1) >> 1);
        std::memcpy(buf.data(), S.pat.data() + ((lo - 1) >> 1) % PAT, cnt);
        for (size_t i = FIRST_SIEVED; i < np; ++i) {
            const uint32_t q = S.primes[i];
            uint32_t k = off[i];
            for (; k < cnt; k += q) buf[k] = 0;
            off[i] = k - cnt;
        }
        cand.clear();
        const uint8_t* p = buf.data();
        uint32_t i = 0;
        for (; i + 8 <= cnt; i += 8) {
            uint64_t w;
            std::memcpy(&w, p + i, 8);
            if (!w) continue;
            for (uint32_t t = 0; t < 8; ++t)
                if (p[i + t]) cand.push_back(lo + 2ull * (i + t));
        }
        for (; i < cnt; ++i)
            if (p[i]) cand.push_back(lo + 2ull * i);
        if (S.prof == 1) {                        // LOTR_CPUSIEVE_PROF=1: the sieve alone (timing)
            S.ncand += cand.size();
            continue;
        }
        size_t c = 0;
        for (; c + LANES <= cand.size(); c += LANES) check_lanes(S, cand.data() + c);
        if (c < cand.size()) {
            uint64_t t[LANES];
            for (int l = 0; l < LANES; ++l) t[l] = cand[std::min(c + l, cand.size() - 1)];
            check_lanes(S, t);
        }
    }
}

// Independent check for tests (LOTR_CPUSIEVE_REF=1): primes only (plain sieve of Eratosthenes), every N by its own
// power of (p+1)/2 with % reduction
std::vector<uint8_t> ref_sieve(const List& L, size_t npairs, uint64_t pstart, uint64_t pmax, int threads) {
    const uint64_t root = (uint64_t)std::sqrt((double)pmax) + 2;
    std::vector<uint8_t> isp(root + 1, 1);
    std::vector<uint64_t> sp;
    for (uint64_t i = 2; i <= root; ++i) {
        if (!isp[i]) continue;
        sp.push_back(i);
        for (uint64_t j = i * i; j <= root; j += i) isp[j] = 0;
    }
    std::vector<uint8_t> removed(npairs, 0);
    std::mutex mu;
    std::atomic<uint64_t> next{pstart};
    const uint64_t W = 1000000;
    auto work = [&]() {
        setpriority(PRIO_PROCESS, (id_t)syscall(SYS_gettid), 19);
        std::vector<uint8_t> seg(W);
        for (;;) {
            const uint64_t lo = next.fetch_add(W);
            if (lo >= pmax) return;
            const uint64_t hi = std::min(pmax, lo + W);
            std::fill(seg.begin(), seg.end(), 1);
            for (uint64_t q : sp) {
                if (q * q >= hi) break;
                uint64_t s = std::max(q * q, (lo + q - 1) / q * q);
                for (; s < hi; s += q) seg[s - lo] = 0;
            }
            for (uint64_t p = std::max<uint64_t>(lo, 3); p < hi; ++p) {
                if (!seg[p - lo] || (p & 1) == 0) continue;
                const uint64_t inv2 = (p + 1) / 2;
                for (size_t j = 0; j < L.ns.size(); ++j) {
                    uint64_t r = 1, base = inv2, e = L.ns[j];
                    while (e) {
                        if (e & 1) r = (uint64_t)((u128)r * base % p);
                        base = (uint64_t)((u128)base * base % p);
                        e >>= 1;
                    }
                    const uint64_t kk = p - r;
                    if (kk > L.kmax) continue;
                    const auto& ks = L.ks[j];
                    const auto it = std::lower_bound(ks.begin(), ks.end(), kk);
                    if (it != ks.end() && *it == kk) {
                        std::lock_guard<std::mutex> g(mu);
                        removed[L.idx[j][it - ks.begin()]] = 1;
                    }
                }
            }
        }
    };
    std::vector<std::thread> th;
    for (int t = 0; t < threads; ++t) th.emplace_back(work);
    for (auto& t : th) t.join();
    return removed;
}

uint64_t fingerprint(const std::vector<std::pair<uint64_t, unsigned>>& pairs) {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](uint64_t v) {
        for (int i = 0; i < 8; ++i) {
            h ^= (v >> (8 * i)) & 0xFF;
            h *= 1099511628211ull;
        }
    };
    for (const auto& p : pairs) {
        mix(p.first);
        mix(p.second);
    }
    return h;
}

std::string fmt_time(double s) {
    char b[64];
    const long t = (long)s;
    if (t >= 86400) std::snprintf(b, sizeof b, "%ldd %02ldh", t / 86400, t % 86400 / 3600);
    else if (t >= 3600) std::snprintf(b, sizeof b, "%ldh %02ldm", t / 3600, t % 3600 / 60);
    else std::snprintf(b, sizeof b, "%ldm %02lds", t / 60, t % 60);
    return b;
}

}  // namespace

std::vector<std::pair<uint64_t, unsigned>> execute_cpu_multi_sieve(
    const std::vector<std::pair<uint64_t, unsigned>>& pairs, uint64_t pstart, uint64_t pmax, int threads, bool* ok)
{
    *ok = false;
    if (pairs.empty()) {
        *ok = true;
        return {};
    }
    List L;
    for (const auto& p : pairs) {
        L.ns.push_back(p.second);
        L.kmax = std::max(L.kmax, p.first);
    }
    std::sort(L.ns.begin(), L.ns.end());
    L.ns.erase(std::unique(L.ns.begin(), L.ns.end()), L.ns.end());
    if (L.ns.back() - L.ns.front() > CPU_SIEVE_MAX_SPAN) {
        std::cerr << "[ERROR] --sieve-cpu: N from " << L.ns.front() << " to " << L.ns.back() << " - the CPU sieve is for "
                  << "lists with N close together (span at most " << CPU_SIEVE_MAX_SPAN << "); use the GPU sieve\n";
        return pairs;
    }
    const uint64_t pmin = std::max<uint64_t>(SMALL_LIM, L.kmax + 1);
    if (pstart < pmin || pmax <= pstart || pmax >= (1ull << 62)) {
        std::cerr << "[ERROR] --sieve-cpu: needs " << pmin << " <= --pstart < --pmax < 2^62 (the small primes: the GPU "
                  << "sieve or the list's own depth)\n";
        return pairs;
    }
    L.ks.resize(L.ns.size());
    L.idx.resize(L.ns.size());
    {
        std::vector<std::pair<uint64_t, uint32_t>> tmp;
        for (size_t j = 0; j < L.ns.size(); ++j) {
            tmp.clear();
            for (uint32_t i = 0; i < pairs.size(); ++i)
                if (pairs[i].second == L.ns[j]) tmp.emplace_back(pairs[i].first, i);
            std::sort(tmp.begin(), tmp.end());
            for (const auto& t : tmp) {
                L.ks[j].push_back(t.first);
                L.idx[j].push_back(t.second);
            }
        }
    }

    Shared S;
    S.L = &L;
    S.pairs = &pairs;
    S.npairs = pairs.size();
    if (const char* e = std::getenv("LOTR_CPUSIEVE_PROF")) S.prof = std::atoi(e);
    S.active.reset(new std::atomic<uint8_t>[S.npairs]);
    for (size_t i = 0; i < S.npairs; ++i) S.active[i] = 1;
    {
        std::vector<uint8_t> isp(SMALL_LIM, 1);
        for (uint32_t i = 2; i < SMALL_LIM; ++i) {
            if (!isp[i]) continue;
            if (i > 2) S.primes.push_back(i);
            for (uint64_t j = (uint64_t)i * i; j < SMALL_LIM; j += i) isp[j] = 0;
        }
        S.pat.resize(PAT + SEG);
        for (uint32_t t = 0; t < PAT + SEG; ++t) {
            const uint32_t x = 2 * t + 1;
            S.pat[t] = (x % 3 && x % 5 && x % 7 && x % 11 && x % 13) ? 1 : 0;
        }
    }

    // units of work: CHUNK numbers from pstart (even start); a checkpoint keeps the done prefix and the factors found
    const uint64_t base = pstart & ~1ull;
    const uint64_t nchunks = (pmax - base + CHUNK - 1) / CHUNK;
    char ckname[64];
    std::snprintf(ckname, sizeof ckname, "cpusieve_%016llx.ck", (unsigned long long)fingerprint(pairs));
    uint64_t start_chunk = 0;
    {
        std::ifstream in(ckname);
        std::string tag;
        unsigned long long cps = 0, cpm = 0, cch = 0, done = 0;
        if (in >> tag >> cps >> cpm >> cch >> done) {
            if (tag == "PLCPUSIEVE1" && cps == pstart && cpm == pmax && cch == CHUNK && done <= nchunks) {
                start_chunk = done;
                unsigned long long pi, m;
                while (in >> tag >> pi >> m)
                    if (tag == "F" && pi < S.npairs && S.active[pi].exchange(0) == 1) S.found.emplace_back((uint32_t)pi, m);
                std::cout << "[CPU SIEVE] Resumed from " << ckname << ": P = " << std::min<uint64_t>(pmax, base + done * CHUNK)
                          << ", " << S.found.size() << " factor(s) found before\n";
            }
            else std::cout << "[CPU SIEVE] " << ckname << " is from another range: starting from --pstart\n";
        }
    }
    if (threads <= 0) threads = std::max(1, (int)std::thread::hardware_concurrency() - 2);
    std::cout << "Starting the CPU sieve for " << pairs.size() << " candidates with " << L.ns.size()
              << " different N, from P=" << pstart << " to Pmax=" << pmax << ", " << threads
              << " threads at low priority (nice 19: the card keeps its CPU)" << std::endl;

    std::vector<uint8_t> chunk_done(nchunks, 0);
    for (uint64_t c = 0; c < start_chunk; ++c) chunk_done[c] = 1;
    std::atomic<uint64_t> next{start_chunk};
    std::atomic<int> running{threads};
    std::mutex dmu;
    auto worker = [&]() {
        setpriority(PRIO_PROCESS, (id_t)syscall(SYS_gettid), 19);
        std::vector<uint8_t> buf(SEG);
        std::vector<uint32_t> off(S.primes.size());
        std::vector<uint64_t> cand;
        cand.reserve(SEG / 4);
        for (;;) {
            const uint64_t c = next.fetch_add(1);
            if (c >= nchunks) break;
            uint64_t a = std::max(pstart, base + c * CHUNK);
            const uint64_t b = std::min(pmax, base + (c + 1) * CHUNK);
            if ((a & 1) == 0) ++a;
            if (a < b) sieve_range(S, a, b, buf, off, cand);
            std::lock_guard<std::mutex> g(dmu);
            chunk_done[c] = 1;
        }
        --running;
    };
    std::vector<std::thread> th;
    for (int t = 0; t < threads; ++t) th.emplace_back(worker);

    double ck_secs = CK_SECS;                     // LOTR_CPUSIEVE_CK=s: checkpoint interval (resume tests)
    if (const char* e = std::getenv("LOTR_CPUSIEVE_CK")) ck_secs = std::max(1.0, std::atof(e));
    const auto t0 = std::chrono::steady_clock::now();
    auto last_ck = t0, last_pr = t0;
    uint64_t prefix = start_chunk;
    const uint64_t p_begin = std::max(pstart, base + start_chunk * CHUNK);
    auto write_ck = [&](uint64_t done) {
        const std::string tmp = std::string(ckname) + ".tmp";
        {
            std::ofstream o(tmp, std::ios::trunc);
            o << "PLCPUSIEVE1 " << pstart << " " << pmax << " " << CHUNK << " " << done << "\n";
            std::lock_guard<std::mutex> g(S.mu);
            for (const auto& f : S.found) o << "F " << f.first << " " << f.second << "\n";
        }
        std::rename(tmp.c_str(), ckname);
    };
    while (running.load() > 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        {
            std::lock_guard<std::mutex> g(dmu);
            while (prefix < nchunks && chunk_done[prefix]) ++prefix;
        }
        const auto now = std::chrono::steady_clock::now();
        if (std::chrono::duration<double>(now - last_pr).count() >= 10.0) {
            last_pr = now;
            const uint64_t p_now = std::min(pmax, base + prefix * CHUNK);
            const double s = std::chrono::duration<double>(now - t0).count();
            const double rate = s > 0 ? (double)(p_now - p_begin) / s : 0.0;   // of the P range per second
            const double mps = rate / std::log((double)std::max<uint64_t>(p_now, 3)) / 1e6;
            std::printf("\r[CPU SIEVE] Processed to P = %llu (~%.1f M p/s, ETA %s)   ", (unsigned long long)p_now, mps,
                        rate > 0 ? fmt_time((double)(pmax - p_now) / rate).c_str() : "?");
            std::fflush(stdout);
        }
        if (std::chrono::duration<double>(now - last_ck).count() >= ck_secs) {
            last_ck = now;
            write_ck(prefix);
        }
    }
    for (auto& t : th) t.join();
    write_ck(nchunks);
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    std::vector<std::pair<uint64_t, unsigned>> surviving;
    for (size_t i = 0; i < S.npairs; ++i)
        if (S.active[i].load()) surviving.push_back(pairs[i]);
    std::cout << "\n[CPU SIEVE] The list check has been completed in " << fmt_time(secs) << ": " << S.found.size()
              << " factor(s) (checkpoint " << ckname << " kept)\n";
    if (S.prof == 1) std::cout << "[CPU SIEVE] PROF: sieve alone, " << S.ncand.load() << " m left to check\n";

    if (const char* e = std::getenv("LOTR_CPUSIEVE_REF")) {
        if (e[0] == '1') {
            if (pmax > 100000000000ull) std::cout << "[CPU SIEVE] REF: only up to Pmax 1e11 (skipped)\n";
            else {
                const auto r0 = std::chrono::steady_clock::now();
                const std::vector<uint8_t> rem = ref_sieve(L, S.npairs, pstart, pmax, threads);
                size_t diff = 0, nrem = 0;
                for (size_t i = 0; i < S.npairs; ++i) {
                    nrem += rem[i];
                    if ((rem[i] != 0) == (S.active[i].load() != 0)) {
                        ++diff;
                        std::cout << "[CPU SIEVE] REF DIFFERENT: " << pairs[i].first << "*2^" << pairs[i].second
                                  << "+1 sieve " << (S.active[i].load() ? "keeps" : "removes") << ", reference "
                                  << (rem[i] ? "removes" : "keeps") << "\n";
                    }
                }
                std::cout << "[CPU SIEVE] REF (primes only, plain powers): " << (diff ? "DIFFERENT" : "equal") << ", "
                          << nrem << " removed, "
                          << std::chrono::duration<double>(std::chrono::steady_clock::now() - r0).count() << " s\n";
            }
        }
    }
    std::cout << "[SPARSE DONE] Candidates after sieve: " << surviving.size() << " of " << pairs.size() << std::endl;
    *ok = true;
    return surviving;
}

#ifdef CPU_SIEVE_MAIN
// Test build: g++ -O3 -march=native -DCPU_SIEVE_MAIN cpu_sieve.cpp -o cpu_sieve_test -pthread
// ./cpu_sieve_test list.txt pstart pmax threads   (list: lines "k n", other lines skipped)
int main(int argc, char** argv) {
    if (argc < 5) {
        std::cerr << "usage: list pstart pmax threads\n";
        return 1;
    }
    std::ifstream in(argv[1]);
    std::vector<std::pair<uint64_t, unsigned>> pairs;
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream ss(line);
        unsigned long long k;
        unsigned n;
        if (ss >> k >> n) pairs.emplace_back(k, n);
    }
    bool ok = false;
    const auto out = execute_cpu_multi_sieve(pairs, std::stoull(argv[2]), std::stoull(argv[3]), std::stoi(argv[4]), &ok);
    if (!ok) return 1;
    for (const auto& p : out) std::cout << p.first << " " << p.second << "\n";
    return 0;
}
#endif
