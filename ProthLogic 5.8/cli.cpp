// Copyright (C) Damian Koba.
// SPDX-License-Identifier: GPL-3.0-or-later

#include <iostream>
#include <vector>
#include <string>
#include <chrono>
#include <thread>
#include <algorithm>
#include <cctype>
#include <iomanip>
#include <fstream>
#include <sstream>
#include <cstdlib>
#include <cmath>
#include <unordered_set>
#include <functional>
#include <cstdio>
#include <unistd.h>
#include <sched.h>
#include <omp.h>

// Linux CPUID header for AVX-512 detection
#if defined(__linux__) || defined(linux)
#include <cpuid.h>
#endif

#include "presieve_core.h"
#include "cpu_sieve.h"
#include "task.h"
#include "worker.h"
#include "pipeline_proth.h"
#include "dcore.h"
#include "auto_config.h"
#include "log_config.h"
#include "fft_engine.h"
#include "gpu_proth_engine.h"
#include "pm1.h"
#include "ecm.h"
#include "checkpoint_manager.h"

bool g_detail = false;
bool g_progress = true;
bool g_progress_tty = false;
bool g_batch_agg = false;
bool g_stdout_tty = false;
unsigned long long g_batch_total = 0;
unsigned long long g_batch_total_iters = 0;
unsigned long long g_batch_full_iters = 0;
std::string g_primes_file = "primes.txt";

// Check for AVX-512F support to avoid SIGILL on older CPUs
bool check_avx512_support() {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_cpu_supports("avx512f") > 0;
#else
    return true; 
#endif
}

// Candidate lists. Two formats are read, also mixed in one file:
//   "k 2 n 1"                                  one candidate per line
//   "ABC <k>*2^<n>+1 [// comment]"             a header, then one line per candidate with the values of its variables:
//                                              <k> and <n> are numbers or variables $a, $b, ... (values in letter order),
//                                              e.g. "ABC 25902068371*2^$a+1" + lines "n", "ABC $a*2^3321928+1" + lines "k",
//                                              "ABC $a*2^$b+1" + lines "k n". "// Sieved to P" in the header is remembered.
// Other lines are ignored. Returns false when the file cannot be opened.
struct AbcTerm { bool var = false; int idx = 0; uint64_t val = 0; };
static bool abc_term(const std::string& s, AbcTerm& t) {
    if (s.size() == 2 && s[0] == '$' && s[1] >= 'a' && s[1] <= 'z') { t.var = true; t.idx = s[1] - 'a'; return true; }
    if (s.empty() || s.size() > 19 || s.find_first_not_of("0123456789") != std::string::npos) return false;
    t.var = false;
    t.val = std::stoull(s);   // at most 19 digits: always fits in 64 bits
    return true;
}
static bool read_candidate_list(const std::string& filename, std::vector<std::pair<uint64_t, unsigned>>& out,
                                std::string* sieved_to = nullptr) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        std::cerr << "[ERROR] Cannot open file: " << filename << "\n";
        return false;
    }
    bool abc = false;
    AbcTerm tk, tn;
    int nvars = 0;
    std::string line;
    while (std::getline(file, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.compare(0, 4, "ABC ") == 0) {
            std::string expr = line.substr(4), comment;
            const size_t cm = expr.find("//");
            if (cm != std::string::npos) { comment = expr.substr(cm + 2); expr = expr.substr(0, cm); }
            expr.erase(std::remove_if(expr.begin(), expr.end(), [](unsigned char c) { return std::isspace(c); }), expr.end());
            const size_t star = expr.find("*2^");
            abc = star != std::string::npos && expr.size() > star + 5 && expr.compare(expr.size() - 2, 2, "+1") == 0 &&
                  abc_term(expr.substr(0, star), tk) && abc_term(expr.substr(star + 3, expr.size() - star - 5), tn);
            if (!abc) {
                std::cerr << "[WARN] " << filename << ": unsupported header \"" << line << "\" (expected ABC k*2^n+1) - "
                          << "its lines are skipped\n";
                tk = tn = AbcTerm{};
                continue;
            }
            nvars = std::max(tk.var ? tk.idx + 1 : 0, tn.var ? tn.idx + 1 : 0);
            const size_t st = comment.find("Sieved to");
            if (sieved_to && st != std::string::npos) {
                std::istringstream cs(comment.substr(st + 9));
                cs >> *sieved_to;
            }
            continue;
        }
        if (line.empty()) continue;
        std::istringstream iss(line);
        if (abc) {
            uint64_t v[26] = {};
            int got = 0;
            while (got < nvars && iss >> v[got]) ++got;
            if (got < nvars) continue;
            const uint64_t k = tk.var ? v[tk.idx] : tk.val, n = tn.var ? v[tn.idx] : tn.val;
            if (n <= 0xFFFFFFFFull) out.emplace_back(k, (unsigned)n);
            continue;
        }
        uint64_t k, b, c;
        uint32_t n;
        if (iss >> k >> b >> n >> c && b == 2 && c == 1) out.emplace_back(k, n);
    }
    return true;
}

// The sieve depth as it goes into an ABC header: 30000000000000 -> "3e13", 3800000000000 -> "3.8e12",
// 123456 -> "123456" (--pstart reads all of these back)
static std::string depth_str(uint64_t p) {
    int e = 0;
    uint64_t m = p;
    while (m != 0 && m % 10 == 0) { m /= 10; ++e; }
    if (e < 6) return std::to_string(p);
    const std::string d = std::to_string(m);
    if (d.size() == 1) return d + "e" + std::to_string(e);
    return d.substr(0, 1) + "." + d.substr(1) + "e" + std::to_string(e + (int)d.size() - 1);
}

// Writes a sieve result in the ABC format: "ABC $a*2^$b+1 // Sieved to P", then "k n" per line. Only this general
// header: LLR2 1.3.3 does not read a constant in the header ("ABC 3*2^$a+1" is taken as an empty file).
// depth: "Sieved to ..." in the header (empty: no comment).
static void write_abc_list(const std::string& filename, const std::vector<std::pair<uint64_t, unsigned>>& kn,
                           const std::string& depth) {
    std::ofstream outfile(filename);
    if (!outfile.is_open()) {
        std::cerr << "[ERROR] Cannot write file: " << filename << "\n";
        return;
    }
    outfile << "ABC $a*2^$b+1";
    if (!depth.empty()) outfile << " // Sieved to " << depth;
    outfile << "\n";
    for (const auto& p : kn) outfile << p.first << " " << p.second << "\n";
    std::cout << "[SIEVE] Saving " << kn.size() << " surviving candidates to file: " << filename << "\n";
}

// --pmax auto: the survivors after every step, so that a run cut off (a restart of the server) goes on from the last
// step with --in-file of this file (its "Sieved to" is where --pmax auto starts). Written to a .tmp file first and
// then renamed, so the list on disk is always whole.
static void save_auto_step(const std::string& filename, const std::vector<std::pair<uint64_t, unsigned>>& kn, uint64_t p) {
    if (filename.empty() || kn.empty()) return;
    const std::string tmp = filename + ".tmp";
    {
        std::ofstream f(tmp);
        f << "ABC $a*2^$b+1 // Sieved to " << depth_str(p) << "\n";
        for (const auto& q : kn) f << q.first << " " << q.second << "\n";
        f.flush();
        if (!f) {
            std::cerr << "[ERROR] Cannot write file: " << tmp << "\n";
            return;
        }
    }
    if (std::rename(tmp.c_str(), filename.c_str()) != 0) {
        std::cerr << "[ERROR] Cannot rename " << tmp << " to " << filename << "\n";
        return;
    }
    static bool said = false;   // (said once; the step lines of sieve_auto_depth follow the saves)
    if (!said) {
        said = true;
        std::printf("[AUTO] The list is saved to %s after every step (after a stop: --in-file %s)\n", filename.c_str(),
                    filename.c_str());
        std::fflush(stdout);
    }
}

static std::vector<uint64_t> load_survivors_from_file(const std::string& filename, unsigned expected_n, std::string* sieved_to) {
    std::vector<uint64_t> candidates;
    std::vector<std::pair<uint64_t, unsigned>> pairs;
    if (!read_candidate_list(filename, pairs, sieved_to)) return candidates;
    for (const auto& p : pairs)
        if (expected_n == 0 || p.second == expected_n) candidates.push_back(p.first);
    std::cout << "[SYSTEM] Loaded " << candidates.size() << " candidates from file " << filename << ".\n";
    return candidates;
}

// --in-file restarted: the candidates whose result is already in composite.txt / the primes file (--out-primes) of the
// working directory ("k*2^n+1 is ...") are not tested again. A test interrupted in the middle resumes from its checkpoint.
static std::string kn_key(uint64_t k, unsigned n) { return std::to_string(k) + "*2^" + std::to_string(n); }
template <class T, class Key>
static void drop_already_tested(std::vector<T>& v, Key key) {
    std::unordered_set<std::string> done;   // "k*2^n" of every result line
    for (const std::string& name : { std::string("composite.txt"), g_primes_file }) {
        std::ifstream f(name);
        std::string line;
        while (std::getline(f, line)) {
            const size_t p = line.find("+1 is ");
            if (p != std::string::npos && p > 0) done.insert(line.substr(0, p));
        }
    }
    if (done.empty()) return;
    const size_t before = v.size();
    v.erase(std::remove_if(v.begin(), v.end(), [&](const T& x) { return done.count(key(x)) != 0; }), v.end());
    if (v.size() != before)
        std::cout << "[RESUME] " << (before - v.size()) << " candidate(s) already in composite.txt / " << g_primes_file << " - skipped, "
                  << v.size() << " left\n";
}

static std::vector<uint32_t> load_n_survivors_from_file(const std::string& filename, uint64_t expected_k, std::string* sieved_to) {
    std::vector<uint32_t> candidates;
    std::vector<std::pair<uint64_t, unsigned>> pairs;
    if (!read_candidate_list(filename, pairs, sieved_to)) return candidates;
    for (const auto& p : pairs)
        if (p.first == expected_k) candidates.push_back(p.second);
    return candidates;
}


struct ProthOptions {
    unsigned n_pow2 = 0;
    unsigned n_start = 0;  
    unsigned n_end = 0;
    uint64_t k_start = 0;
    uint64_t k_end = 0;
    uint64_t pstart = 0;
    uint64_t pmax = 50000000000;
    bool pmax_auto = false;       // --pmax auto: the GPU sieve stops where a removed candidate costs more than a test
    double test_secs = 0;         // --test-secs S: the time of one test for --pmax auto (0: measured on the card)
    std::string file_depth;       // "Sieved to" of an --in-file with several k and several N (the start of --pmax auto)
    int workers = 0;             // --workers W: candidates tested at once (0 = automatic, get_auto_workers)
    int threads = 1;              // --threads T: threads per candidate
    int report_step = 0;          // 0 = no --report (single progress line); N > 0 = classic [STEP] lines every N %
    bool detail = false;          // --detail
    std::string out_primes = "primes.txt";
    std::string out_sieve = "";
    std::string in_file = "";
    bool sieve_only = false;
    bool sparse_sieve = false;
    bool tune = false;            // --tune: measure the CPU splits (workers x threads) instead of testing
    bool tune_all = false;        // --tune-all: --tune plus the splits that leave cores free (evenly per CCD)
    double tune_secs = 20.0;      // --tune-secs S: seconds per measured configuration
    bool pin = false;             // --pin: pin every worker and its threads (the layout --tune measures)
    bool gpu = false;             // --gpu: the NVIDIA card tests candidates too (one more worker on the same queue)
    bool gpu_only = false;        // --gpu-only: only the card tests (no CPU workers, no CPU calibration)
    std::vector<std::pair<uint64_t, unsigned>> file_pairs;   // --in-file alone, several k and several N: (k, n) per line
    bool multi_sieve = false;     // file_pairs sieved first (--sparse-sieve / --pstart / --sieve-only)
    uint64_t pm1_b1 = 0;          // --pm1 B1: P-1 before every test on the card (pm1.cpp); 0 = off
    uint64_t pm1_b2 = 0;          // --pm1-b2 B2 (0: 30 x B1)
    bool pm1_only = false;        // --pm1-only / --ecm-only: factoring alone (P-1 and / or ECM), no Proth tests (the card alone)
    uint64_t ecm_b1 = 0;          // --ecm B1: ECM before every test on the card, after P-1 (ecm.cpp); 0 = off
    uint64_t ecm_b2 = 0;          // --ecm-b2 B2 (0: 100 x B1)
    unsigned ecm_curves = 0;      // --ecm-curves C (0: 40)
    int sieve_cpu = -1;           // --sieve-cpu T: the list sieved on T CPU threads (0: all but 2), no card (cpu_sieve.cpp)
};

// --in-file without --n / --n-start: k and N come from the file (lines "k 2 n 1"). One N -> as --n N;
// one k with several N -> as --n-start/--n-end with that k; several k and several N -> every line its own test.
static bool detect_file_mode(ProthOptions& opt) {
    std::vector<std::pair<uint64_t, unsigned>> pairs;
    if (!read_candidate_list(opt.in_file, pairs, &opt.file_depth)) return false;
    if (pairs.empty()) {
        std::cerr << "[ERROR] No candidates in " << opt.in_file << " (expected lines \"k 2 n 1\" or an ABC header)\n";
        return false;
    }
    bool one_k = true, one_n = true;
    unsigned n_lo = pairs[0].second, n_hi = pairs[0].second;
    for (const auto& p : pairs) {
        if (p.first != pairs[0].first) one_k = false;
        if (p.second != pairs[0].second) one_n = false;
        n_lo = std::min(n_lo, p.second);
        n_hi = std::max(n_hi, p.second);
    }
    if (one_n && opt.sieve_cpu < 0) opt.n_pow2 = pairs[0].second;   // the header shows N / the N range
    else if (one_k && opt.sieve_cpu < 0) {
        opt.k_start = opt.k_end = pairs[0].first;
        opt.n_start = n_lo;
        opt.n_end = n_hi;
    }
    else {
        // several k and several N: every line its own test; with --sparse-sieve / --pstart / --sieve-only the pairs are
        // sieved first, all N in one pass (execute_sparse_multi_streaming_sieve; with --sieve-cpu any list, on the CPU)
        opt.multi_sieve = opt.sparse_sieve || opt.pstart > 0 || opt.sieve_only || opt.sieve_cpu >= 0 || opt.pmax_auto;
        opt.file_pairs = std::move(pairs);
    }
    return true;
}

// One number written the mathematical way: K*2^N+1 or 2^N+1 (spaces allowed). K < 2^64, N < 2^32.
// An even K is moved into the power of two (6*2^10+1 = 3*2^11+1), as the test expects an odd k.
static bool parse_proth_expr(const std::string& text, uint64_t& k, unsigned& n) {
    std::string s;
    for (char c : text) if (c != ' ' && c != '\t') s += c;
    size_t pos = 0;
    auto num = [&](unsigned long long limit, unsigned long long& v) -> bool {
        const size_t start = pos;
        v = 0;
        while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') {
            const unsigned d = (unsigned)(s[pos] - '0');
            if (v > (limit - d) / 10) return false;   // too large
            v = v * 10 + d;
            ++pos;
        }
        return pos > start;
    };
    unsigned long long kk = 1, nn = 0;
    if (s.compare(0, 2, "2^") != 0) {                  // K*2^N+1
        if (!num(0xFFFFFFFFFFFFFFFFull, kk) || pos >= s.size() || s[pos] != '*') return false;
        ++pos;
    }
    if (s.compare(pos, 2, "2^") != 0) return false;
    pos += 2;
    if (!num(0xFFFFFFFFull, nn) || s.compare(pos, std::string::npos, "+1") != 0) return false;
    if (kk == 0 || nn == 0) return false;
    while (kk % 2 == 0) { kk /= 2; ++nn; }
    if (nn > 0xFFFFFFFFull) return false;
    k = kk;
    n = (unsigned)nn;
    return true;
}

static bool parse_args_proth(int argc, char** argv, ProthOptions& opt) {
    int workers = -1, threads = -1, max_workers = -1;   // -1 = not given
    // N is 32-bit: a larger value was silently cut modulo 2^32 (--n 9073000000 tested 195*2^483065408+1)
    bool n_ok = true;
    std::string expr;                                   // a number written as K*2^N+1 (instead of --n / --k)
    // a whole number (5000000000) or the short form (5e9, 1e13, 2.5e12), converted exactly: --pmax, --pstart, --k, --n
    auto read_p = [&](const std::string& flag, const std::string& s) -> uint64_t {
        const size_t ep = s.find_first_of("eE");
        const std::string mant = s.substr(0, ep);
        std::string ex = (ep == std::string::npos) ? "" : s.substr(ep + 1);
        if (!ex.empty() && ex[0] == '+') ex.erase(0, 1);   // 1e+13
        unsigned __int128 v = 0;
        int frac = -1;                       // digits after the point (-1: no point)
        bool ok = !mant.empty() && (ep == std::string::npos || !ex.empty());
        for (char c : mant) {
            if (c == '.' && frac < 0) { frac = 0; continue; }
            if (c < '0' || c > '9') { ok = false; break; }
            v = v * 10 + (unsigned)(c - '0');
            if (frac >= 0) ++frac;
            if (v > 0xFFFFFFFFFFFFFFFFull) { ok = false; break; }
        }
        int e = 0;
        for (char c : ex) {
            if (c < '0' || c > '9' || e > 100) { ok = false; break; }
            e = e * 10 + (c - '0');
        }
        if (frac > 0) e -= frac;
        for (; ok && e < 0; ++e) {           // 2.50e1 = 25: drop trailing zeros, a remainder is not a whole number
            if (v % 10 != 0) ok = false;
            v /= 10;
        }
        for (; ok && e > 0; --e) {
            v *= 10;
            if (v > 0xFFFFFFFFFFFFFFFFull) ok = false;
        }
        if (!ok) {
            std::cerr << "[ERROR] " << flag << " " << s << ": expected a whole number, e.g. 5000000000 or 5e9\n";
            n_ok = false;
            return 0;
        }
        return (uint64_t)v;
    };
    auto read_n = [&](const std::string& flag, const std::string& s) -> unsigned {
        const uint64_t v = read_p(flag, s);
        if (v > 0xFFFFFFFFull) {
            std::cerr << "[ERROR] " << flag << " " << s << " is too large: N can be at most 4294967295\n";
            n_ok = false;
        }
        return (unsigned)v;
    };
    // --k / --n: one value (43, 5e6) or a range A-B (1-1000, 5000000-20000000, 5e6-2e7); lo = A, hi = B
    // (hi = lo for one value). Returns true for a range of more than one value.
    auto read_range = [&](const std::string& flag, const std::string& s, uint64_t& lo, uint64_t& hi) -> bool {
        const size_t dash = s.find('-', 1);
        lo = read_p(flag, s.substr(0, dash));
        hi = dash == std::string::npos ? lo : read_p(flag, s.substr(dash + 1));
        if (n_ok && (lo == 0 || hi < lo)) {
            std::cerr << "[ERROR] " << flag << " " << s << ": expected a value or a range A-B with 0 < A <= B\n";
            n_ok = false;
        }
        return n_ok && hi > lo;
    };
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--n" && i + 1 < argc) {        // one N, or A-B: fixed k, every N from A to B
            const std::string s = argv[++i];
            uint64_t lo = 0, hi = 0;
            const bool range = read_range(arg, s, lo, hi);
            if (n_ok && hi > 0xFFFFFFFFull) {
                std::cerr << "[ERROR] " << arg << " " << s << " is too large: N can be at most 4294967295\n";
                n_ok = false;
            }
            if (range) { opt.n_start = (unsigned)lo; opt.n_end = (unsigned)hi; opt.n_pow2 = 0; }
            else opt.n_pow2 = (unsigned)lo;
        }
        else if (arg == "--k" && i + 1 < argc) {   // one k, or A-B: fixed N, every k from A to B
            uint64_t lo = 0, hi = 0;
            read_range(arg, argv[++i], lo, hi);
            opt.k_start = lo;
            opt.k_end = hi;
        }
        else if (arg == "--n-start" && i + 1 < argc) opt.n_start = read_n(arg, argv[++i]);   // the older form
        else if (arg == "--n-end" && i + 1 < argc) opt.n_end = read_n(arg, argv[++i]);
        else if (arg == "--k-start" && i + 1 < argc) opt.k_start = read_p(arg, argv[++i]);
        else if (arg == "--k-end" && i + 1 < argc) opt.k_end = read_p(arg, argv[++i]);
        else if (arg == "--pmax" && i + 1 < argc) {
            const std::string s = argv[++i];
            opt.pmax_auto = (s == "auto");
            if (!opt.pmax_auto) opt.pmax = read_p(arg, s);
        }
        else if (arg == "--test-secs" && i + 1 < argc) {   // the time of one test for --pmax auto, in seconds
            const std::string s = argv[++i];
            char* end = nullptr;
            opt.test_secs = std::strtod(s.c_str(), &end);
            if (end == s.c_str() || *end != '\0' || !(opt.test_secs > 0)) {
                std::cerr << "[ERROR] --test-secs " << s << ": expected the seconds of one test, e.g. 3600\n";
                n_ok = false;
            }
        }
        else if (arg == "--pstart" && i + 1 < argc) opt.pstart = read_p(arg, argv[++i]);
        else if (arg == "--workers" && i + 1 < argc) workers = std::stoi(argv[++i]);           // candidates tested at once
        else if (arg == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);           // threads per candidate
        else if (arg == "--max-workers" && i + 1 < argc) max_workers = std::stoi(argv[++i]);   // old syntax (see below)
        else if (arg == "--report" && i + 1 < argc) opt.report_step = std::stoi(argv[++i]);
        else if (arg == "--out-primes" && i + 1 < argc) opt.out_primes = argv[++i];
        else if (arg == "--out-sieve" && i + 1 < argc) opt.out_sieve = argv[++i];
        else if (arg == "--in-file" && i + 1 < argc) opt.in_file = argv[++i];
        else if (arg == "--sieve-only") opt.sieve_only = true;
        else if (arg == "--sparse-sieve") opt.sparse_sieve = true;
        else if (arg == "--sieve-cpu" && i + 1 < argc) opt.sieve_cpu = std::max(0, std::stoi(argv[++i]));
        else if (arg == "--detail") opt.detail = true;
        else if (arg == "--tune") opt.tune = true;
        else if (arg == "--tune-all") { opt.tune = true; opt.tune_all = true; }
        else if (arg == "--tune-secs" && i + 1 < argc) opt.tune_secs = std::stod(argv[++i]);
        else if (arg == "--pin") opt.pin = true;
        else if (arg == "--gpu") opt.gpu = true;
        else if (arg == "--gpu-only") opt.gpu = opt.gpu_only = true;
        else if (arg == "--pm1" && i + 1 < argc) opt.pm1_b1 = read_p(arg, argv[++i]);
        else if (arg == "--pm1-b2" && i + 1 < argc) opt.pm1_b2 = read_p(arg, argv[++i]);
        else if (arg == "--pm1-only") opt.pm1_only = true;
        else if (arg == "--ecm" && i + 1 < argc) opt.ecm_b1 = read_p(arg, argv[++i]);
        else if (arg == "--ecm-b2" && i + 1 < argc) opt.ecm_b2 = read_p(arg, argv[++i]);
        else if (arg == "--ecm-curves" && i + 1 < argc) opt.ecm_curves = (unsigned)std::min<uint64_t>(read_p(arg, argv[++i]), 1000000);
        else if (arg == "--ecm-only") opt.pm1_only = true;   // (the same factor mode as --pm1-only)
        else if (!arg.empty() && arg[0] != '-') {      // the number itself, e.g. 25902068371*2^4000168+1
            if (!expr.empty()) {
                std::cerr << "[ERROR] Only one number can be given this way (" << expr << ", " << arg
                          << "); for a list use --in-file\n";
                return false;
            }
            expr = arg;
        }
    }
    if (!n_ok) return false;
    if (opt.sieve_cpu >= 0 && opt.in_file.empty()) {
        std::cerr << "[ERROR] --sieve-cpu T sieves a list: --in-file list.txt --pstart P0 --pmax P1 --sieve-cpu T\n";
        return false;
    }
    if (opt.pm1_only) {
        if (opt.pm1_b1 == 0 && opt.ecm_b1 == 0) {
            std::cerr << "[ERROR] --pm1-only / --ecm-only need the bounds: e.g. --pm1-only --pm1 1e6, --ecm-only --ecm 11000\n";
            return false;
        }
        opt.gpu = opt.gpu_only = true;   // (P-1 and ECM run on the card; no CPU workers, they would run Proth tests)
    }
    if (opt.ecm_b1 != 0 || opt.ecm_b2 != 0 || opt.ecm_curves != 0) {
        if (opt.ecm_b1 < 1000 || opt.ecm_b1 > 1000000000ull || opt.ecm_b2 > 1000000000000ull) {
            std::cerr << "[ERROR] --ecm B1: 1000 <= B1 <= 1e9 (e.g. --ecm 11000), --ecm-b2 B2 <= 1e12 (default 100 x B1), "
                         "--ecm-curves C (default 40)\n";
            return false;
        }
#ifndef LOTR_GPU_ONLY
        if (!opt.gpu) {
            std::cerr << "[ERROR] --ecm runs on the card: add --gpu or --gpu-only\n";
            return false;
        }
#endif
    }
    if (opt.pm1_b1 != 0 || opt.pm1_b2 != 0) {
        if (opt.pm1_b1 < 100 || opt.pm1_b1 > 4000000000ull || opt.pm1_b2 > 1000000000000ull) {
            std::cerr << "[ERROR] --pm1 B1: 100 <= B1 <= 4e9 (e.g. --pm1 1e6), --pm1-b2 B2 <= 1e12 (default 30 x B1)\n";
            return false;
        }
#ifndef LOTR_GPU_ONLY   // (the GPU-only build always tests on the card)
        if (!opt.gpu) {
            std::cerr << "[ERROR] --pm1 runs on the card: add --gpu or --gpu-only\n";
            return false;
        }
#endif
    }
    if (!expr.empty()) {
        uint64_t k = 0;
        unsigned n = 0;
        if (!parse_proth_expr(expr, k, n)) {
            std::cerr << "[ERROR] " << expr << ": expected a number written as K*2^N+1, e.g. 25902068371*2^4000168+1\n"
                      << "        (K at most 18446744073709551615, N at most 4294967295)\n";
            return false;
        }
        if (opt.n_pow2 || opt.n_start || opt.n_end || opt.k_start || opt.k_end || !opt.in_file.empty()) {
            std::cerr << "[ERROR] Give the number either as " << expr << " or with --n/--k/--in-file, not both\n";
            return false;
        }
        const std::string norm = std::to_string(k) + "*2^" + std::to_string(n) + "+1";
        std::string plain;
        for (char c : expr) if (c != ' ' && c != '\t') plain += c;
        if (plain != norm && plain != "2^" + std::to_string(n) + "+1")
            std::cout << "[INFO] " << plain << " = " << norm << " (k must be odd)\n";
        opt.n_pow2 = n;
        opt.k_start = opt.k_end = k;
    }
    // Old syntax (older versions): --workers T = threads per candidate, --max-workers W = candidates at once.
    // It is recognized by --max-workers; mixed with --threads it is ambiguous.
    if (max_workers >= 0) {
        if (threads >= 0) {
            std::cerr << "[ERROR] --max-workers is the old syntax and cannot be mixed with --threads.\n"
                      << "        Use: --workers <candidates at once> --threads <threads per candidate>\n";
            return false;
        }
        threads = workers;
        workers = max_workers;
        std::cout << "[WARN] Old syntax --workers T --max-workers W. Same meaning in the new syntax: --workers "
                  << workers << " --threads " << (threads > 0 ? threads : 1) << "\n";
    }
    if (workers > 0) opt.workers = workers;
    if (threads > 0) opt.threads = threads;
    return true;
}

// Candidate written as k*2^n+1 with its number of decimal digits (same formula as the final report)
static std::string proth_name(uint64_t k, unsigned n) {
    const unsigned long long digits = static_cast<unsigned long long>(n * 0.30102999566 + std::log10((double)k)) + 1;
    return std::to_string(k) + "*2^" + std::to_string(n) + "+1  (" + std::to_string(digits) + " decimal digits)";
}

// ==========================================
// --pmax auto
// ==========================================
static std::string fmt_secs(double s) {
    char b[32];
    if (s < 1) std::snprintf(b, sizeof(b), "%.3g ms", s * 1000);
    else if (s < 120) std::snprintf(b, sizeof(b), "%.1f s", s);
    else if (s < 7200) std::snprintf(b, sizeof(b), "%.1f min", s / 60);
    else if (s < 172800) std::snprintf(b, sizeof(b), "%.1f h", s / 3600);
    else std::snprintf(b, sizeof(b), "%.1f d", s / 86400);
    return b;
}

// x rounded up to two significant digits (3712345678901 -> 3800000000000), so the depth reads well in the header.
// The power of 10 is an integer: with -ffast-math std::pow(10, 14) is a few ulp off, and 12 * that gave
// 1200000000000001 instead of 1.2e15 (from 1e15 up). Callers cap the result at 2^62.
static uint64_t round_up_2digits(double x) {
    if (x < 100) return (uint64_t)std::ceil(x);
    if (x >= 9e18) return 9000000000000000000ull;
    uint64_t scale = 1;
    while (x / (double)scale >= 100.0) scale *= 10;   // scale = 10^(digits - 2), exact
    return (uint64_t)std::ceil(x / (double)scale - 1e-9) * scale;   // 10..100 times scale
}

// Where --pmax auto starts: --pstart, else the depth the input file was sieved to, else 0
static uint64_t auto_start(const ProthOptions& opt, const std::string& depth) {
    if (opt.pstart > 0) return opt.pstart;
    if (depth.empty()) return 0;
    const double d = std::strtod(depth.c_str(), nullptr);
    return d > 0 && d < 4.6e18 ? (uint64_t)d : 0;
}

// The time of one test for --pmax auto: --test-secs, else measured on the card for k*2^n+1 in a batch of cands
static double auto_test_secs(const ProthOptions& opt, unsigned n, uint64_t k, size_t cands) {
    if (opt.test_secs > 0) {
        std::printf("[AUTO] One test: %s (--test-secs)\n", fmt_secs(opt.test_secs).c_str());
        return opt.test_secs;
    }
    const double t = gpu_test_seconds(n, k, std::max<size_t>(cands, 2));
    if (t > 0)
        std::printf("[AUTO] One test of %llu*2^%u+1 on the card (in a batch): %s\n", (unsigned long long)k, n, fmt_secs(t).c_str());
    else
        std::cerr << "[ERROR] --pmax auto: the test time could not be measured on the card; give it with --test-secs S\n";
    std::fflush(stdout);
    return t;
}

// --pmax auto: the sieve runs in steps and stops where removing one more candidate costs more than testing it (the
// usual rule for the sieve depth). The card checks a steady number r of primes per second, and the primes thin out as
// 1 / ln P, so a step from lo to hi that took dt seconds gives r = (hi - lo) / (dt * the mean of ln P over the step).
// By Mertens' theorem the share of candidates without a factor below P falls as 1 / ln P: at depth P one prime removes
// S / (P ln P) * ln P = S / P candidates on average, so the sieve removes S r / P per second, and S itself falls as
// ln(hi) / ln P. The sieve stops when P / (S r) reaches the test time T; otherwise the next step goes to the P where
// it would (P ln P = T S r ln hi), at most 8x further, as the speed is measured again. (Measured on k=43,
// n 5M-20M: the survivors after a step within 0.05% of S ln(lo) / ln(hi).) The counted removals
// are printed beside the estimate: with a few hundred candidates they are too noisy to steer by. The first step (to
// 1e9, or to 2x the start; from a start of 1e12 or more 1.25x) only measures, as its time includes the setup of the
// sieve: the second goes 4x further. No step takes more than about MAX_STEP_SECS (P grows ~ r ln P per second), as the
// list is saved after every step (save_auto_step) and a run cut off loses at most the step it was in.
// step(lo, hi) sieves [lo, hi) and returns the number of candidates left. Returns the depth reached.
static uint64_t sieve_auto_depth(uint64_t pstart, size_t s_in, double test_secs,
                                 const std::function<size_t(uint64_t, uint64_t)>& step) {
    const uint64_t P_CAP = 1ull << 62;
    const uint64_t P_FIRST = 1000000000ull;
    const double MAX_STEP_SECS = 3 * 3600.0;
    uint64_t lo = pstart;
    const double first = pstart >= 1000000000000ull ? 1.25 : 2.0;
    uint64_t hi = pstart < P_FIRST / 2 ? P_FIRST : std::min(P_CAP, round_up_2digits(first * (double)pstart));
    size_t s = s_in;
    std::printf("[AUTO] --pmax auto: sieving from P = %s until one removed candidate costs more than one test (%s)\n",
                depth_str(lo).c_str(), fmt_secs(test_secs).c_str());
    std::fflush(stdout);
    // one line a step (the sieve runs quiet: only their live progress line): the depth, the candidates left, the
    // cost of a removal now against the test, the break-even estimate and the next step, or why it stops
    struct Quiet {
        Quiet() { presieve_set_quiet(true); }
        ~Quiet() { presieve_set_quiet(false); }
    } quiet;
    auto line = [](const std::string& head, const std::string& tail) {
        std::printf("%s%s\n", head.c_str(), tail.c_str());
        std::fflush(stdout);
    };
    char b[256];
    for (int stepno = 1;; ++stepno) {
        const auto t0 = std::chrono::steady_clock::now();
        const size_t left = step(lo, hi);
        const double dt = std::max(1e-3, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        const size_t removed = s > left ? s - left : 0;
        s = left;
        std::snprintf(b, sizeof(b), "[AUTO] P = %s: %zu left (-%zu in %s)", depth_str(hi).c_str(), s, removed,
                      fmt_secs(dt).c_str());
        const std::string head = b;
        if (s == 0) {
            line(head, ": no candidates left");
            return hi;
        }
        const double lnp = std::log((double)hi), lnlo = lo > 1 ? std::log((double)lo) : 0.0;
        // the mean of ln P over [lo, hi] (hi ln hi - lo ln lo) / (hi - lo) - 1, and the primes checked per second
        const double lavg = std::max(1.0, ((double)hi * lnp - (double)lo * lnlo) / (double)(hi - lo) - 1.0);
        const double r = (double)(hi - lo) / dt / lavg;
        const double per = (double)hi / ((double)s * r);   // seconds per removed candidate at P = hi (estimate)
        if (hi >= P_CAP) {
            line(head, "; stop at the largest P of the sieve (2^62)");
            return hi;
        }
        const double next_cap = (double)hi + MAX_STEP_SECS * r * lnp;   // ~MAX_STEP_SECS of sieving at this speed
        double next = std::min(4.0 * (double)hi, next_cap);
        if (stepno == 1) {
            std::snprintf(b, sizeof(b), ", measuring step; next %s", depth_str(std::min(P_CAP, round_up_2digits(next))).c_str());
            line(head, b);
        } else {
            std::snprintf(b, sizeof(b), "; a removal ~%s vs a test %s", fmt_secs(per).c_str(), fmt_secs(test_secs).c_str());
            const std::string cost = b;
            if (per >= test_secs) {
                line(head, cost + ": stop, removing a candidate costs more than testing it");
                return hi;
            }
            const double A = test_secs * (double)s * r * lnp;
            double p = (double)hi;
            for (int i = 0; i < 60; ++i) p = A / std::log(p);
            if (p < 1.05 * (double)hi) {
                std::snprintf(b, sizeof(b), ": stop, the break-even point (P ~ %.3g) is reached", p);
                line(head, cost + b);
                return hi;
            }
            next = std::min(std::min(p, 8.0 * (double)hi), next_cap);
            const double pe = std::min(p, (double)P_CAP);   // sieving left: the primes up to pe (~ P / ln P) at r per second
            std::snprintf(b, sizeof(b), "; break-even ~%.3g in ~%s; next %s", p,
                          fmt_secs(std::max(0.0, pe / std::log(pe) - (double)hi / lnp) / r).c_str(),
                          depth_str(std::min(P_CAP, round_up_2digits(next))).c_str());
            line(head, cost + b);
        }
        lo = hi;
        hi = std::min(P_CAP, std::max(lo + 1, round_up_2digits(next)));
    }
}

static int run_proth(const ProthOptions& opt) {
    bool is_n_range = (opt.n_start > 0);
    unsigned display_n = is_n_range ? opt.n_start : opt.n_pow2;
    for (const auto& p : opt.file_pairs) display_n = std::max(display_n, p.second);   // several N: the largest
    int concurrent_tasks = opt.workers > 0 ? opt.workers : get_auto_workers(display_n);
    // a single candidate given by hand (--n N --k K, --n-start = --n-end): one worker, not the automatic count
    const bool single = opt.in_file.empty() && opt.k_start == opt.k_end && (!is_n_range || opt.n_start == opt.n_end);
    if (single && opt.workers <= 0) concurrent_tasks = 1;
    int threads_per_task = opt.threads > 0 ? opt.threads : 1;

#ifdef LOTR_GPU_ONLY
    std::cout << "\n  ProthLogic 5.8 & GPUsieve (GPU-only build: no AVX-512 CPU engine)" << std::endl;
#else
    std::cout << "\n  ProthLogic 5.8 & GPUsieve" << std::endl;
#endif
    // P-1 alone (factor mode): its own header, the bench lines of the card only with --detail
    const bool factor_mode = opt.pm1_only && (opt.pm1_b1 || opt.ecm_b1);
    if (factor_mode) {
        std::cout << "  FACTOR MODE on GPU" << std::endl;
        gpu_set_quiet_bench(!opt.detail);
    }

    // OUTPUT MODE
    if (!opt.file_pairs.empty()) {
        std::cout << "  " << opt.file_pairs.size() << " candidates from file: " << opt.in_file
                  << " (several k and N, largest N=" << display_n << ")" << std::endl;
    }
    else if (is_n_range && opt.n_start == opt.n_end && opt.in_file.empty()) {
        std::cout << "  " << proth_name(opt.k_start, opt.n_start) << std::endl;
    }
    else if (is_n_range) {
        std::cout << "  N Range=[" << opt.n_start << ".." << opt.n_end << "]  Fixed K=" << opt.k_start << std::endl;
    }
    else if (opt.in_file.empty() && opt.k_start == opt.k_end) {
        std::cout << "  " << proth_name(opt.k_start, opt.n_pow2) << std::endl;
    }
    else {
        std::cout << "  N=" << opt.n_pow2;
        if (opt.in_file.empty()) {
            std::cout << " Range k=[" << opt.k_start << ".." << opt.k_end << "]" << std::endl;
        }
        else {
            std::cout << " (Loaded from file: " << opt.in_file << ")" << std::endl;
        }
    }
    if (opt.pm1_b1) {
        pm1_set_bounds(opt.pm1_b1, opt.pm1_b2);
        pm1_set_only(opt.pm1_only);
        if (opt.pm1_only)
            std::cout << "  P-1: B1=" << pm1_b1() << ", B2=" << pm1_b2()
                      << " (factors -> composite.txt, the rest -> pm1_done.txt)" << std::endl;
        else
            std::cout << "  P-1 before every test on the card: B1=" << pm1_b1() << ", B2=" << pm1_b2() << std::endl;
    }
    pm1_set_only(opt.pm1_only);   // (also with ECM alone)
    if (opt.ecm_b1) {
        ecm_set(opt.ecm_b1, opt.ecm_b2, opt.ecm_curves);
        if (opt.pm1_only)
            std::cout << "  ECM: B1=" << ecm_b1() << ", B2=" << ecm_b2() << ", " << ecm_curves()
                      << " curves (factors -> composite.txt, the rest -> ecm_done.txt)" << std::endl;
        else
            std::cout << "  ECM before every test on the card: B1=" << ecm_b1() << ", B2=" << ecm_b2() << ", " << ecm_curves()
                      << " curves" << std::endl;
    }
    if (factor_mode)
        std::cout << std::endl;   // (P-1 runs on the card only: no "GPU only" line)
    else if (opt.sieve_cpu >= 0)
        std::cout << "  CPU sieve (the card is not used by the sieve)\n" << std::endl;
    else if (opt.gpu_only) {
        std::cout << "  GPU only (no CPU workers)\n" << std::endl;
        if (opt.workers > 0 || opt.threads > 1) std::cout << "[INFO] --gpu-only: --workers / --threads are ignored\n";
    }
    else
        std::cout << "  Workers (candidates at once): " << concurrent_tasks << (opt.workers > 0 || single ? "" : " (auto)")
                  << "  |  Threads per candidate: " << threads_per_task << "\n" << std::endl;

    std::vector<Task> tasks;
    std::string depth;   // sieve depth: from the header of the input file, or the --pmax of a sieve run here (ABC output)
    if (!opt.file_pairs.empty()) {
        // --in-file alone with several k and several N: every line is its own test, in the file order
        // (sieved first, all N in one pass, with --sparse-sieve / --pstart / --sieve-only)
        std::vector<std::pair<uint64_t, unsigned>> pairs = opt.file_pairs;
        if (opt.multi_sieve) {
            auto t_sieve_0 = std::chrono::high_resolution_clock::now();
            depth = depth_str(opt.pmax);
            if (opt.sieve_cpu >= 0) {
                bool ok = false;
                pairs = execute_cpu_multi_sieve(pairs, opt.pstart, opt.pmax, opt.sieve_cpu, &ok);
                if (!ok) return 1;
            }
            else if (opt.pmax_auto) {   // the test time at the N two thirds into the range, the largest k
                unsigned n_lo = pairs[0].second, n_hi = pairs[0].second;
                uint64_t k_hi = 0;
                for (const auto& p : pairs) {
                    n_lo = std::min(n_lo, p.second);
                    n_hi = std::max(n_hi, p.second);
                    k_hi = std::max(k_hi, p.first);
                }
                const double t = auto_test_secs(opt, n_lo + (unsigned)((uint64_t)(n_hi - n_lo) * 2 / 3), k_hi, pairs.size());
                if (t <= 0) return 1;
                const uint64_t p = sieve_auto_depth(auto_start(opt, opt.file_depth), pairs.size(), t,
                    [&](uint64_t lo, uint64_t hi) {
                        pairs = execute_sparse_multi_streaming_sieve(pairs, lo, hi);
                        save_auto_step(opt.out_sieve, pairs, hi);
                        return pairs.size();
                    });
                depth = depth_str(p);
            }
            else pairs = execute_sparse_multi_streaming_sieve(pairs, opt.pstart, opt.pmax);
            auto t_sieve_1 = std::chrono::high_resolution_clock::now();
            std::cout << "[DONE] Sparse Sieve time: " << std::chrono::duration<double>(t_sieve_1 - t_sieve_0).count() << " s\n";
            if (!opt.out_sieve.empty() && !pairs.empty()) write_abc_list(opt.out_sieve, pairs, depth);
            if (opt.sieve_only) {
                std::cout << "[INFO] The --sieve-only flag is active. Stopping before the primality test.\n";
                return 0;
            }
        }
        drop_already_tested(pairs, [](const std::pair<uint64_t, unsigned>& p) { return kn_key(p.first, p.second); });
        for (const auto& p : pairs) {
            Task t;
            t.type = TaskType::PROTH_SINGLE;
            t.n = p.second;
            t.k = p.first;
            t.report_step = opt.report_step;
            tasks.push_back(std::move(t));
        }
    }
    // ==========================================
    // FIXED K, RANGE OF N
    // ==========================================
    else if (is_n_range) {
        std::vector<uint32_t> final_survivors_n;

        if (opt.n_start == opt.n_end) {
            if (!opt.in_file.empty()) {
                std::cout << "[WARN] --n-start/--n-end = a single N with fixed k (" << opt.k_start << "): file " << opt.in_file
                          << " is IGNORED.\n       To test the k values from the file at a fixed N use: --n " << opt.n_start
                          << " --in-file " << opt.in_file << "\n";
            }
            final_survivors_n.push_back(opt.n_start);
        }
        else {
            std::vector<uint32_t> loaded_ns;
            if (!opt.in_file.empty()) {
                loaded_ns = load_n_survivors_from_file(opt.in_file, opt.k_start, &depth);
                std::cout << "[SYSTEM] Loaded " << loaded_ns.size() << " N-candidates from " << opt.in_file
                          << (depth.empty() ? "" : " (sieved to " + depth + ")") << std::endl;
            }

            if (!opt.in_file.empty() && !(opt.sparse_sieve || opt.pstart > 0 || opt.sieve_only || opt.pmax_auto)) {
                // as in the fixed-N mode: a file of survivors is tested directly (a deeper sieve: --pstart / --sieve-only)
                if (!opt.pm1_only || opt.detail)   // (P-1 alone: the list goes to P-1, not to a test)
                    std::cout << "[INFO] Bypassing GPU sieve. Directly loading candidates for primality test.\n";
                for (uint32_t n_val : loaded_ns)
                    if (n_val >= opt.n_start && n_val <= opt.n_end) final_survivors_n.push_back(n_val);
                drop_already_tested(final_survivors_n, [&](uint32_t n_val) { return kn_key(opt.k_start, n_val); });
            }
            else {
                auto t_sieve_0 = std::chrono::high_resolution_clock::now();
                if (opt.pmax_auto) {   // the test time at the N two thirds into the range
                    const unsigned n_t = opt.n_start + (unsigned)((uint64_t)(opt.n_end - opt.n_start) * 2 / 3);
                    const size_t s0 = loaded_ns.empty() ? (size_t)(opt.n_end - opt.n_start + 1) : loaded_ns.size();
                    const double t = auto_test_secs(opt, n_t, opt.k_start, s0);
                    if (t <= 0) return 1;
                    final_survivors_n = loaded_ns;
                    const uint64_t p = sieve_auto_depth(auto_start(opt, depth), s0, t, [&](uint64_t lo, uint64_t hi) {
                        final_survivors_n = execute_n_range_streaming_sieve(opt.k_start, opt.n_start, opt.n_end, lo, hi,
                                                                            final_survivors_n);
                        std::vector<std::pair<uint64_t, unsigned>> kn;
                        for (uint32_t n_val : final_survivors_n) kn.emplace_back(opt.k_start, n_val);
                        save_auto_step(opt.out_sieve, kn, hi);
                        return final_survivors_n.size();
                    });
                    depth = depth_str(p);
                }
                else {
                    final_survivors_n = execute_n_range_streaming_sieve(opt.k_start, opt.n_start, opt.n_end, opt.pstart, opt.pmax, loaded_ns);
                    depth = depth_str(opt.pmax);
                }
                auto t_sieve_1 = std::chrono::high_resolution_clock::now();
                std::cout << "[DONE] Sieve time: " << std::chrono::duration<double>(t_sieve_1 - t_sieve_0).count() << " s\n";
            }
        }

        if (!opt.out_sieve.empty() && !final_survivors_n.empty()) {
            std::vector<std::pair<uint64_t, unsigned>> kn;
            for (uint32_t n_val : final_survivors_n) kn.emplace_back(opt.k_start, n_val);
            write_abc_list(opt.out_sieve, kn, depth);
        }

        if (opt.sieve_only) {
            std::cout << "[INFO] The --sieve-only flag is active. Stopping before the primality test.\n";
            return 0;
        }

        // We throw each surviving N as a separate, clean PROTH_SINGLE task
        for (uint32_t n_val : final_survivors_n) {
            Task t;
            t.type = TaskType::PROTH_SINGLE;
            t.n = n_val;
            t.k = opt.k_start;
            t.report_step = opt.report_step;
            tasks.push_back(std::move(t));
        }
    }
    else {
        // ==========================================
        // FIXED N, RANGE OF K
        // ==========================================
        std::vector<uint64_t> final_survivors;

        if (!opt.in_file.empty()) {
            std::vector<uint64_t> loaded_ks = load_survivors_from_file(opt.in_file, opt.n_pow2, &depth);
            if (opt.sparse_sieve || opt.pstart > 0 || opt.sieve_only || opt.pmax_auto) {
                auto t_sieve_0 = std::chrono::high_resolution_clock::now();
                if (!loaded_ks.empty() && opt.pmax_auto) {
                    const double t = auto_test_secs(opt, opt.n_pow2, *std::max_element(loaded_ks.begin(), loaded_ks.end()),
                                                    loaded_ks.size());
                    if (t <= 0) return 1;
                    final_survivors = loaded_ks;
                    const uint64_t p = sieve_auto_depth(auto_start(opt, depth), loaded_ks.size(), t, [&](uint64_t lo, uint64_t hi) {
                        final_survivors = execute_sparse_streaming_sieve(final_survivors, opt.n_pow2, lo, hi);
                        std::vector<std::pair<uint64_t, unsigned>> kn;
                        for (uint64_t k : final_survivors) kn.emplace_back(k, opt.n_pow2);
                        save_auto_step(opt.out_sieve, kn, hi);
                        return final_survivors.size();
                    });
                    depth = depth_str(p);
                }
                else if (!loaded_ks.empty()) {
                    final_survivors = execute_sparse_streaming_sieve(loaded_ks, opt.n_pow2, opt.pstart, opt.pmax);
                    depth = depth_str(opt.pmax);
                }
                auto t_sieve_1 = std::chrono::high_resolution_clock::now();
                std::cout << "[DONE] Sparse Sieve time: " << std::chrono::duration<double>(t_sieve_1 - t_sieve_0).count() << " s\n";
            }
            else {
                if (!opt.pm1_only || opt.detail)   // (P-1 alone: the list goes to P-1, not to a test)
                    std::cout << "[INFO] Bypassing GPU sieve. Directly loading candidates for primality test.\n";
                final_survivors = loaded_ks;
                drop_already_tested(final_survivors, [&](uint64_t k) { return kn_key(k, opt.n_pow2); });
            }
        }
        else if (opt.k_start == opt.k_end) {
            Task t;
            t.type = TaskType::PROTH_SINGLE;
            t.n = opt.n_pow2;
            t.k = opt.k_start;
            t.report_step = opt.report_step;
            tasks.push_back(std::move(t));
        }
        else {
            auto t_sieve_0 = std::chrono::high_resolution_clock::now();
            if (opt.pmax_auto) {   // the first step sieves the whole range of k from 0, the next ones the survivors
                const size_t s0 = (size_t)((opt.k_end - opt.k_start) / 2 + 1);
                const double t = auto_test_secs(opt, opt.n_pow2, opt.k_end, s0);
                if (t <= 0) return 1;
                bool first = true;
                const uint64_t p = sieve_auto_depth(0, s0, t, [&](uint64_t lo, uint64_t hi) {
                    final_survivors = first ? execute_full_streaming_sieve(opt.k_start, opt.k_end, opt.n_pow2, hi)
                                            : execute_sparse_streaming_sieve(final_survivors, opt.n_pow2, lo, hi);
                    first = false;
                    std::vector<std::pair<uint64_t, unsigned>> kn;
                    for (uint64_t k : final_survivors) kn.emplace_back(k, opt.n_pow2);
                    save_auto_step(opt.out_sieve, kn, hi);
                    return final_survivors.size();
                });
                depth = depth_str(p);
            }
            else {
                final_survivors = execute_full_streaming_sieve(opt.k_start, opt.k_end, opt.n_pow2, opt.pmax);
                depth = depth_str(opt.pmax);
            }
            auto t_sieve_1 = std::chrono::high_resolution_clock::now();
            std::cout << "[DONE] Sieve time: " << std::chrono::duration<double>(t_sieve_1 - t_sieve_0).count() << " s\n";
        }

        if (!opt.out_sieve.empty() && !final_survivors.empty()) {
            std::vector<std::pair<uint64_t, unsigned>> kn;
            for (uint64_t k : final_survivors) kn.emplace_back(k, opt.n_pow2);
            write_abc_list(opt.out_sieve, kn, depth);
        }

        if (opt.sieve_only) return 0;

        if (!final_survivors.empty()) {
            build_proth_ff_tasks_for_range(opt.n_pow2, final_survivors, concurrent_tasks, tasks, opt.report_step);
        }
    }

    // ==========================================
    // COMMON DISPATCH (primality tests)
    // ==========================================
    if (tasks.empty()) {
        std::cout << "[INFO] No candidates survived the sieve. Finishing." << std::endl;
        return 0;
    }

    if (opt.tune) return tune_configs(tasks, opt.tune_secs, opt.tune_all);   // measure the CPU splits, test nothing

    // Proth's theorem proves primality only for k < 2^n; for a larger k a "prime" result is a probable prime
    {
        size_t big_k = 0;
        std::string example;
        auto note = [&](uint64_t k, unsigned n) {
            if (n < 64 && (k >> n) != 0) {
                if (big_k++ == 0) example = std::to_string(k) + "*2^" + std::to_string(n) + "+1";
            }
        };
        for (const Task& t : tasks) {
            if (t.type == TaskType::PROTH_BATCH) { for (const uint64_t kk : t.k_list) note(kk, t.n); }
            else note(t.k, t.n);
        }
        if (big_k > 0)
            std::cout << "[WARN] " << big_k << " candidate(s) with k >= 2^n (e.g. " << example << "): Proth's theorem does "
                      << "not apply, a \"prime\" result there is only a probable prime\n";
    }

    // In-place progress line only in a terminal and with one candidate at a time (several workers would overwrite it)
    size_t total_cands = 0;
    for (const Task& t : tasks) total_cands += (t.type == TaskType::PROTH_BATCH) ? t.k_list.size() : 1;
    // --gpu: the card is one more worker and the queue holds single candidates (dispatch)
    // --gpu-only: the card alone - how many at once: gpu_streams_auto (a quick test of 1, 2, ... at once before a batch),
    // with the n and k of dispatch (the largest of all tasks), which then takes the kept result
    unsigned gpu_n = 0;
    uint64_t gpu_k = 3;
    for (const Task& t : tasks) {
        gpu_n = std::max(gpu_n, t.n);
        if (t.type == TaskType::PROTH_BATCH) { for (const uint64_t kk : t.k_list) gpu_k = std::max(gpu_k, kk); }
        else gpu_k = std::max(gpu_k, t.k);
    }
    const size_t gpu_at_once = opt.gpu_only && !tasks.empty()
        ? std::max<size_t>(1, std::min<size_t>((size_t)gpu_streams_auto(gpu_n, gpu_k, total_cands), total_cands)) : 0;
    g_stdout_tty = (isatty(STDOUT_FILENO) != 0);
    g_progress_tty = g_stdout_tty && (opt.gpu_only ? gpu_at_once == 1
                                      : opt.gpu ? total_cands == 1 : (concurrent_tasks == 1 || tasks.size() == 1));

    const size_t at_once = opt.gpu_only ? 0 : std::min<size_t>((size_t)concurrent_tasks, opt.gpu ? total_cands : tasks.size());
    // Several workers and many candidates: one shared batch progress line (unless --report is given)
    g_batch_total = total_cands;
    // Squarings of the whole batch (n - 1 per candidate) for the batch ETA, minus those already in checkpoints: a test
    // resumed at iteration i adds only its new squarings to the count.
    g_batch_total_iters = 0;
    g_batch_full_iters = 0;
    auto add_cand = [&](uint64_t k, unsigned n) {
        if (factor_mode) {   // P-1 / ECM alone: their work units, none for a candidate already done with these bounds
            if (!pm1_done_before(k, n)) g_batch_total_iters += pm1_units();
            if (!ecm_done_before(k, n)) g_batch_total_iters += ecm_units();
            g_batch_full_iters += pm1_units() + ecm_units();
            return;
        }
        const unsigned long long it = n > 0 ? n - 1 : 0;
        const unsigned long long ck = checkpoint_iteration("check_k" + std::to_string(k) + "_n" + std::to_string(n) + ".bin");
        g_batch_total_iters += (ck < it) ? it - ck : it;
        g_batch_full_iters += it;
    };
    for (const Task& t : tasks) {
        if (t.type == TaskType::PROTH_BATCH) { for (const uint64_t k : t.k_list) add_cand(k, t.n); }
        else add_cand(t.k, t.n);
    }
    g_batch_agg = g_progress && (opt.gpu_only ? gpu_at_once : at_once + (opt.gpu ? 1 : 0)) > 1 && total_cands > 1;
    batch_progress_start();   // also one at a time: elapsed / total ETA on the live line
    if (opt.gpu_only)
        std::cout << "\n  Starting "
                  << (!factor_mode ? "Proth Test" : opt.pm1_b1 && opt.ecm_b1 ? "P-1 + ECM" : opt.ecm_b1 ? "ECM" : "P-1") << ": "
                  << total_cands << " candidate(s), "
                  << gpu_at_once << " at once on the GPU" << std::endl;
    else
        std::cout << "\n  Starting Proth Test: " << total_cands << " candidate(s) in " << tasks.size()
                  << " task(s), " << at_once << " at once x " << threads_per_task << " thread(s)" << (opt.gpu ? " + GPU" : "")
                  << std::endl;
    {   // more compute threads than CPUs: they take turns on the cores and every test runs much slower
        cpu_set_t allowed;
        const size_t cpus = (sched_getaffinity(0, sizeof(allowed), &allowed) == 0) ? (size_t)CPU_COUNT(&allowed) : 0;
        if (cpus > 0 && at_once * (size_t)threads_per_task > cpus)
            std::cout << "[WARN] " << at_once << " x " << threads_per_task << " = " << at_once * threads_per_task
                      << " threads on " << cpus << " CPU(s): slower. Choose --workers W --threads T with W x T <= "
                      << cpus << std::endl;
    }

    auto t_calc_0 = std::chrono::steady_clock::now();
    dispatch(tasks, concurrent_tasks, threads_per_task, opt.pin, opt.gpu, opt.gpu_only);
    auto t_calc_1 = std::chrono::steady_clock::now();

    double total_seconds = std::chrono::duration<double>(t_calc_1 - t_calc_0).count();

    std::cout << "\nCalculations finished." << std::endl;
    std::cout << "Total computation time: " << std::fixed << std::setprecision(2) << total_seconds << " s" << std::endl;

    return 0;
}


int main(int argc, char** argv) {
    // OpenMP thread-binding variables in the environment (e.g. set by a Docker image) pin every thread that enters a
    // parallel region to the first "place" (core 0 = CPUs {0,12}): all batch-mode workers then ran on one core
    // (~20x slower). OpenMP reads them before main(), so we remove them and re-execute the program.
    // LOTR_KEEP_OMP_BIND=1 keeps them unchanged.
    if (std::getenv("LOTR_KEEP_OMP_BIND") == nullptr && std::getenv("LOTR_OMP_REEXEC") == nullptr &&
        (std::getenv("OMP_PROC_BIND") || std::getenv("OMP_PLACES") || std::getenv("GOMP_CPU_AFFINITY"))) {
        // OpenMP has already pinned the main thread (when the library was loaded) and the CPU mask survives execv.
        // The original CPU set (e.g. from taskset) = union of all OpenMP places - restore it before execv.
        const int np = omp_get_num_places();
        if (np > 0) {
            cpu_set_t all;
            CPU_ZERO(&all);
            for (int p = 0; p < np; ++p) {
                const int cnt = omp_get_place_num_procs(p);
                if (cnt <= 0) continue;
                std::vector<int> ids((size_t)cnt);
                omp_get_place_proc_ids(p, ids.data());
                for (int id : ids) if (id >= 0 && id < CPU_SETSIZE) CPU_SET(id, &all);
            }
            if (CPU_COUNT(&all) > 0) sched_setaffinity(0, sizeof(cpu_set_t), &all);
        }
        unsetenv("OMP_PROC_BIND");
        unsetenv("OMP_PLACES");
        unsetenv("GOMP_CPU_AFFINITY");
        setenv("LOTR_OMP_REEXEC", "1", 1);   // guard against an exec loop
        execv("/proc/self/exe", argv);
        // if execv fails we simply continue (with pinning)
    }

    capture_process_affinity();   // before any OpenMP/CUDA activity (see dcore.cpp)
    if (std::getenv("LOTR_KBENCH") != nullptr) {   // FFT kernel microbenchmark only
        fft_kernel_bench();
        return 0;
    }
#ifndef LOTR_GPU_ONLY
    if (!check_avx512_support()) {
        std::cerr << "[ERROR] this CPU has no AVX-512: ProthLogic needs AVX-512 F/DQ/VBMI/IFMA\n"
                  << "        (sieve and tests on the NVIDIA card only: ./build.sh gpu)\n";
        return 1;
    }
#endif

    if (argc <= 1) {
        std::cout << "Usage: prothlogic --in-file file.txt   k and N from the file (lines: k 2 n 1)\n"
                  << "       prothlogic \"k*2^n+1\"           one candidate, e.g. prothlogic \"25902068371*2^4000168+1\"\n"
                  << "       prothlogic --n <N> --k <k>      one candidate k*2^n+1 (same as above)\n"
                  << "       prothlogic --n <N> --k <a>-<b>  fixed N, every k from a to b [--pmax P] [--in-file file.txt]\n"
                  << "       prothlogic --k <k> --n <a>-<b>  fixed k, every N from a to b [--pmax P] [--in-file file.txt]\n"
                  << "                     (numbers as 5000000 or 5e6; the older --k-start/--k-end, --n-start/--n-end work too)\n"
                  << "       [--pmax auto [--test-secs S]]  the GPU sieve stops where removing one more candidate costs\n"
                  << "                     more than one test (measured on the card at the N two thirds into the range)\n"
                  << "       [--workers W] candidates tested at once (default: automatic)\n"
                  << "       [--threads T] threads per candidate (default 1)\n"
                  << "       [--detail]    calibration, FFT engine, speed estimate, Max Err every 25%\n"
                  << "       [--report N]  classic [STEP] lines every N% (benchmarks), no live progress line\n"
                  << "       [--tune [--tune-secs S]]  measure workers x threads splits for these candidates, test nothing\n"
                  << "       [--tune-all]  as --tune, also the splits that leave cores free (e.g. 10 x 1, 2 x 4)\n"
                  << "       [--pin]       pin each worker and its threads to their CPUs (one CCD per worker when it fits)\n"
                  << "       [--gpu]       the NVIDIA card tests candidates too (one more worker on the same queue)\n"
                  << "       [--gpu-only]  only the card tests (no CPU workers; e.g. taskset -c 11,23 next to CPU tests)\n"
                  << "       [--pm1 B1 [--pm1-b2 B2]]  P-1 factoring on the card before each test (e.g. --pm1 1e6; B2 = 30 x B1)\n"
                  << "       [--pm1-only]  with --pm1: only P-1 (factors), no Proth tests\n"
                  << "       [--ecm B1 [--ecm-b2 B2] [--ecm-curves C]]  ECM on the card before each test, after P-1\n"
                  << "                     (e.g. --ecm 11000; B2 = 100 x B1, 40 curves)\n"
                  << "       [--ecm-only]  with --ecm (and --pm1): only factoring, no Proth tests\n"
                  << "       [--sieve-cpu T]  sieve the --in-file list on T CPU threads (0: all but 2), no card; N close\n"
                  << "                     together, --pstart >= 2^20 (e.g. --pstart 1e16 --pmax 2e16 --sieve-only --sieve-cpu 34)\n";
#ifdef LOTR_GPU_ONLY
        std::cout << "  GPU-only build (./build.sh gpu): the card sieves and tests (always --gpu-only), no --tune\n";
#endif
        return 0;
    }

    ProthOptions opt;
    if (!parse_args_proth(argc, argv, opt)) return 1;
#ifdef LOTR_GPU_ONLY
    // GPU-only build (./build.sh gpu for CPUs without AVX-512): no CPU engine, the card sieves and tests
    if (opt.tune) {
        std::cerr << "[ERROR] --tune measures the CPU engine, which this GPU-only build (./build.sh gpu) does not have\n";
        return 1;
    }
    opt.gpu = opt.gpu_only = true;
#endif

    // Output: --report N = classic [STEP] lines every N % (benchmarks); without it a single progress line,
    // and with --detail additionally [STEP] lines with Max Err every 25 %.
    g_detail = opt.detail;
    g_primes_file = opt.out_primes;
    g_progress = (opt.report_step <= 0);
    if (opt.report_step <= 0) opt.report_step = opt.detail ? 25 : 0;


    if (!opt.in_file.empty() && opt.n_pow2 == 0 && opt.n_start == 0 && !detect_file_mode(opt)) return 1;
    if (opt.n_pow2 == 0 && opt.n_start == 0 && opt.file_pairs.empty()) {
        std::cerr << "[ERROR] Missing required parameter --n (one N or a range, e.g. --n 5000000-20000000) or --in-file"
                  << std::endl;
        return 1;
    }
    if (opt.in_file.empty() && opt.k_start == 0) {
        std::cerr << "[ERROR] Missing required parameter --k (one k or a range, e.g. --k 1-1000000), unless --in-file is used"
                  << std::endl;
        return 1;
    }

    if (opt.k_end < opt.k_start) opt.k_end = opt.k_start;
    if (opt.n_end < opt.n_start) opt.n_end = opt.n_start;

    // a range of k and a range of N at once: no such mode (one of them is fixed; any pairs: a file)
    if (opt.n_start > 0 && opt.k_start != opt.k_end) {
        std::cerr << "[ERROR] A range of k and a range of N together are not supported: fix one of them\n"
                  << "        (--n N --k A-B or --k K --n A-B), or list the (k, n) pairs in a file for --in-file\n";
        return 1;
    }

    if (opt.pmax_auto) {
        if (opt.sieve_cpu >= 0) {
            std::cerr << "[ERROR] --pmax auto steers the GPU sieve; --sieve-cpu needs --pstart P0 --pmax P1\n";
            return 1;
        }
        if (opt.pm1_only) {
            std::cerr << "[ERROR] --pmax auto compares the sieve with the Proth test: not with --pm1-only / --ecm-only\n";
            return 1;
        }
        if (!opt.gpu && opt.test_secs <= 0) {
            std::cerr << "[ERROR] --pmax auto measures one test on the card: add --gpu-only (or --gpu), or give the time of\n"
                      << "        one test with --test-secs S (e.g. a CPU test: the seconds of one candidate)\n";
            return 1;
        }
    }
    else if (opt.test_secs > 0) std::cout << "[INFO] --test-secs is used only with --pmax auto\n";

    return run_proth(opt);
}