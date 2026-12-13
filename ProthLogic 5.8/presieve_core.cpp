// Copyright (C) Damian Koba.
// SPDX-License-Identifier: GPL-3.0-or-later

#include "presieve_core.h"
#include "gpu_engine.h"
#include <algorithm>
#include <cmath>
#include <vector>
#include <cstdint>
#include <iostream>
#include <fstream>
#include <string>
#include <chrono>
#include <cstdio>
#include <cstdlib>

// The sieve rate: the primes checked (gpu_sieve_primes_tested: every prime of the batches, from window generation to the
// check) per second of the whole sieve loop
static double sieve_secs(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}
static void sieve_progress(const char* tag, uint64_t p, std::chrono::steady_clock::time_point t0) {
    const double s = sieve_secs(t0);
    std::printf("\r[%s] Processed to P = %llu... (%.2f M p/s)", tag, (unsigned long long)p,
                s > 0 ? (double)gpu_sieve_primes_tested() / s / 1e6 : 0.0);
    std::fflush(stdout);
}
// LOTR_SIEVE_PLIM=B (the list sieves only, the direct check t = -2^(-n) mod q): the windows are sieved by the primes up
// to B alone, so the numbers checked are the primes and the composites q without a factor up to B (~1.4x as many at
// B = 1e6), for much less window generation (the primes from B to sqrt(P) mark nothing). The result is the same list: a
// prime factor r of such a q is either below the start of the sieve (a candidate it divides was removed before) or in
// the range, where it is checked itself; and q | k 2^n + 1 is a true factor. Not for the BSGS over n (its filters take
// the order of 2 mod p, which needs p prime). Returns how many of the small primes to sieve the windows with.
// Default B = 3e5 (measured on a list of 1171 candidates of ~41M digits at 1e15, RTX 5080: all primes 88.9 s, 1e7 86.2, 3e6 82.9, 1e6 79.7,
// 3e5 76.2 s, the same list); LOTR_SIEVE_PLIM=0: all the primes up to sqrt(Pmax). The full sieve of a range of k (fixed
// n) takes it too: its check marks k = -2^(-n) mod q, a true factor for any q.
static size_t sieve_plim_count(const std::vector<uint64_t>& small_primes) {
    double b = 3e5;
    const char* e = std::getenv("LOTR_SIEVE_PLIM");
    if (e) b = std::strtod(e, nullptr);
    if (!(b >= 1000.0)) return small_primes.size();
    const size_t c = (size_t)(std::upper_bound(small_primes.begin(), small_primes.end(), (uint64_t)b) - small_primes.begin());
    if (e)
        std::printf("[SIEVE] LOTR_SIEVE_PLIM=%.3g: the windows sieved by %zu of the %zu primes up to sqrt(Pmax)\n", b, c,
                    small_primes.size());
    std::fflush(stdout);
    return c;
}

static bool g_quiet = false;
void presieve_set_quiet(bool quiet) { g_quiet = quiet; }
// the end of a sieve run: a new line after the progress line, or (quiet) the progress line cleared
static void sieve_end_live() {
    if (g_quiet) std::printf("\r%-90s\r", "");
    else std::printf("\n");
    std::fflush(stdout);
}

static void sieve_rate_done(std::chrono::steady_clock::time_point t0) {
    if (g_quiet) return;
    const double s = sieve_secs(t0);
    const uint64_t np = gpu_sieve_primes_tested();
    std::printf("[RATE] %llu primes checked in %.1f s = %.2f M p/s\n", (unsigned long long)np, s, s > 0 ? (double)np / s / 1e6 : 0.0);
}

// =========================================================================
// FULL SIEVE (ZERO-COPY OFFLOAD)
// =========================================================================
std::vector<uint64_t> execute_full_streaming_sieve(
    uint64_t k_start,
    uint64_t k_end_inclusive,
    unsigned n_pow2,
    uint64_t pmax)
{
    if (k_end_inclusive < k_start) return {};
    size_t range_size = k_end_inclusive - k_start + 1;

    
    uint64_t sqrt_pmax = (uint64_t)std::sqrt(pmax);
    std::vector<bool> is_prime_small(sqrt_pmax + 1, true);
    is_prime_small[0] = is_prime_small[1] = false;
    for (uint64_t i = 2; i * i <= sqrt_pmax; ++i) {
        if (is_prime_small[i]) {
            for (uint64_t j = i * i; j <= sqrt_pmax; j += i) is_prime_small[j] = false;
        }
    }
    std::vector<uint64_t> small_primes;
    for (uint64_t i = 2; i <= sqrt_pmax; ++i) {
        if (is_prime_small[i]) small_primes.push_back(i);
    }

    
    uint64_t WINDOW_SIZE = 512000000ULL;
    uint64_t MAX_BATCH = 150000000;

    init_gpu_sieve(range_size, MAX_BATCH);;
    load_small_primes_to_gpu(small_primes.data(), small_primes.size());
    if (!g_quiet) std::cout << "Starting ZCSieve GPU for Pmax=" << pmax << "..." << std::endl;
    const auto t_rate = std::chrono::steady_clock::now();
    const size_t nsieve = sieve_plim_count(small_primes);

    for (uint64_t window_start = 0; window_start <= pmax; window_start += WINDOW_SIZE) {

        uint64_t current_window_size = WINDOW_SIZE;
        if (window_start + WINDOW_SIZE > pmax) {
            current_window_size = pmax - window_start + 1;
        }

        generate_sieve_window_on_gpu_vram(
            window_start,
            current_window_size,
            nsieve
        );

        int current_batch_size = extract_primes_on_gpu(window_start, current_window_size, pmax);

        // Flush the batch when the buffer approaches its limit (100M of MAX_BATCH) or at the last window
        // (a lower threshold of 25M lost the ends of windows).
        if (current_batch_size >= 100000000 || window_start + WINDOW_SIZE > pmax) {
            process_prime_batch_gpu_from_vram(n_pow2, k_start, k_end_inclusive);
            sieve_progress("STREAM", std::min<uint64_t>(window_start + current_window_size, pmax), t_rate);
        }
    }


    flush_prime_batch_gpu_from_vram(n_pow2, k_start, k_end_inclusive);

    sieve_end_live();
    if (!g_quiet) std::cout << "[STREAM] Candidate screening has been completed!" << std::endl;
    sieve_rate_done(t_rate);

    
    std::vector<uint8_t> h_is_candidate(range_size);
    finalize_gpu_sieve(h_is_candidate.data());

    std::vector<uint64_t> ks;
    ks.reserve(1000);
    for (size_t i = 0; i < range_size; ++i) {
        uint64_t k = k_start + i;
        if ((k & 1ull) != 0 && h_is_candidate[i] == 1) {
            ks.push_back(k);
        }
    }

    if (!g_quiet) std::cout << "[DONE] Candidates after sieve " << ks.size() << " of " << range_size << std::endl;
    return ks;
}

// =========================================================================
// SIEVE (ZERO-COPY OFFLOAD)
// =========================================================================
std::vector<uint64_t> execute_sparse_streaming_sieve(
    const std::vector<uint64_t>& input_ks,
    unsigned n_pow2,
    uint64_t pstart,
    uint64_t pmax)
{
    if (input_ks.empty()) return {};
    uint32_t num_ks = input_ks.size();

    // 1. Mini-sieve on CPU for small primes
    uint64_t sqrt_pmax = (uint64_t)std::sqrt(pmax);
    std::vector<bool> is_prime_small(sqrt_pmax + 1, true);
    is_prime_small[0] = is_prime_small[1] = false;
    for (uint64_t i = 2; i * i <= sqrt_pmax; ++i) {
        if (is_prime_small[i]) {
            for (uint64_t j = i * i; j <= sqrt_pmax; j += i) is_prime_small[j] = false;
        }
    }
    std::vector<uint64_t> small_primes;
    for (uint64_t i = 2; i <= sqrt_pmax; ++i) {
        if (is_prime_small[i]) small_primes.push_back(i);
    }

    load_small_primes_to_gpu(small_primes.data(), small_primes.size());
    

    uint64_t WINDOW_SIZE = 512000000ULL;
    uint64_t MAX_BATCH = 150000000;
    init_sparse_gpu_sieve(input_ks.data(), num_ks, MAX_BATCH);

   
    

    if (!g_quiet)
        std::cout << "Starting ZCSieve GPU for " << num_ks << " candidates, from P=" << pstart << " to Pmax=" << pmax << "..."
                  << std::endl;

    uint64_t current_pstart = (pstart % 2 == 0) ? pstart : pstart - 1;
    const size_t nsieve = sieve_plim_count(small_primes);

    for (uint64_t win_start = current_pstart; win_start < pmax; win_start += WINDOW_SIZE) {
        uint64_t current_window = std::min(WINDOW_SIZE, pmax - win_start);


        generate_sieve_window_on_gpu_vram(
            win_start,
            current_window,
            nsieve
        );

        int current_batch_size = extract_sparse_primes_on_gpu(win_start, current_window, pmax);

        
        if (current_batch_size >= 100000000) {
            process_sparse_prime_batch_gpu_from_vram(n_pow2);
            std::cout << "\r[SPARSE STREAM] Processed to P = " << std::min<uint64_t>(win_start + current_window, pmax) << "..." << std::flush;
        }
    }

    
    flush_sparse_prime_batch_gpu_from_vram(n_pow2);

    sieve_end_live();
    if (!g_quiet) std::cout << "[SPARSE STREAM] The list check has been completed!" << std::endl;


    std::vector<uint8_t> h_is_active(num_ks);
    finalize_sparse_gpu_sieve(h_is_active.data());

    std::vector<uint64_t> surviving_ks;
    for (uint32_t i = 0; i < num_ks; ++i) {
        if (h_is_active[i] == 1) {
            surviving_ks.push_back(input_ks[i]);
        }
    }

    if (!g_quiet) std::cout << "[SPARSE DONE] Candidates after sieve: " << surviving_ks.size() << " of " << num_ks << std::endl;
    return surviving_ks;
}

// =========================================================================
// SPARSE SIEVE OF (k, n) PAIRS WITH SEVERAL n (ZERO-COPY OFFLOAD)
// =========================================================================
std::vector<std::pair<uint64_t, unsigned>> execute_sparse_multi_streaming_sieve(
    const std::vector<std::pair<uint64_t, unsigned>>& pairs,
    uint64_t pstart,
    uint64_t pmax)
{
    if (pairs.empty()) return {};
    const uint32_t num = (uint32_t)pairs.size();
    std::vector<uint64_t> ks(num);
    std::vector<uint32_t> ns(num);
    for (uint32_t i = 0; i < num; ++i) { ks[i] = pairs[i].first; ns[i] = pairs[i].second; }

    uint64_t sqrt_pmax = (uint64_t)std::sqrt(pmax);
    std::vector<bool> is_prime_small(sqrt_pmax + 1, true);
    is_prime_small[0] = is_prime_small[1] = false;
    for (uint64_t i = 2; i * i <= sqrt_pmax; ++i) {
        if (is_prime_small[i]) {
            for (uint64_t j = i * i; j <= sqrt_pmax; j += i) is_prime_small[j] = false;
        }
    }
    std::vector<uint64_t> small_primes;
    for (uint64_t i = 2; i <= sqrt_pmax; ++i) {
        if (is_prime_small[i]) small_primes.push_back(i);
    }
    load_small_primes_to_gpu(small_primes.data(), small_primes.size());

    const uint64_t WINDOW_SIZE = 512000000ULL;
    const uint64_t MAX_BATCH = 150000000;
    const uint32_t nseg = init_sparse_multi_gpu_sieve(ks.data(), ns.data(), num, MAX_BATCH);

    if (!g_quiet)
    std::cout << "Starting ZCSieve GPU for " << num << " candidates with " << nseg << " different N, from P=" << pstart
              << " to Pmax=" << pmax << "..." << std::endl;

    const uint64_t current_pstart = (pstart % 2 == 0) ? pstart : pstart - 1;
    const size_t nsieve = sieve_plim_count(small_primes);
    for (uint64_t win_start = current_pstart; win_start < pmax; win_start += WINDOW_SIZE) {
        const uint64_t current_window = std::min(WINDOW_SIZE, pmax - win_start);
        generate_sieve_window_on_gpu_vram(win_start, current_window, nsieve);
        const int current_batch_size = extract_sparse_primes_on_gpu(win_start, current_window, pmax);
        if (current_batch_size >= 100000000) {
            process_sparse_multi_prime_batch_gpu_from_vram();
            std::cout << "\r[SPARSE STREAM] Processed to P = " << std::min<uint64_t>(win_start + current_window, pmax) << "..." << std::flush;
        }
    }
    process_sparse_multi_prime_batch_gpu_from_vram();
    sieve_end_live();
    if (!g_quiet) std::cout << "[SPARSE STREAM] The list check has been completed!" << std::endl;

    std::vector<uint8_t> h_is_active(num);
    finalize_sparse_multi_gpu_sieve(h_is_active.data());

    std::vector<std::pair<uint64_t, unsigned>> surviving;
    for (uint32_t i = 0; i < num; ++i)
        if (h_is_active[i] == 1) surviving.push_back(pairs[i]);
    if (!g_quiet) std::cout << "[SPARSE DONE] Candidates after sieve: " << surviving.size() << " of " << num << std::endl;
    return surviving;
}

// =========================================================================
// SIEVE FOR N RANGE (FIXED K) (ZERO-COPY OFFLOAD)
// =========================================================================
std::vector<uint32_t> execute_n_range_streaming_sieve(
    uint64_t k_val,
    uint32_t n_start,
    uint32_t n_end_inclusive,
    uint64_t pstart,
    uint64_t pmax,
    const std::vector<uint32_t>& input_ns)
{
    if (n_end_inclusive < n_start) return {};
    size_t range_size = n_end_inclusive - n_start + 1;

    uint64_t sqrt_pmax = (uint64_t)std::sqrt(pmax);
    std::vector<bool> is_prime_small(sqrt_pmax + 1, true);
    is_prime_small[0] = is_prime_small[1] = false;
    for (uint64_t i = 2; i * i <= sqrt_pmax; ++i) {
        if (is_prime_small[i]) {
            for (uint64_t j = i * i; j <= sqrt_pmax; j += i) is_prime_small[j] = false;
        }
    }
    std::vector<uint64_t> small_primes;
    for (uint64_t i = 2; i <= sqrt_pmax; ++i) {
        if (is_prime_small[i]) small_primes.push_back(i);
    }

    uint64_t WINDOW_SIZE = 512000000ULL;
    uint64_t MAX_BATCH = 150000000;

    init_gpu_sieve(range_size, MAX_BATCH);

    // --- RESTORE SAVED STATE (sparse mask of N values loaded from file) ---
    if (!input_ns.empty()) {
        std::vector<uint8_t> initial_mask(range_size, 0);
        for (uint32_t n_val : input_ns) {
            if (n_val >= n_start && n_val <= n_end_inclusive) {
                initial_mask[n_val - n_start] = 1;
            }
        }
        set_gpu_sieve_mask(initial_mask.data(), range_size);
    }

    load_small_primes_to_gpu(small_primes.data(), small_primes.size());
    if (!g_quiet)
        std::cout << "Starting ZCSieve GPU for N=" << n_start << ".." << n_end_inclusive << " (k=" << k_val << "), from P="
                  << pstart << " to Pmax=" << pmax << "..." << std::endl;

    uint64_t current_pstart = (pstart % 2 == 0) ? pstart : pstart - 1;
    const auto t_rate = std::chrono::steady_clock::now();

    for (uint64_t window_start = current_pstart; window_start <= pmax; window_start += WINDOW_SIZE) {

        uint64_t current_window_size = WINDOW_SIZE;
        if (window_start + WINDOW_SIZE > pmax) {
            current_window_size = pmax - window_start + 1;
        }

        generate_sieve_window_on_gpu_vram(
            window_start,
            current_window_size,
            small_primes.size()
        );

        int current_batch_size = extract_primes_on_gpu(window_start, current_window_size, pmax);

        // Flush the batch when the buffer approaches its limit or PMAX has been reached.
        if (current_batch_size >= 100000000 || window_start + WINDOW_SIZE > pmax) {
            process_prime_batch_gpu_for_n_range(k_val, n_start, n_end_inclusive);
            sieve_progress("STREAM", std::min<uint64_t>(window_start + current_window_size, pmax), t_rate);
        }
    }

    flush_prime_batch_gpu_for_n_range(k_val, n_start, n_end_inclusive);

    sieve_end_live();
    if (!g_quiet) std::cout << "[STREAM] N-Range screening has been completed!" << std::endl;
    sieve_rate_done(t_rate);

    std::vector<uint8_t> h_is_candidate(range_size);
    finalize_gpu_sieve(h_is_candidate.data());

    std::vector<uint32_t> surviving_ns;
    surviving_ns.reserve(100);
    for (size_t i = 0; i < range_size; ++i) {
        if (h_is_candidate[i] == 1) {
            surviving_ns.push_back(n_start + i);
        }
    }

    // "of": the candidates that went into the sieve - those loaded from the file (in the range), or the whole range
    size_t sieved_in = range_size;
    if (!input_ns.empty()) {
        std::vector<uint32_t> in_range;
        for (uint32_t n_val : input_ns)
            if (n_val >= n_start && n_val <= n_end_inclusive) in_range.push_back(n_val);
        std::sort(in_range.begin(), in_range.end());
        sieved_in = (size_t)(std::unique(in_range.begin(), in_range.end()) - in_range.begin());
    }
    if (!g_quiet) std::cout << "[DONE] Surviving Ns after sieve " << surviving_ns.size() << " of " << sieved_in << std::endl;
    return surviving_ns;
}