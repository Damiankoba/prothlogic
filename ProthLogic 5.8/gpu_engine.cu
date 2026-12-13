// Copyright (C) Damian Koba.
// SPDX-License-Identifier: GPL-3.0-or-later

#include "gpu_engine.h"
#include "log_config.h"
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <cstdint>
#include <iostream>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <chrono>
#include <cmath>

// The check kernels: 2^-n / 2^n powering without multiplications, O(1) k membership test.
// LOTR_SIEVE_PROFILE=1 prints sieve stage timings.
static const bool g_sieve_prof = (std::getenv("LOTR_SIEVE_PROFILE") != nullptr);
static double g_t_gen = 0.0, g_t_extract = 0.0, g_t_check = 0.0;   // stage times [s]: window / prime extraction / checking
static std::vector<uint32_t> g_sparse_perm;                         // sort permutation of k in the sparse sieve
static uint64_t g_sparse_kmin = 0, g_sparse_kmax = 0;

// Window generation: small primes (< SIEVE_TILE_PRIME_LIMIT) sieve tiles in shared memory,
// large ones - one warp per prime (atomicAnd in global memory).
#define SIEVE_TILE_WORDS 8192                          // 32 KB of shared memory per tile
#define SIEVE_TILE_BITS (SIEVE_TILE_WORDS * 32)        // 262144 bits = 524288 numbers
#define SIEVE_TILE_PRIME_LIMIT 65536
#define SIEVE_WARP_PRIME_LIMIT 8192                    // tile primes below it: one warp per prime (the lanes 32 p apart)
static uint32_t g_num_tile_primes = 0;                 // how many leading (sorted) primes go through the tiles
static uint32_t g_tile_w0 = 0, g_tile_c0 = 0;          // the first prime > 31 (after the wheel), the first >= SIEVE_WARP_PRIME_LIMIT
// LOTR_SIEVE_OLDGEN=1: the window generation and the prime extraction of the first version (a thread per prime in the tiles,
// a thread per bit in the extraction), for comparison
static const bool g_sieve_oldgen = (std::getenv("LOTR_SIEVE_OLDGEN") != nullptr);

struct SieveTimer {
    double& acc;
    std::chrono::high_resolution_clock::time_point t0;
    explicit SieveTimer(double& a) : acc(a), t0(std::chrono::high_resolution_clock::now()) {}
    ~SieveTimer() { acc += std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count(); }
};

static void sieve_prof_print(const char* what) {
    if (!g_sieve_prof) return;
    std::printf("\n[SIEVE-PROFILE %s] window generation=%.1f s  prime extraction=%.1f s  checking=%.1f s\n",
        what, g_t_gen, g_t_extract, g_t_check);
    g_t_gen = g_t_extract = g_t_check = 0.0;
}
static uint32_t* d_vram_bit_mask = nullptr;      
static uint64_t* d_internal_prime_batch = nullptr; 
static int* d_internal_prime_count = nullptr;      
static uint64_t* d_small_primes_vram = nullptr;
static uint8_t* d_is_candidate = nullptr;
static size_t current_range_size = 0;

static uint8_t* d_sparse_is_active = nullptr;
static uint64_t* d_sparse_ks = nullptr;
static uint32_t current_num_ks = 0;
static uint64_t current_allocated_window_size = 0;

static std::vector<uint64_t> g_small_primes_host;     // the same primes on the host: how many a window needs
extern "C" void load_small_primes_to_gpu(const uint64_t* small_primes, uint64_t num_small_primes) {
    g_small_primes_host.assign(small_primes, small_primes + num_small_primes);
    if (d_small_primes_vram != nullptr) {
        cudaFree(d_small_primes_vram);
    }
    cudaMalloc(&d_small_primes_vram, num_small_primes * sizeof(uint64_t));
    cudaMemcpy(d_small_primes_vram, small_primes, num_small_primes * sizeof(uint64_t), cudaMemcpyHostToDevice);
    g_num_tile_primes = 0;
    while (g_num_tile_primes < num_small_primes && small_primes[g_num_tile_primes] < SIEVE_TILE_PRIME_LIMIT) ++g_num_tile_primes;
    g_tile_w0 = 0;
    while (g_tile_w0 < g_num_tile_primes && small_primes[g_tile_w0] <= 31) ++g_tile_w0;
    g_tile_c0 = g_tile_w0;
    while (g_tile_c0 < g_num_tile_primes && small_primes[g_tile_c0] < SIEVE_WARP_PRIME_LIMIT) ++g_tile_c0;
}

// =========================================================================
// WINDOW GENERATION
// =========================================================================
// Small primes: a tile of SIEVE_TILE_BITS bits (odd numbers) in shared memory. Window bit i corresponds to
// the number window_start + 2*i + 1. Writes the WHOLE tile to global memory (no prior cudaMemset needed).
__global__ void mark_small_tiled_kernel(
    uint32_t* d_bitmask,
    uint64_t window_start,
    uint64_t window_size,
    const uint64_t* small_primes,
    uint32_t num_tile_primes)
{
    __shared__ uint32_t tile[SIEVE_TILE_WORDS];

    const uint64_t elements = window_size / 2;
    const uint64_t base_bit = (uint64_t)blockIdx.x * SIEVE_TILE_BITS;
    if (base_bit >= elements) return;
    const uint64_t rest = elements - base_bit;
    const uint32_t tile_bits = (uint32_t)(rest < (uint64_t)SIEVE_TILE_BITS ? rest : (uint64_t)SIEVE_TILE_BITS);
    const uint32_t tile_words = (tile_bits + 31) / 32;

    for (uint32_t i = threadIdx.x; i < SIEVE_TILE_WORDS; i += blockDim.x) tile[i] = 0xFFFFFFFFu;
    __syncthreads();

    const uint64_t X0 = window_start + 2 * base_bit + 1;      // number corresponding to bit 0 of the tile (odd)
    const uint64_t window_end = window_start + window_size;

    for (uint32_t pi = threadIdx.x; pi < num_tile_primes; pi += blockDim.x) {
        const uint64_t p = small_primes[pi];
        if (p < 3 || p * p >= window_end) continue;
        uint64_t m = ((X0 + p - 1) / p) * p;                   // first multiple >= X0
        if (m < p * p) m = p * p;
        if ((m & 1ULL) == 0) m += p;                           // odd multiples only
        for (uint64_t b = (m - X0) >> 1; b < tile_bits; b += p) {
            atomicAnd(&tile[b >> 5], ~(1u << (b & 31)));
        }
    }
    __syncthreads();

    for (uint32_t i = threadIdx.x; i < tile_words; i += blockDim.x) {
        d_bitmask[(base_bit >> 5) + i] = tile[i];
    }
}

// The same tile with the work spread evenly (the kernel above: a thread per prime, so the thread of p = 3 made ~87k
// serial steps a tile while its block waited; ~58% of the list sieve at 1e15 was window generation):
//  - the wheel 3 .. 31: every word starts as the mask of its numbers without these factors (the bits j = r, r + p, ...
//    with X0 + 64 i + 2 r = 0 mod p), no loop per prime. It also clears p itself, so the bits of 3 .. 31 are set back
//    when the tile holds them (the window from 0); a multiple p k with 3 <= k < p has a smaller prime factor q with
//    q^2 < p k, so the start at p^2 of the other primes changes nothing.
//  - 37 <= p < SIEVE_WARP_PRIME_LIMIT: one warp per prime, lane l marks b0 + l p, b0 + (l + 32) p, ...
//  - the rest of the tile primes: a thread per prime as before (at most 32 multiples in a tile).
// The same bits as mark_small_tiled_kernel.
__device__ __forceinline__ uint32_t sieve_wheel_word(uint32_t i, const uint32_t* x0p) {
    constexpr uint32_t WP[10] = {3, 5, 7, 11, 13, 17, 19, 23, 29, 31};
    uint32_t keep = 0xFFFFFFFFu;
#pragma unroll
    for (int t = 0; t < 10; ++t) {
        const uint32_t p = WP[t];
        const uint32_t a = (x0p[t] + (64u * i) % p) % p;              // (X0 + 64 i) mod p
        const uint32_t r = ((p - a) % p) * ((p + 1) / 2) % p;          // the bit j: 2 j = -a mod p
        uint32_t m = 0;
        for (uint32_t j = r; j < 32; j += p) m |= 1u << j;
        keep &= ~m;
    }
    return keep;
}

__global__ void mark_small_tiled_kernel2(
    uint32_t* d_bitmask,
    uint64_t window_start,
    uint64_t window_size,
    const uint64_t* small_primes,
    uint32_t w0,                 // the first prime > 31
    uint32_t c0,                 // the first prime >= SIEVE_WARP_PRIME_LIMIT
    uint32_t num_tile_primes)
{
    constexpr uint32_t WP[10] = {3, 5, 7, 11, 13, 17, 19, 23, 29, 31};
    __shared__ uint32_t tile[SIEVE_TILE_WORDS];

    const uint64_t elements = window_size / 2;
    const uint64_t base_bit = (uint64_t)blockIdx.x * SIEVE_TILE_BITS;
    if (base_bit >= elements) return;
    const uint64_t rest = elements - base_bit;
    const uint32_t tile_bits = (uint32_t)(rest < (uint64_t)SIEVE_TILE_BITS ? rest : (uint64_t)SIEVE_TILE_BITS);
    const uint32_t tile_words = (tile_bits + 31) / 32;
    const uint64_t X0 = window_start + 2 * base_bit + 1;      // number corresponding to bit 0 of the tile (odd)
    const uint64_t window_end = window_start + window_size;

    uint32_t x0p[10];
#pragma unroll
    for (int t = 0; t < 10; ++t) x0p[t] = (uint32_t)(X0 % WP[t]);
    for (uint32_t i = threadIdx.x; i < SIEVE_TILE_WORDS; i += blockDim.x) tile[i] = sieve_wheel_word(i, x0p);
    __syncthreads();

    const uint32_t lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nwarp = blockDim.x >> 5;
    const uint32_t wa = w0 < num_tile_primes ? w0 : num_tile_primes, wb = c0 < num_tile_primes ? c0 : num_tile_primes;
    for (uint32_t pi = wa + warp; pi < wb; pi += nwarp) {        // one warp per prime
        const uint64_t p = small_primes[pi];
        if (p * p >= window_end) continue;                       // (the same for the whole warp)
        uint64_t m = ((X0 + p - 1) / p) * p;
        if (m < p * p) m = p * p;
        if ((m & 1ULL) == 0) m += p;
        for (uint64_t b = ((m - X0) >> 1) + (uint64_t)lane * p; b < tile_bits; b += 32 * p)
            atomicAnd(&tile[b >> 5], ~(1u << (b & 31)));
    }
    for (uint32_t pi = wb + threadIdx.x; pi < num_tile_primes; pi += blockDim.x) {   // a thread per prime
        const uint64_t p = small_primes[pi];
        if (p * p >= window_end) continue;
        uint64_t m = ((X0 + p - 1) / p) * p;
        if (m < p * p) m = p * p;
        if ((m & 1ULL) == 0) m += p;
        for (uint64_t b = (m - X0) >> 1; b < tile_bits; b += p)
            atomicAnd(&tile[b >> 5], ~(1u << (b & 31)));
    }
    __syncthreads();
    if (X0 <= 31 && threadIdx.x == 0) {                          // the wheel primes themselves (the window from 0)
#pragma unroll
        for (int t = 0; t < 10; ++t)
            if (WP[t] >= X0) {
                const uint64_t b = (WP[t] - X0) >> 1;
                if (b < tile_bits) atomicOr(&tile[b >> 5], 1u << (b & 31));
            }
    }
    __syncthreads();

    for (uint32_t i = threadIdx.x; i < tile_words; i += blockDim.x) {
        d_bitmask[(base_bit >> 5) + i] = tile[i];
    }
}

// Large primes: one warp per prime (the start offset is computed once per warp, not per thread).
__global__ void mark_large_warp_kernel(
    uint32_t* d_bitmask,
    uint64_t window_start,
    uint64_t window_size,
    const uint64_t* primes,
    uint64_t num_primes)
{
    const uint64_t warp_global = ((uint64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const uint32_t lane = threadIdx.x & 31;
    if (warp_global >= num_primes) return;

    const uint64_t p = primes[warp_global];
    if (p < 3) return;
    const uint64_t window_end = window_start + window_size;
    if (p * p >= window_end) return;

    uint64_t first_mult = ((window_start + p - 1) / p) * p;
    if (first_mult < p * p) first_mult = p * p;
    if ((first_mult & 1ULL) == 0) first_mult += p;
    if (first_mult >= window_end) return;

    const uint64_t first_bit = (first_mult - window_start) / 2;
    const uint64_t elements = window_size / 2;
    for (uint64_t i = first_bit + (uint64_t)lane * p; i < elements; i += 32ULL * p) {
        atomicAnd(&d_bitmask[i >> 5], ~(1u << (i & 31)));
    }
}

// Huge primes (p >= window_size / 64, at most ~32 odd multiples in a window): one thread per prime instead of a warp
// (31 idle lanes of mark_large_warp_kernel); the same bits.
__global__ void mark_huge_thread_kernel(
    uint32_t* d_bitmask,
    uint64_t window_start,
    uint64_t window_size,
    const uint64_t* primes,
    uint64_t num_primes)
{
    const uint64_t t = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= num_primes) return;
    const uint64_t p = primes[t];
    const uint64_t window_end = window_start + window_size;
    if (p < 3 || p * p >= window_end) return;
    uint64_t m = ((window_start + p - 1) / p) * p;
    if (m < p * p) m = p * p;
    if ((m & 1ULL) == 0) m += p;
    const uint64_t elements = window_size / 2;
    for (uint64_t i = (m - window_start) / 2; i < elements; i += p) atomicAnd(&d_bitmask[i >> 5], ~(1u << (i & 31)));
}

// A window [window_start, window_start + window_size) needs only the primes with p^2 < its end: the rest of the small
// primes (up to sqrt(pmax)) were launched for every window and returned at once (pmax 3e18: ~85M warps a window ->
// the k sieve at 1e12 ran at 0.9 instead of 1.9 G p/s). Same bitmask: those primes never marked anything.
extern "C" void generate_sieve_window_on_gpu_vram(
    uint64_t window_start,
    uint64_t window_size,
    uint64_t num_small_primes)
{
    {
        const uint64_t window_end = window_start + window_size;
        uint64_t r = (uint64_t)std::sqrt((double)window_end);
        while (r > 0 && r * r >= window_end) --r;                  // the largest r with r^2 < window_end
        while ((r + 1) * (r + 1) < window_end) ++r;
        const size_t hn = std::min<size_t>((size_t)num_small_primes, g_small_primes_host.size());
        const uint64_t need = (uint64_t)(std::upper_bound(g_small_primes_host.begin(), g_small_primes_host.begin() + hn, r) -
                                         g_small_primes_host.begin());
        if (need < num_small_primes) num_small_primes = need;
    }
    uint64_t elements = window_size / 2;
    uint32_t num_words = (elements + 31) / 32;
    size_t required_bytes = num_words * sizeof(uint32_t);
    SieveTimer _t_gen(g_t_gen);

    if (window_size != current_allocated_window_size) {
        if (d_vram_bit_mask != nullptr) {
            cudaFree(d_vram_bit_mask);
            d_vram_bit_mask = nullptr;
        }
        cudaError_t err = cudaMalloc(&d_vram_bit_mask, required_bytes);
        if (err != cudaSuccess) {
            printf("\n[FATAL] Failed to allocate %zu bytes of VRAM for bitmask! Reason: %s\n", required_bytes, cudaGetErrorString(err));
            exit(1);
        }
        current_allocated_window_size = window_size;
    }

    // 1) small primes: tiles in shared memory (they write the whole bitmask, no cudaMemset)
    uint32_t num_tile_primes = (g_num_tile_primes < num_small_primes) ? g_num_tile_primes : (uint32_t)num_small_primes;
    uint64_t num_tiles = (elements + SIEVE_TILE_BITS - 1) / SIEVE_TILE_BITS;
    if (num_tiles > 0) {
        if (g_sieve_oldgen)
            mark_small_tiled_kernel<<<(unsigned)num_tiles, 256>>>(
                d_vram_bit_mask, window_start, window_size, d_small_primes_vram, num_tile_primes
            );
        else
            mark_small_tiled_kernel2<<<(unsigned)num_tiles, 256>>>(
                d_vram_bit_mask, window_start, window_size, d_small_primes_vram, g_tile_w0, g_tile_c0, num_tile_primes
            );
    }
    // 2) large primes: one warp per prime (4 warps in a block of 128 threads); 3) the huge ones (>= window_size / 64):
    //    one thread per prime
    uint64_t num_large = (num_small_primes > num_tile_primes) ? (num_small_primes - num_tile_primes) : 0;
    uint64_t num_warp = num_large;
    if (num_large > 0) {
        const auto b = g_small_primes_host.begin();
        const uint64_t split = (uint64_t)(std::lower_bound(b + num_tile_primes, b + num_small_primes, window_size / 64) - b);
        num_warp = split - num_tile_primes;
    }
    if (num_warp > 0) {
        uint64_t blocks = (num_warp + 3) / 4;
        mark_large_warp_kernel<<<(unsigned)blocks, 128>>>(
            d_vram_bit_mask, window_start, window_size, d_small_primes_vram + num_tile_primes, num_warp
        );
    }
    const uint64_t num_huge = num_large - num_warp;
    if (num_huge > 0) {
        mark_huge_thread_kernel<<<(unsigned)((num_huge + 255) / 256), 256>>>(
            d_vram_bit_mask, window_start, window_size, d_small_primes_vram + num_tile_primes + num_warp, num_huge
        );
    }

    cudaDeviceSynchronize();
}



__global__ void extract_primes_kernel(
    const uint32_t* d_window_bitmask, 
    uint64_t window_start, 
    uint64_t pmax, 
    uint64_t odd_elements_in_window, 
    uint64_t* d_prime_batch, 
    int* d_prime_count) 
{
    uint64_t i = blockIdx.x * blockDim.x + threadIdx.x;
    int lane_id = threadIdx.x % 32; 
    
    int is_prime = 0;
    uint64_t p = 0;
    
   
    if (i < odd_elements_in_window) {
        if (d_window_bitmask[i >> 5] & (1U << (i & 31))) {
            p = window_start + 2 * i + 1;
            if (p <= pmax && p >= 3) {
                is_prime = 1;
            }
        }
    }
    
    
    unsigned int active_mask = __ballot_sync(0xFFFFFFFF, is_prime);
    
    
    if (active_mask != 0) {
        
        int leader = __ffs(active_mask) - 1; 
        int warp_offset = 0;
        
        
        if (lane_id == leader) {
            warp_offset = atomicAdd(d_prime_count, __popc(active_mask));
        }
        
        
        warp_offset = __shfl_sync(0xFFFFFFFF, warp_offset, leader);
        
        
        if (is_prime) {
            
            int my_offset = warp_offset + __popc(active_mask & ((1 << lane_id) - 1));
            d_prime_batch[my_offset] = p;
        }
    }
}

// The same primes with a thread per 32-bit word instead of a thread per bit (32x fewer threads, the word read once):
// the warp sums the counts of its words (inclusive scan by shuffles), one atomicAdd a warp, and every thread writes its
// primes in order. The order in the batch differs from extract_primes_kernel; the checks do not depend on it.
__global__ void extract_primes_kernel2(
    const uint32_t* d_window_bitmask,
    uint64_t window_start,
    uint64_t pmax,
    uint64_t odd_elements_in_window,
    uint64_t* d_prime_batch,
    int* d_prime_count)
{
    const uint64_t w = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
    const uint64_t nwords = (odd_elements_in_window + 31) / 32;
    const uint32_t lane = threadIdx.x & 31;
    const uint64_t base = window_start + 64 * w + 1;              // the number of bit 0 of the word
    uint32_t bits = 0;
    if (w < nwords) {
        bits = d_window_bitmask[w];
        const uint64_t rest = odd_elements_in_window - 32 * w;     // (> 0)
        if (rest < 32) bits &= (1u << rest) - 1;
        if (base < 3) bits &= ~1u;                                 // (the number 1)
        if (base > pmax) bits = 0;
        else if (base + 62 > pmax) {
            const uint64_t nb = (pmax - base) / 2 + 1;             // the bits up to pmax
            if (nb < 32) bits &= (1u << nb) - 1;
        }
    }
    const int c = __popc(bits);
    int s = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int t = __shfl_up_sync(0xFFFFFFFFu, s, o);
        if ((int)lane >= o) s += t;
    }
    const int total = __shfl_sync(0xFFFFFFFFu, s, 31);
    if (total == 0) return;
    int off = 0;
    if (lane == 31) off = atomicAdd(d_prime_count, total);
    off = __shfl_sync(0xFFFFFFFFu, off, 31) + s - c;
    while (bits) {
        const int i = __ffs(bits) - 1;
        bits &= bits - 1;
        d_prime_batch[off++] = base + 2ull * (uint64_t)i;
    }
}

extern "C" int extract_primes_on_gpu(uint64_t window_start, uint64_t window_size, uint64_t pmax) {
    uint64_t odd_elements = window_size / 2;
    SieveTimer _t_ext(g_t_extract);
    int threads = 256;
    if (g_sieve_oldgen) {
        int blocks = (odd_elements + threads - 1) / threads;
        extract_primes_kernel<<<blocks, threads>>>(
            d_vram_bit_mask, window_start, pmax, odd_elements, d_internal_prime_batch, d_internal_prime_count
        );
    } else {
        const uint64_t nwords = (odd_elements + 31) / 32;
        const unsigned blocks = (unsigned)((nwords + threads - 1) / threads);
        extract_primes_kernel2<<<blocks, threads>>>(
            d_vram_bit_mask, window_start, pmax, odd_elements, d_internal_prime_batch, d_internal_prime_count
        );
    }
    
    // HARD GUARD AGAINST A SILENT KERNEL FAILURE
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        printf("\n[FATAL KERNEL ERROR] extract_primes_kernel crashed! Reason: %s\n", cudaGetErrorString(err));
        exit(1);
    }

    int current_count = 0;
    cudaMemcpy(&current_count, d_internal_prime_count, sizeof(int), cudaMemcpyDeviceToHost);
    return current_count;
}

extern "C" int extract_sparse_primes_on_gpu(uint64_t window_start, uint64_t window_size, uint64_t pmax) {
    return extract_primes_on_gpu(window_start, window_size, pmax);
}



__device__ __forceinline__ uint64_t calc_p_inv(uint64_t p) {
    uint64_t inv = p;
    inv *= 2ULL - p * inv;
    inv *= 2ULL - p * inv;
    inv *= 2ULL - p * inv;
    inv *= 2ULL - p * inv;
    inv *= 2ULL - p * inv;
    return ~inv + 1ULL; 
}


__device__ __forceinline__ uint64_t monty_mul(uint64_t a, uint64_t b, uint64_t p, uint64_t p_inv) {
    uint64_t T_lo = a * b;
    uint64_t T_hi = __umul64hi(a, b); // Native PTX: 64x64 -> upper 64 bits
    
    uint64_t m = T_lo * p_inv;
    
    uint64_t mp_lo = m * p;
    uint64_t mp_hi = __umul64hi(m, p);
    
    uint64_t carry = (T_lo + mp_lo < T_lo) ? 1ULL : 0ULL;
    uint64_t t = T_hi + mp_hi + carry;
    
    if (t >= p) t -= p;
    return t;
}

// =========================================================================
// FULL SIEVE
// =========================================================================
// -------------------------------------------------------------------------
// FAST POWERS OF TWO (odd p < 2^63), Montgomery, exponentiation from the most significant bit:
// square + (multiply by 2 or by 1/2) is just an add/shift, with no second modular multiplication
// and no R^2 mod p overhead (128-bit %). ~23 multiplications instead of ~70 + a 128-bit division per prime.
// -------------------------------------------------------------------------
// 2^(-n) mod p
__device__ __forceinline__ uint64_t inv_pow2_mod(uint32_t n, uint64_t p) {
    if (n == 0) return 1 % p;
    const uint64_t p_inv = calc_p_inv(p);
    uint64_t x = (0ULL - p) % p;   // R mod p (R = 2^64) = Montgomery representation of 1
    for (int b = 31 - __clz(n); b >= 0; --b) {
        x = monty_mul(x, x, p, p_inv);
        if ((n >> b) & 1u) {
            x = (x & 1ULL) ? ((x + p) >> 1) : (x >> 1);   // x/2 mod p (x < p < 2^63, so x + p < 2^64)
        }
    }
    return monty_mul(x, 1ULL, p, p_inv);
}

// 2^n mod p
__device__ __forceinline__ uint64_t pow2_mod(uint32_t n, uint64_t p) {
    if (n == 0) return 1 % p;
    const uint64_t p_inv = calc_p_inv(p);
    uint64_t x = (0ULL - p) % p;
    for (int b = 31 - __clz(n); b >= 0; --b) {
        x = monty_mul(x, x, p, p_inv);
        if ((n >> b) & 1u) {
            x <<= 1;
            if (x >= p) x -= p;
        }
    }
    return monty_mul(x, 1ULL, p, p_inv);
}

// Full sieve (range of k, fixed n): for p, candidate k is removed when k = -2^(-n) (mod p).
__global__ void check_proth_candidates_kernel_fast(
    uint8_t* is_candidate,
    const uint64_t* primes_batch,
    uint32_t n,
    uint64_t k_start,
    uint64_t k_end,
    uint64_t count)
{
    uint64_t idx = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
    if (idx >= count) return;

    uint64_t p = primes_batch[idx];
    if (p < 3) return;

    uint64_t inv_2n = inv_pow2_mod(n, p);
    if (inv_2n == 0) return;

    uint64_t target_k_mod = p - inv_2n;   // inv_2n in [1, p-1]
    uint64_t rem = k_start % p;

    uint64_t step_to_first = (target_k_mod >= rem) ? (target_k_mod - rem) : (p - rem + target_k_mod);
    uint64_t first_k = k_start + step_to_first;
    if (first_k > k_end) return;

    for (uint64_t k = first_k; k <= k_end; k += p) {
        is_candidate[k - k_start] = 0;
    }
}

// Sparse sieve (list of k, fixed n): for p > k_max we have k mod p == k, so it is enough to compare the target t = -2^(-n) mod p
// with the list (one range check, binary search only on hits). For small p (rare) a full % as before.
__global__ void check_sparse_candidates_kernel_fast(
    uint8_t* __restrict__ is_active_k,
    const uint64_t* __restrict__ ks_sorted,
    uint32_t num_ks,
    uint64_t k_min,
    uint64_t k_max,
    const uint64_t* __restrict__ primes,
    uint64_t count,
    uint32_t n)
{
    uint64_t idx = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
    if (idx >= count) return;

    uint64_t p = primes[idx];
    if (p < 3) return;

    uint64_t inv_2n = inv_pow2_mod(n, p);
    if (inv_2n == 0) return;
    uint64_t t = p - inv_2n;

    if (p > k_max) {
        if (t < k_min || t > k_max) return;
        uint32_t lo = 0, hi = num_ks;
        while (lo < hi) {
            uint32_t mid = (lo + hi) >> 1;
            if (ks_sorted[mid] < t) lo = mid + 1; else hi = mid;
        }
        for (uint32_t j = lo; j < num_ks && ks_sorted[j] == t; ++j) is_active_k[j] = 0;   // duplicate k values too
    }
    else {
        for (uint32_t i = 0; i < num_ks; ++i) {
            if ((ks_sorted[i] % p) == t) is_active_k[i] = 0;
        }
    }
}

// Sparse sieve of (k, n) pairs with several n (e.g. the 100M groups n = 332192797..804 at once): the pairs sorted by
// (n, k), segment s = the k values of one n (seg_off[s] .. seg_off[s+1]-1). Per prime one t = -2^(-n) for the first n,
// then a halving per step of n (-2^-(n+1) = t/2 mod p); a gap > 64 computes the power again. A few n cost about one.
__global__ void check_sparse_multi_kernel(
    uint8_t* __restrict__ is_active,
    const uint64_t* __restrict__ ks,
    const uint32_t* __restrict__ seg_n,
    const uint32_t* __restrict__ seg_off,
    uint32_t nseg,
    const uint64_t* __restrict__ primes,
    uint64_t count)
{
    const uint64_t idx = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
    if (idx >= count) return;
    const uint64_t p = primes[idx];
    if (p < 3) return;

    uint64_t t = 0;
    uint32_t prev = 0;
    for (uint32_t s = 0; s < nseg; ++s) {
        const uint32_t n = seg_n[s];
        if (s == 0 || n - prev > 64) t = p - inv_pow2_mod(n, p);           // 2^-n in [1, p-1]
        else for (uint32_t d = prev; d < n; ++d) t = (t & 1ULL) ? ((t + p) >> 1) : (t >> 1);
        prev = n;
        const uint32_t a = seg_off[s], b = seg_off[s + 1];
        const uint64_t kmin = ks[a], kmax = ks[b - 1];
        if (p > kmax) {                                                      // k mod p == k
            if (t < kmin || t > kmax) continue;
            uint32_t lo = a, hi = b;
            while (lo < hi) {
                const uint32_t mid = (lo + hi) >> 1;
                if (ks[mid] < t) lo = mid + 1; else hi = mid;
            }
            for (uint32_t j = lo; j < b && ks[j] == t; ++j) is_active[j] = 0;
        } else {
            for (uint32_t i = a; i < b; ++i)
                if (ks[i] % p == t) is_active[i] = 0;
        }
    }
}

// Sieve over N (fixed k): k * 2^n = -1 (mod p). Instead of the inverse of k (Fermat, ~75 multiplications) compute c = k * 2^n_start mod p
// and loop c = 2c mod p; a hit when c == p - 1.
__global__ void check_proth_candidates_n_range_kernel_fast(
    uint8_t* is_candidate,
    const uint64_t* primes_batch,
    uint64_t k_val,
    uint32_t n_start,
    uint32_t n_end,
    uint64_t count)
{
    uint64_t idx = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
    if (idx >= count) return;

    uint64_t p = primes_batch[idx];
    if (p < 3) return;

    uint64_t k_mod = k_val % p;
    if (k_mod == 0) return;

    uint64_t c = (uint64_t)(((unsigned __int128)k_mod * pow2_mod(n_start, p)) % p);
    for (uint32_t n_val = n_start; n_val <= n_end; ++n_val) {
        if (c == p - 1) {
            is_candidate[n_val - n_start] = 0;
        }
        c <<= 1;
        if (c >= p) c -= p;
    }
}

// -------------------------------------------------------------------------
// Sieve over N by baby-step giant-step: the plain kernel above walks the whole range for every prime
// (R doublings, nearly all of the sieve time at R = 200000), although a large prime almost never hits more than one n.
// Write n = n_start + g*m + j (0 <= j < m); with c0 = k * 2^n_start mod p:
//     k * 2^n = -1  <=>  c0 * 2^(g*m) = -2^(-j)   (mod p)
// baby steps: the m values -2^(-j) (halving only, no multiplication) go to a hash table in shared memory;
// giant steps: G = c0 * (2^m)^g, ceil(R/m) Montgomery multiplications, each looked up in the table -> n = n_start + g*m + j.
// No modular inverse is needed. Exact: if ord_p(2) >= m the baby values are distinct, every giant step matches at most
// one j, and two solutions inside one block of m would differ by a multiple of ord_p(2) >= m. If ord_p(2) < m a
// repeated baby value shows it and that prime falls back to the plain walk (rare: divisors of 2^o - 1, o < m).
// One warp per prime: the lanes share the baby steps (m/32 each) and the giant steps (ceil(R/m)/32 each).
// LOTR_NSIEVE_BSGS=0 -> the plain kernel (for comparisons).
// -------------------------------------------------------------------------
#define BSGS_M 256                 // baby steps per prime (j < 2^16: the index is a uint16_t)
#define BSGS_HBITS 9
#define BSGS_H (1 << BSGS_HBITS)   // hash slots per warp (load 50%)
#define BSGS_WARPS 4               // warps (= primes) per block of 128 threads; shared memory 4 x 5 KB
#define BSGS_MIN_RANGE 4096        // shorter N ranges: the plain walk

__device__ __forceinline__ uint32_t bsgs_hash(uint64_t v) {
    return ((uint32_t)(v ^ (v >> 29)) * 0x9E3779B1u) >> (32 - BSGS_HBITS);
}

__global__ void __launch_bounds__(BSGS_WARPS * 32) check_n_range_bsgs_kernel(
    uint8_t* is_candidate,
    const uint64_t* primes_batch,
    uint64_t k_val,
    uint32_t n_start,
    uint32_t range,
    uint64_t count)
{
    __shared__ unsigned long long s_val[BSGS_WARPS][BSGS_H];   // 0 = empty (a baby value is never 0)
    __shared__ uint16_t s_idx[BSGS_WARPS][BSGS_H];

    const uint32_t lane = threadIdx.x & 31;
    const uint32_t w = threadIdx.x >> 5;
    const uint64_t prime_idx = (uint64_t)blockIdx.x * BSGS_WARPS + w;
    if (prime_idx >= count) return;                 // the whole warp: one prime per warp

    const uint64_t p = primes_batch[prime_idx];
    if (p < 3) return;
    const uint64_t k_mod = k_val % p;
    if (k_mod == 0) return;                         // p | k: p never divides k*2^n+1
    const uint64_t p_inv = calc_p_inv(p);

    unsigned long long* tab = s_val[w];
    uint16_t* idx = s_idx[w];
    for (uint32_t s = lane; s < BSGS_H; s += 32) tab[s] = 0ULL;
    __syncwarp();

    // baby steps: lane L stores j = L*(m/32) .. L*(m/32) + m/32 - 1, the value -2^(-j) mod p
    const uint32_t per_lane = BSGS_M / 32;
    uint64_t x = inv_pow2_mod(lane * per_lane, p);  // 2^(-j) for the lane's first j
    bool dup = false;
    for (uint32_t t = 0; t < per_lane; ++t) {
        const unsigned long long b = p - x;
        uint32_t s = bsgs_hash(b);
        while (true) {
            const unsigned long long old = atomicCAS(&tab[s], 0ULL, b);
            if (old == 0ULL) { idx[s] = (uint16_t)(lane * per_lane + t); break; }
            if (old == b) { dup = true; break; }    // the same value twice: ord_p(2) < m
            s = (s + 1) & (BSGS_H - 1);
        }
        x = (x & 1ULL) ? ((x + p) >> 1) : (x >> 1); // x/2 mod p
    }
    const bool fallback = __any_sync(0xFFFFFFFFu, dup);
    __syncwarp();

    if (fallback) {                                 // ord_p(2) < m: the plain walk, the range split between the lanes
        const uint32_t ws = (range + 31) / 32;
        const uint32_t a = lane * ws;
        if (a >= range) return;
        const uint32_t e = (a + ws < range) ? a + ws : range;
        uint64_t c = monty_mul(k_mod, pow2_mod(n_start + a + 64, p), p, p_inv);   // k * 2^(n_start + a)
        for (uint32_t i = a; i < e; ++i) {
            if (c == p - 1) is_candidate[i] = 0;
            c <<= 1;
            if (c >= p) c -= p;
        }
        return;
    }

    // giant steps: lane L takes g = g0 .. g1-1
    const uint32_t giants = (range + BSGS_M - 1) / BSGS_M;
    const uint32_t gs = (giants + 31) / 32;
    const uint32_t g0 = lane * gs;
    if (g0 >= giants) return;
    const uint32_t g1 = (g0 + gs < giants) ? g0 + gs : giants;
    const uint64_t m_mont = pow2_mod(BSGS_M + 64, p);                                 // 2^m in Montgomery form
    uint64_t G = monty_mul(k_mod, pow2_mod(n_start + g0 * BSGS_M + 64, p), p, p_inv);  // k * 2^(n_start + g0*m)
    for (uint32_t g = g0; g < g1; ++g) {
        uint32_t s = bsgs_hash(G);
        unsigned long long v;
        while ((v = tab[s]) != 0ULL) {
            if (v == G) {
                const uint32_t off = g * BSGS_M + idx[s];
                if (off < range) is_candidate[off] = 0;
                break;
            }
            s = (s + 1) & (BSGS_H - 1);
        }
        G = monty_mul(G, m_mont, p, p_inv);         // G * 2^m
    }
}

// -------------------------------------------------------------------------
// v2: v1 with a smaller operation count and more warps per SM:
//  - no 64-bit division: 2^64 mod p and k mod p through a double quotient (error <= 1, one correction); p < 2^32 or
//    k >= 2^53 (rare) the plain %;
//  - p_inv once; powers of two in Montgomery form straight from one = 2^64 mod p;
//  - a table entry is ONE 32-bit word: a 24-bit fingerprint of the value + j (8 bits) -> 2 KB per warp. A fingerprint match
//    is only a candidate: G * 2^j == -1 is checked exactly (j doublings) before n is removed, so a false match never
//    removes anything; a fingerprint repeat while inserting -> the plain walk (a real repeat = ord_p(2) < m; a false one
//    ~2e-5 of primes, only slower);
//  - baby steps interleaved (lane L: j = L + 32t): start 2^(-L) by L halvings, then * 2^(-32) (one multiplication);
//  - __launch_bounds__ with a minimum of blocks per SM (<= 64 registers).
// -------------------------------------------------------------------------
#define BSGS2_WARPS 8                                  // warps (= primes) per block of 256 threads; 8 x 2 KB
#define BSGS2_EMPTY 0xFFFFFFFFu

__device__ __forceinline__ uint64_t bsgs2_r64(uint64_t p) {        // 2^64 mod p (p odd)
    if (p < (1ULL << 32) || p >= (1ULL << 53)) return (0ULL - p) % p;
    const uint64_t q = (uint64_t)(18446744073709551616.0 / (double)p);   // < 2^32, off by at most 1
    int64_t r = (int64_t)(0ULL - q * p);                                  // 2^64 - q*p, in (-p, 2p)
    if (r < 0) r += (int64_t)p;
    else if (r >= (int64_t)p) r -= (int64_t)p;
    return (uint64_t)r;
}

__device__ __forceinline__ uint64_t bsgs2_mod(uint64_t k, uint64_t p) {     // k mod p
    if (k < p) return k;
    if (k >= (1ULL << 53)) return k % p;
    const uint64_t q = (uint64_t)((double)k / (double)p);                 // exact operands, off by at most 1
    int64_t r = (int64_t)(k - q * p);
    if (r < 0) r += (int64_t)p;
    else if (r >= (int64_t)p) r -= (int64_t)p;
    return (uint64_t)r;
}

// 2^e in Montgomery form (2^e * 2^64 mod p); one = 2^64 mod p
__device__ __forceinline__ uint64_t bsgs2_mpow2(uint32_t e, uint64_t one, uint64_t p, uint64_t p_inv) {
    uint64_t x = one;
    for (int b = 31 - __clz(e); b >= 0; --b) {     // e == 0: no step
        x = monty_mul(x, x, p, p_inv);
        if ((e >> b) & 1u) { x <<= 1; if (x >= p) x -= p; }
    }
    return x;
}

// slot (top BSGS_HBITS bits) and fingerprint (24 other bits, never 0xFFFFFF, so no entry equals BSGS2_EMPTY)
__device__ __forceinline__ void bsgs2_key(uint64_t v, uint32_t& slot, uint32_t& fp) {
    const uint64_t h = v * 0x9E3779B97F4A7C15ULL;
    slot = (uint32_t)(h >> (64 - BSGS_HBITS));
    fp = (uint32_t)(h >> 31) & 0xFFFFFFu;
    if (fp == 0xFFFFFFu) fp = 0xFFFFFEu;
}

__global__ void __launch_bounds__(BSGS2_WARPS * 32, 4) check_n_range_bsgs2_kernel(
    uint8_t* is_candidate,
    const uint64_t* primes_batch,
    uint64_t k_val,
    uint32_t n_start,
    uint32_t range,
    uint64_t count)
{
    __shared__ uint32_t s_tab[BSGS2_WARPS][BSGS_H];

    const uint32_t lane = threadIdx.x & 31;
    const uint32_t w = threadIdx.x >> 5;
    const uint64_t prime_idx = (uint64_t)blockIdx.x * BSGS2_WARPS + w;
    if (prime_idx >= count) return;                 // the whole warp: one prime per warp

    const uint64_t p = primes_batch[prime_idx];
    if (p < 3) return;
    const uint64_t k_mod = bsgs2_mod(k_val, p);
    if (k_mod == 0) return;                         // p | k: p never divides k*2^n+1
    const uint64_t p_inv = calc_p_inv(p);
    const uint64_t one = bsgs2_r64(p);              // 1 in Montgomery form

    uint32_t* tab = s_tab[w];
    for (uint32_t s = lane; s < BSGS_H; s += 32) tab[s] = BSGS2_EMPTY;
    __syncwarp();

    // baby steps: lane L stores j = L + 32t (t = 0 .. m/32-1), the value -2^(-j) mod p
    uint64_t x = 1;                                 // 2^(-L): L halvings
    for (uint32_t t = 0; t < lane; ++t) x = (x & 1ULL) ? ((x + p) >> 1) : (x >> 1);
    const uint64_t step = (p > (1ULL << 32)) ? (1ULL << 32) : ((1ULL << 32) % p);   // 2^(-32) in Montgomery form = 2^32 mod p
    bool dup = false;
    for (uint32_t t = 0; t < BSGS_M / 32; ++t) {
        const uint64_t b = p - x;
        uint32_t slot, fp;
        bsgs2_key(b, slot, fp);
        const uint32_t entry = (fp << 8) | (lane + 32 * t);
        while (true) {
            const uint32_t old = atomicCAS(&tab[slot], BSGS2_EMPTY, entry);
            if (old == BSGS2_EMPTY) break;
            if ((old >> 8) == fp) { dup = true; break; }   // a repeated value (ord_p(2) < m) or a fingerprint clash
            slot = (slot + 1) & (BSGS_H - 1);
        }
        x = monty_mul(x, step, p, p_inv);           // * 2^(-32)
    }
    const bool fallback = __any_sync(0xFFFFFFFFu, dup);
    __syncwarp();

    if (fallback) {                                 // the plain walk, the range split between the lanes
        const uint32_t ws = (range + 31) / 32;
        const uint32_t a = lane * ws;
        if (a >= range) return;
        const uint32_t e = (a + ws < range) ? a + ws : range;
        uint64_t c = monty_mul(bsgs2_mpow2(n_start + a, one, p, p_inv), k_mod, p, p_inv);   // k * 2^(n_start + a)
        for (uint32_t i = a; i < e; ++i) {
            if (c == p - 1) is_candidate[i] = 0;
            c <<= 1;
            if (c >= p) c -= p;
        }
        return;
    }

    // giant steps: lane L takes g = g0 .. g1-1
    const uint32_t giants = (range + BSGS_M - 1) / BSGS_M;
    const uint32_t gs = (giants + 31) / 32;
    const uint32_t g0 = lane * gs;
    if (g0 >= giants) return;
    const uint32_t g1 = (g0 + gs < giants) ? g0 + gs : giants;
    const uint64_t m_mont = bsgs2_mpow2(BSGS_M, one, p, p_inv);                                   // 2^m, Montgomery form
    uint64_t G = monty_mul(bsgs2_mpow2(n_start + g0 * BSGS_M, one, p, p_inv), k_mod, p, p_inv);  // k * 2^(n_start + g0*m)
    for (uint32_t g = g0; g < g1; ++g) {
        uint32_t slot, fp;
        bsgs2_key(G, slot, fp);
        uint32_t e;
        while ((e = tab[slot]) != BSGS2_EMPTY) {
            if ((e >> 8) == fp) {                   // a candidate: check G * 2^j == -1 exactly
                const uint32_t j = e & 0xFFu;
                uint64_t c = G;
                for (uint32_t t = 0; t < j; ++t) { c <<= 1; if (c >= p) c -= p; }
                if (c == p - 1) {
                    const uint32_t off = g * BSGS_M + j;
                    if (off < range) is_candidate[off] = 0;
                    break;
                }
            }
            slot = (slot + 1) & (BSGS_H - 1);
        }
        G = monty_mul(G, m_mont, p, p_inv);         // G * 2^m
    }
}

// -------------------------------------------------------------------------
// v3: v2 with m = 2^MB chosen from the range length (the cost per lane ~ m/32 baby + R/m/32 giant steps plus a fixed
// setup; a baby step costs ~4 giant ones, so m ~ sqrt(R)/2: 256 for R = 200000, 512 for R = 1e6 - long ranges are
// much cheaper per n).
//  - a table entry: (fingerprint << MB) | j, fingerprint 32-MB bits; table H = 2m slots, warps per block so that a block
//    has <= 32 KB of shared memory;
//  - a fingerprint repeat while inserting is checked exactly (2^|j-j'| == 1 <=> a real repeat, ord_p(2) < m -> walk);
//    a clash only probes on, so short fingerprints never send a prime to the slow walk;
//  - baby start 2^(-L) = monty(2^32, 2^(32-L)) for p > 2^32 (one multiplication instead of up to 31 halvings).
// LOTR_NSIEVE_MB=8..11 forces m (tests); LOTR_NSIEVE_BSGS: 0 walk, 1 v1, 2 v2, otherwise v3.
// -------------------------------------------------------------------------
// The quadratic residue filter (qr != 0, LOTR_NSIEVE_QR=0 off): k 2^n == -1 (mod p) means 2^n == -k^-1, so by Legendre
// (2|p)^n = (-k|p). p == +-1 (mod 8): 2 is a square, so (-k|p) = -1 -> no n at all, the prime is skipped;
// p == +-3 (mod 8): (2|p) = -1 fixes the parity of n ((-k|p) = +1: n even), the BSGS runs on that half with the base 4
// (n = n0 + 2i: baby values -4^-j, giant steps 4^m). Same output, ~1/4 of the primes skipped and ~1/2 at half range.
// The binary Jacobi symbol (a|n), n odd, 0 <= a < n: shifts and subtractions only (no 64-bit division on the GPU)
__device__ __forceinline__ int bsgs_jacobi(uint64_t a, uint64_t n) {
    int t = 1;
    while (a) {
        const int z = __ffsll((long long)a) - 1;
        a >>= z;
        if ((z & 1) && ((n & 7) == 3 || (n & 7) == 5)) t = -t;   // (2|n) = -1 for n == +-3 (mod 8)
        if (a < n) {                                               // reciprocity: both odd
            const uint64_t s = a; a = n; n = s;
            if ((a & n & 3) == 3) t = -t;
        }
        a -= n;
    }
    return n == 1 ? t : 0;
}

template <int MB> struct Bsgs3 {
    static constexpr int M = 1 << MB;
    static constexpr int HB = MB + 1;
    static constexpr int H = 1 << HB;
    static constexpr int FPB = 32 - MB;                                   // fingerprint bits
    static constexpr uint32_t FPMASK = (1u << FPB) - 1u;
    static constexpr int W = (H * 4 * 8 <= 32768) ? 8 : (32768 / (H * 4));  // warps per block
    static constexpr int MINB = 1024 / (W * 32);                          // -> <= 64 registers
};

template <int MB>
__global__ void __launch_bounds__(Bsgs3<MB>::W * 32, Bsgs3<MB>::MINB) check_n_range_bsgs3_kernel(
    uint8_t* is_candidate,
    const uint64_t* primes_batch,
    uint64_t k_val,
    uint32_t n_start,
    uint32_t range,
    uint64_t count,
    int qr)
{
    typedef Bsgs3<MB> C;
    __shared__ uint32_t s_tab[C::W][C::H];

    const uint32_t lane = threadIdx.x & 31;
    const uint32_t w = threadIdx.x >> 5;
    const uint64_t prime_idx = (uint64_t)blockIdx.x * C::W + w;
    if (prime_idx >= count) return;                 // the whole warp: one prime per warp

    const uint64_t p = primes_batch[prime_idx];
    if (p < 3) return;
    const uint64_t k_mod = bsgs2_mod(k_val, p);
    if (k_mod == 0) return;                         // p | k: p never divides k*2^n+1
    // the quadratic residue filter (above): sh = 1 -> only n = n_start + o0 + 2i, i < rr (the base 4)
    uint32_t sh = 0, o0 = 0, rr = range;
    if (qr) {
        const int s = bsgs_jacobi(p - k_mod, p);   // (-k|p), +-1 (p does not divide k)
        const uint32_t p8 = (uint32_t)(p & 7);
        if (p8 == 1 || p8 == 7) {
            if (s < 0) return;                      // 2 a square, -k not: no n (the whole warp)
        } else {
            const uint32_t par = s > 0 ? 0u : 1u;   // (-1)^n = (-k|p)
            o0 = ((n_start & 1u) == par) ? 0u : 1u;
            if (o0 >= range) return;
            rr = (range - o0 + 1) / 2;
            sh = 1;
        }
    }
    const uint64_t p_inv = calc_p_inv(p);
    const uint64_t one = bsgs2_r64(p);              // 1 in Montgomery form
    const bool big = p > (1ULL << 32);

    uint32_t* tab = s_tab[w];
    for (uint32_t s = lane; s < (uint32_t)C::H; s += 32) tab[s] = BSGS2_EMPTY;
    __syncwarp();

    // baby steps: lane L stores j = L + 32t (t = 0 .. m/32-1), the value -b^(-j) mod p, b = 2^(2^sh) (2 or 4)
    uint64_t x;
    if (big) {
        x = sh ? monty_mul(1ULL << (32 - lane), 1ULL << (32 - lane), p, p_inv)   // 2^(64 - 2L - 64) = 4^(-L)
               : monty_mul(1ULL << 32, 1ULL << (32 - lane), p, p_inv);           // 2^(32 + 32 - L - 64) = 2^(-L)
    } else {
        x = 1;
        for (uint32_t t = 0; t < (lane << sh); ++t) x = (x & 1ULL) ? ((x + p) >> 1) : (x >> 1);
    }
    // b^(-32): 2^(-32) = monty(x, 2^32 mod p); 4^(-32) = 2^(-64) = monty(x, 1)
    const uint64_t step = sh ? 1ULL : big ? (1ULL << 32) : ((1ULL << 32) % p);
    bool dup = false;
    for (uint32_t t = 0; t < (uint32_t)C::M / 32; ++t) {
        const uint32_t j = lane + 32 * t;
        const uint64_t h = (p - x) * 0x9E3779B97F4A7C15ULL;
        uint32_t slot = (uint32_t)(h >> (64 - C::HB));
        uint32_t fp = (uint32_t)(h >> (64 - C::HB - C::FPB)) & C::FPMASK;
        if (fp == C::FPMASK) fp = C::FPMASK - 1;    // no entry equals BSGS2_EMPTY
        const uint32_t entry = (fp << MB) | j;
        while (true) {
            const uint32_t old = atomicCAS(&tab[slot], BSGS2_EMPTY, entry);
            if (old == BSGS2_EMPTY) break;
            if ((old >> MB) == fp) {                // the same fingerprint: the same value? <=> b^|j - j'| == 1
                const uint32_t jo = old & (uint32_t)(C::M - 1);
                const uint32_t d = ((j > jo) ? j - jo : jo - j) << sh;
                uint64_t y = 1;
                for (uint32_t i = 0; i < d; ++i) { y <<= 1; if (y >= p) y -= p; }
                if (y == 1) { dup = true; break; }  // ord_p(b) divides |j - j'| < m
            }
            slot = (slot + 1) & (uint32_t)(C::H - 1);
        }
        x = monty_mul(x, step, p, p_inv);           // * 2^(-32)
    }
    const bool fallback = __any_sync(0xFFFFFFFFu, dup);
    __syncwarp();

    if (fallback) {                                 // ord_p(b) < m: the plain walk (all n), the range split between the lanes
        const uint32_t ws = (range + 31) / 32;
        const uint32_t a = lane * ws;
        if (a >= range) return;
        const uint32_t e = (a + ws < range) ? a + ws : range;
        uint64_t c = monty_mul(bsgs2_mpow2(n_start + a, one, p, p_inv), k_mod, p, p_inv);   // k * 2^(n_start + a)
        for (uint32_t i = a; i < e; ++i) {
            if (c == p - 1) is_candidate[i] = 0;
            c <<= 1;
            if (c >= p) c -= p;
        }
        return;
    }

    // giant steps: lane L takes g = g0 .. g1-1 (n = n_start + o0 + ((g m + j) << sh))
    const uint32_t giants = (rr + C::M - 1) / C::M;
    const uint32_t gs = (giants + 31) / 32;
    const uint32_t g0 = lane * gs;
    if (g0 >= giants) return;
    const uint32_t g1 = (g0 + gs < giants) ? g0 + gs : giants;
    const uint64_t m_mont = bsgs2_mpow2((uint32_t)C::M << sh, one, p, p_inv);                  // b^m, Montgomery form
    uint64_t G = monty_mul(bsgs2_mpow2(n_start + o0 + ((g0 * (uint32_t)C::M) << sh), one, p, p_inv), k_mod, p, p_inv);
    for (uint32_t g = g0; g < g1; ++g) {
        const uint64_t h = G * 0x9E3779B97F4A7C15ULL;
        uint32_t slot = (uint32_t)(h >> (64 - C::HB));
        uint32_t fp = (uint32_t)(h >> (64 - C::HB - C::FPB)) & C::FPMASK;
        if (fp == C::FPMASK) fp = C::FPMASK - 1;
        uint32_t e;
        while ((e = tab[slot]) != BSGS2_EMPTY) {
            if ((e >> MB) == fp) {                  // a candidate: check G * b^j == -1 exactly
                const uint32_t j = e & (uint32_t)(C::M - 1);
                uint64_t c = G;
                for (uint32_t t = 0; t < (j << sh); ++t) { c <<= 1; if (c >= p) c -= p; }
                if (c == p - 1) {
                    const uint32_t off = g * C::M + j;
                    if (off < rr) is_candidate[o0 + (off << sh)] = 0;
                    break;
                }
            }
            slot = (slot + 1) & (uint32_t)(C::H - 1);
        }
        G = monty_mul(G, m_mont, p, p_inv);         // G * 2^m
    }
}

template <int MB>
static void launch_bsgs3(uint8_t* cand, const uint64_t* primes, uint64_t k, uint32_t n_start, uint32_t range, uint64_t count,
                         int qr) {
    if (count == 0) return;
    const uint64_t blocks = (count + Bsgs3<MB>::W - 1) / Bsgs3<MB>::W;
    check_n_range_bsgs3_kernel<MB><<<(unsigned)blocks, Bsgs3<MB>::W * 32>>>(cand, primes, k, n_start, range, count, qr);
}
static void launch_bsgs3_mb(int mb, uint8_t* cand, const uint64_t* primes, uint64_t k, uint32_t n_start, uint32_t range,
                            uint64_t count, int qr) {
    switch (mb) {
    case 8:  launch_bsgs3<8>(cand, primes, k, n_start, range, count, qr); break;
    case 9:  launch_bsgs3<9>(cand, primes, k, n_start, range, count, qr); break;
    case 10: launch_bsgs3<10>(cand, primes, k, n_start, range, count, qr); break;
    default: launch_bsgs3<11>(cand, primes, k, n_start, range, count, qr); break;
    }
}

// The quadratic residue filter before the BSGS: one warp per prime holds a block (its shared table) until the slowest
// warp of the block is done, so the skipped primes and the half ranges mixed with the full ones gave only ~1.24x. The
// split puts the primes into two lists - full (p == +-1 mod 8, (-k|p) = +1) and half (p == +-3 mod 8) - and drops the
// rest (p == +-1 mod 8, (-k|p) = -1; p | k); each list then runs as its own launch with its own m (the half range a
// smaller one). Warp-aggregated appends (one atomicAdd per warp and list); the order inside a list does not matter
// (a hit only clears a byte).
__global__ void bsgs_qr_split_kernel(const uint64_t* primes, uint64_t count, uint64_t k_val, uint64_t* full, uint64_t* half,
                                     int* cnt) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int cls = 0;                                    // 0 none, 1 full, 2 half
    uint64_t p = 0;
    if (i < count) {
        p = primes[i];
        if (p >= 3) {
            const uint64_t km = bsgs2_mod(k_val, p);
            if (km != 0) {
                const uint32_t p8 = (uint32_t)(p & 7);
                cls = (p8 == 1 || p8 == 7) ? (bsgs_jacobi(p - km, p) > 0 ? 1 : 0) : 2;
            }
        }
    }
    const uint32_t lane = threadIdx.x & 31;
    for (int c = 1; c <= 2; ++c) {
        const uint32_t m = __ballot_sync(0xFFFFFFFFu, cls == c);
        if (!m) continue;
        const int leader = __ffs(m) - 1;
        int base = 0;
        if ((int)lane == leader) base = atomicAdd(&cnt[c - 1], __popc(m));
        base = __shfl_sync(0xFFFFFFFFu, base, leader);
        if (cls == c) (c == 1 ? full : half)[base + __popc(m & ((1u << lane) - 1u))] = p;
    }
}
static uint64_t* d_qr_lists = nullptr;              // [full | half], 2 x d_qr_cap
static int* d_qr_cnt = nullptr;
static uint64_t d_qr_cap = 0;
static void qr_free() {
    if (d_qr_lists) { cudaFree(d_qr_lists); d_qr_lists = nullptr; }
    if (d_qr_cnt) { cudaFree(d_qr_cnt); d_qr_cnt = nullptr; }
    d_qr_cap = 0;
}

// -------------------------------------------------------------------------
// The power residue filter (LOTR_NSIEVE_QR unset; =1 the quadratic residue split above, =0 no filter): the quadratic
// residue filter extended to the small prime powers q^e | p-1, q^e from {2,4,8,16, 3,9, 5, 7}.
// k 2^n == -1 (mod p) means 2^n (-k) == 1; raised to h = (p-1)/q^e it lives in the subgroup of order q^e:
//     a^n c == 1,  a = 2^h, c = (-k)^h.
// c not in <a> -> no n at all, the prime is skipped; otherwise n == L (mod ord a), L found by trying the ord a <= 16
// powers. The classes of all q combine (Chinese remainder theorem) into n == r (mod M), M | 5040, and the BSGS runs on
// n = n0 + M i only (base 2^M). The powers once per prime: A = 2^h, C = (-k)^h with h = (p-1)/Q, Q = all q^e together,
// then a = A^(Q/q^e), c = C^(Q/q^e) (small exponents). Model (~43% of the primes skipped, mean
// stride ~26, ~1.5-2x less work than the quadratic residue filter) and model_res_bsgs.py (these kernels in Python,
// Montgomery arithmetic included: 0 differences vs the plain walk). The primes go into buckets by floor(log2 M), so the
// warps of one launch have similar work (lesson of the quadratic residue v1); each bucket its own launch and m.
// -------------------------------------------------------------------------
#define RES_BUCKETS 13                  // floor(log2 M) = 0..12 (M <= 5040)

__device__ __forceinline__ uint64_t mont_pow_u64(uint64_t base, uint64_t e, uint64_t one, uint64_t p, uint64_t p_inv) {
    uint64_t x = one;
    if (e == 0) return x;
    for (int b = 63 - __clzll((long long)e); b >= 0; --b) {
        x = monty_mul(x, x, p, p_inv);
        if ((e >> b) & 1ULL) x = monty_mul(x, base, p, p_inv);
    }
    return x;
}
// 2^e in Montgomery form for a 64-bit e (bsgs2_mpow2 takes 32 bits)
__device__ __forceinline__ uint64_t mpow2_u64(uint64_t e, uint64_t one, uint64_t p, uint64_t p_inv) {
    uint64_t x = one;
    if (e == 0) return x;
    for (int b = 63 - __clzll((long long)e); b >= 0; --b) {
        x = monty_mul(x, x, p, p_inv);
        if ((e >> b) & 1ULL) { x <<= 1; if (x >= p) x -= p; }
    }
    return x;
}

// (M << 16) | o0 for a prime (n = n_start + o0 + M i), 0 = no n in the range. p >= 3, km = k mod p != 0.
__device__ uint32_t res_filter(uint64_t p, uint64_t km, uint32_t n_start, uint32_t range) {
    const uint64_t p_inv = calc_p_inv(p);
    const uint64_t one = bsgs2_r64(p);
    const uint64_t pm1 = p - 1;
    const int tz = __ffsll((long long)pm1) - 1;
    const uint32_t q2 = 1u << (tz < 4 ? tz : 4);
    const uint32_t q3 = (pm1 % 9 == 0) ? 9u : (pm1 % 3 == 0) ? 3u : 1u;
    const uint32_t q5 = (pm1 % 5 == 0) ? 5u : 1u;
    const uint32_t q7 = (pm1 % 7 == 0) ? 7u : 1u;
    const uint32_t Q = q2 * q3 * q5 * q7;
    const uint64_t h = pm1 / Q;
    const uint64_t A = mpow2_u64(h, one, p, p_inv);                                   // 2^h
    const uint64_t r2 = bsgs2_mpow2(64, one, p, p_inv);                               // 2^64 in Montgomery form
    const uint64_t C = mont_pow_u64(monty_mul(p - km, r2, p, p_inv), h, one, p, p_inv);   // (-k)^h
    const uint32_t qq[4] = { 2u, 3u, 5u, 7u };
    const uint32_t qe[4] = { q2, q3, q5, q7 };
    uint32_t M = 1, r = 0;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        if (qe[t] == 1u) continue;
        const uint32_t cof = Q / qe[t];
        const uint64_t a = mont_pow_u64(A, cof, one, p, p_inv);     // order q^s, s <= e
        const uint64_t c = mont_pow_u64(C, cof, one, p, p_inv);
        uint32_t qs = 1;
        for (uint64_t z = a; z != one; z = mont_pow_u64(z, qq[t], one, p, p_inv)) qs *= qq[t];
        uint64_t y = c;
        int L = -1;
        for (uint32_t s = 0; s < qs; ++s) {                          // c a^L == 1
            if (y == one) { L = (int)s; break; }
            y = monty_mul(y, a, p, p_inv);
        }
        if (L < 0) return 0;                                         // c not in <a>: no n
        uint32_t s = 0;                                              // r' = r + M s == L (mod qs)
        while ((r + M * s) % qs != (uint32_t)L) ++s;
        r += M * s;
        M *= qs;
    }
    const uint32_t o0 = (r + M - n_start % M) % M;
    if (o0 >= range) return 0;
    return (M << 16) | o0;
}

// meta[i] = res_filter of prime i (0 = skipped), cnt[b] += the primes of bucket b = floor(log2 M)
__global__ void bsgs_res_split_kernel(const uint64_t* primes, uint64_t count, uint64_t k_val, uint32_t n_start, uint32_t range,
                                      uint32_t* meta, int* cnt) {
    __shared__ int s_cnt[RES_BUCKETS];
    if (threadIdx.x < RES_BUCKETS) s_cnt[threadIdx.x] = 0;
    __syncthreads();
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        uint32_t mt = 0;
        const uint64_t p = primes[i];
        if (p >= 3) {
            const uint64_t km = bsgs2_mod(k_val, p);
            if (km != 0) mt = res_filter(p, km, n_start, range);      // p | k: never a divisor
        }
        meta[i] = mt;
        if (mt) atomicAdd(&s_cnt[31 - __clz(mt >> 16)], 1);
    }
    __syncthreads();
    if (threadIdx.x < RES_BUCKETS && s_cnt[threadIdx.x]) atomicAdd(&cnt[threadIdx.x], s_cnt[threadIdx.x]);
}

// The primes with meta != 0 into the bucket lists (cur[b]: the next free place of bucket b; one global atomic per block
// and bucket). The order inside a bucket does not matter (a hit only clears a byte).
__global__ void bsgs_res_scatter_kernel(const uint64_t* primes, const uint32_t* meta, uint64_t count, int* cur,
                                        uint64_t* out_p, uint32_t* out_meta) {
    __shared__ int s_cnt[RES_BUCKETS], s_base[RES_BUCKETS];
    if (threadIdx.x < RES_BUCKETS) s_cnt[threadIdx.x] = 0;
    __syncthreads();
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t mt = (i < count) ? meta[i] : 0u;
    int b = 0, loc = 0;
    if (mt) { b = 31 - __clz(mt >> 16); loc = atomicAdd(&s_cnt[b], 1); }
    __syncthreads();
    if (threadIdx.x < RES_BUCKETS && s_cnt[threadIdx.x]) s_base[threadIdx.x] = atomicAdd(&cur[threadIdx.x], s_cnt[threadIdx.x]);
    __syncthreads();
    if (mt) {
        const int pos = s_base[b] + loc;
        out_p[pos] = primes[i];
        out_meta[pos] = mt;
    }
}

// v3 with the stride M of res_filter: n = n_start + o0 + M (g m + j), baby values -2^(-M j), giant steps 2^(M m).
// The same table, fingerprints and exact checks as v3; a repeat (ord_p(2^M) < m) -> the plain walk over the whole range.
template <int MB>
__global__ void __launch_bounds__(Bsgs3<MB>::W * 32, Bsgs3<MB>::MINB) check_n_range_bsgs_res_kernel(
    uint8_t* is_candidate,
    const uint64_t* primes_batch,
    const uint32_t* meta,
    uint64_t k_val,
    uint32_t n_start,
    uint32_t range,
    uint64_t count)
{
    typedef Bsgs3<MB> C;
    __shared__ uint32_t s_tab[C::W][C::H];

    const uint32_t lane = threadIdx.x & 31;
    const uint32_t w = threadIdx.x >> 5;
    const uint64_t prime_idx = (uint64_t)blockIdx.x * C::W + w;
    if (prime_idx >= count) return;                 // the whole warp: one prime per warp

    const uint64_t p = primes_batch[prime_idx];
    const uint32_t mt = meta[prime_idx];
    const uint32_t M = mt >> 16, o0 = mt & 0xFFFFu;
    const uint64_t k_mod = bsgs2_mod(k_val, p);     // != 0: the split dropped p | k
    const uint32_t rr = (range - o0 + M - 1) / M;   // n = n_start + o0 + M i, i < rr (o0 < range)
    const uint64_t p_inv = calc_p_inv(p);
    const uint64_t one = bsgs2_r64(p);              // 1 in Montgomery form
    const uint64_t half = (one & 1ULL) ? ((one + p) >> 1) : (one >> 1);   // 2^-1, Montgomery form
    const uint64_t binv = mont_pow_u64(half, M, one, p, p_inv);           // 2^-M
    const uint64_t step = mont_pow_u64(binv, 32, one, p, p_inv);          // 2^(-32 M)

    uint32_t* tab = s_tab[w];
    for (uint32_t s = lane; s < (uint32_t)C::H; s += 32) tab[s] = BSGS2_EMPTY;
    __syncwarp();

    // baby steps: lane L stores j = L + 32t, the value -2^(-M j) mod p (x plain: monty(2^(-M L) Montgomery, 1))
    uint64_t x = monty_mul(mont_pow_u64(binv, lane, one, p, p_inv), 1ULL, p, p_inv);
    bool dup = false;
    for (uint32_t t = 0; t < (uint32_t)C::M / 32; ++t) {
        const uint32_t j = lane + 32 * t;
        const uint64_t h = (p - x) * 0x9E3779B97F4A7C15ULL;
        uint32_t slot = (uint32_t)(h >> (64 - C::HB));
        uint32_t fp = (uint32_t)(h >> (64 - C::HB - C::FPB)) & C::FPMASK;
        if (fp == C::FPMASK) fp = C::FPMASK - 1;    // no entry equals BSGS2_EMPTY
        const uint32_t entry = (fp << MB) | j;
        while (true) {
            const uint32_t old = atomicCAS(&tab[slot], BSGS2_EMPTY, entry);
            if (old == BSGS2_EMPTY) break;
            if ((old >> MB) == fp) {                // the same fingerprint: the same value? <=> 2^(M |j - j'|) == 1
                const uint32_t jo = old & (uint32_t)(C::M - 1);
                const uint32_t d = ((j > jo) ? j - jo : jo - j) * M;
                if (bsgs2_mpow2(d, one, p, p_inv) == one) { dup = true; break; }
            }
            slot = (slot + 1) & (uint32_t)(C::H - 1);
        }
        x = monty_mul(x, step, p, p_inv);           // * 2^(-32 M)
    }
    const bool fallback = __any_sync(0xFFFFFFFFu, dup);
    __syncwarp();

    if (fallback) {                                 // the plain walk (all n), the range split between the lanes
        const uint32_t ws = (range + 31) / 32;
        const uint32_t a = lane * ws;
        if (a >= range) return;
        const uint32_t e = (a + ws < range) ? a + ws : range;
        uint64_t c = monty_mul(bsgs2_mpow2(n_start + a, one, p, p_inv), k_mod, p, p_inv);   // k * 2^(n_start + a)
        for (uint32_t i = a; i < e; ++i) {
            if (c == p - 1) is_candidate[i] = 0;
            c <<= 1;
            if (c >= p) c -= p;
        }
        return;
    }

    // giant steps: lane L takes g = g0 .. g1-1
    const uint32_t giants = (rr + C::M - 1) / C::M;
    const uint32_t gs = (giants + 31) / 32;
    const uint32_t g0 = lane * gs;
    if (g0 >= giants) return;
    const uint32_t g1 = (g0 + gs < giants) ? g0 + gs : giants;
    const uint64_t m_mont = bsgs2_mpow2((uint32_t)C::M * M, one, p, p_inv);                        // 2^(M m)
    uint64_t G = monty_mul(bsgs2_mpow2(n_start + o0 + g0 * (uint32_t)C::M * M, one, p, p_inv), k_mod, p, p_inv);
    for (uint32_t g = g0; g < g1; ++g) {
        const uint64_t h = G * 0x9E3779B97F4A7C15ULL;
        uint32_t slot = (uint32_t)(h >> (64 - C::HB));
        uint32_t fp = (uint32_t)(h >> (64 - C::HB - C::FPB)) & C::FPMASK;
        if (fp == C::FPMASK) fp = C::FPMASK - 1;
        uint32_t e;
        while ((e = tab[slot]) != BSGS2_EMPTY) {
            if ((e >> MB) == fp) {                  // a candidate: check G * 2^(M j) == -1 exactly
                const uint32_t j = e & (uint32_t)(C::M - 1);
                const uint64_t c = monty_mul(G, bsgs2_mpow2(j * M, one, p, p_inv), p, p_inv);
                if (c == p - 1) {
                    const uint32_t off = g * C::M + j;
                    if (off < rr) is_candidate[o0 + off * M] = 0;
                    break;
                }
            }
            slot = (slot + 1) & (uint32_t)(C::H - 1);
        }
        G = monty_mul(G, m_mont, p, p_inv);         // G * 2^(M m)
    }
}

template <int MB>
static void launch_bsgs_res(uint8_t* cand, const uint64_t* primes, const uint32_t* meta, uint64_t k, uint32_t n_start,
                            uint32_t range, uint64_t count) {
    if (count == 0) return;
    const uint64_t blocks = (count + Bsgs3<MB>::W - 1) / Bsgs3<MB>::W;
    check_n_range_bsgs_res_kernel<MB><<<(unsigned)blocks, Bsgs3<MB>::W * 32>>>(cand, primes, meta, k, n_start, range, count);
}
static void launch_bsgs_res_mb(int mb, uint8_t* cand, const uint64_t* primes, const uint32_t* meta, uint64_t k,
                               uint32_t n_start, uint32_t range, uint64_t count) {
    switch (mb) {
    case 5:  launch_bsgs_res<5>(cand, primes, meta, k, n_start, range, count); break;
    case 6:  launch_bsgs_res<6>(cand, primes, meta, k, n_start, range, count); break;
    case 7:  launch_bsgs_res<7>(cand, primes, meta, k, n_start, range, count); break;
    case 8:  launch_bsgs_res<8>(cand, primes, meta, k, n_start, range, count); break;
    case 9:  launch_bsgs_res<9>(cand, primes, meta, k, n_start, range, count); break;
    default: launch_bsgs_res<10>(cand, primes, meta, k, n_start, range, count); break;
    }
}
// m for a bucket: the smallest 4 m + ceil(R/m), m = 2^5 .. 2^10, R = the strided range of the bucket's smallest M
static int bsgs_res_pick_mb(uint32_t r) {
    int best = 5; uint64_t best_cost = ~0ULL;
    for (int mb = 5; mb <= 10; ++mb) {
        const uint64_t m = 1ULL << mb, cost = 4 * m + (r + m - 1) / m;
        if (cost < best_cost) { best_cost = cost; best = mb; }
    }
    return best;
}

static uint32_t* d_res_meta = nullptr;              // res_filter per prime of the batch
static uint64_t* d_res_p = nullptr;                 // the bucket lists: primes ...
static uint32_t* d_res_meta2 = nullptr;             // ... and their meta
static int* d_res_cnt = nullptr;                    // [counts | cursors], 2 x RES_BUCKETS
static uint64_t d_res_cap = 0;
static void res_free() {
    if (d_res_meta) { cudaFree(d_res_meta); d_res_meta = nullptr; }
    if (d_res_p) { cudaFree(d_res_p); d_res_p = nullptr; }
    if (d_res_meta2) { cudaFree(d_res_meta2); d_res_meta2 = nullptr; }
    if (d_res_cnt) { cudaFree(d_res_cnt); d_res_cnt = nullptr; }
    d_res_cap = 0;
}

// m = 2^MB for a range: the smallest 4*m + ceil(R/m) over MB = 8..10 (LOTR_NSIEVE_MB=8..11 forces it). A baby step
// (atomicCAS into the table) costs ~4 giant steps (measured: R = 200k best at m=256, R = 1M at m=512) -> m ~ sqrt(R)/2
static int bsgs3_pick_mb(uint32_t range) {
    const char* e = std::getenv("LOTR_NSIEVE_MB");
    if (e && *e) { int v = std::atoi(e); if (v >= 8 && v <= 11) return v; }
    int best = 8; uint64_t best_cost = ~0ULL;
    for (int mb = 8; mb <= 10; ++mb) {
        const uint64_t m = 1ULL << mb, cost = 4 * m + (range + m - 1) / m;
        if (cost < best_cost) { best_cost = cost; best = mb; }
    }
    return best;
}

static uint64_t g_primes_tested = 0;                // the primes checked since init_gpu_sieve (the p/s rate)
extern "C" uint64_t gpu_sieve_primes_tested(void) { return g_primes_tested; }

extern "C" void init_gpu_sieve(size_t range_size, uint64_t max_primes_per_batch) {
    current_range_size = range_size;
    g_primes_tested = 0;
    
    // Guard against double allocation
    if (d_is_candidate) cudaFree(d_is_candidate);
    if (d_internal_prime_batch) cudaFree(d_internal_prime_batch);
    if (d_internal_prime_count) cudaFree(d_internal_prime_count);

    cudaError_t e1 = cudaMalloc(&d_is_candidate, range_size * sizeof(uint8_t));
    cudaError_t e2 = cudaMalloc(&d_internal_prime_batch, max_primes_per_batch * sizeof(uint64_t));
    cudaError_t e3 = cudaMalloc(&d_internal_prime_count, sizeof(int));
    
    if (e1 != cudaSuccess || e2 != cudaSuccess || e3 != cudaSuccess) {
        printf("\n[FATAL] init_gpu_sieve failed to allocate VRAM! Ensure no other process (like Jupyter/PyTorch) is holding the GPU memory.\n");
        exit(1);
    }

    cudaMemset(d_is_candidate, 1, range_size * sizeof(uint8_t)); 
    cudaMemset(d_internal_prime_count, 0, sizeof(int));
}
extern "C" void process_prime_batch_gpu_from_vram(uint32_t n, uint64_t k_start, uint64_t k_end) {
    int current_count = 0;
    cudaMemcpy(&current_count, d_internal_prime_count, sizeof(int), cudaMemcpyDeviceToHost);

    if (current_count > 0) {
        g_primes_tested += (uint64_t)current_count;
        int threads = 256;
        int blocks = (current_count + threads - 1) / threads;

        SieveTimer _t_chk(g_t_check);
        check_proth_candidates_kernel_fast<<<blocks, threads>>>(d_is_candidate, d_internal_prime_batch, n, k_start, k_end, current_count);
        
        
        cudaError_t err = cudaDeviceSynchronize();
        if (err != cudaSuccess) {
            printf("\n[FATAL KERNEL ERROR] Card killed during Proth FFT! Reason: %s\n", cudaGetErrorString(err));
        }
        
        cudaMemset(d_internal_prime_count, 0, sizeof(int));
    }
}

extern "C" void flush_prime_batch_gpu_from_vram(uint32_t n, uint64_t k_start, uint64_t k_end) {
    process_prime_batch_gpu_from_vram(n, k_start, k_end);
}




extern "C" void init_sparse_gpu_sieve(const uint64_t* h_ks, uint32_t num_ks, uint64_t max_primes_per_batch) {
    current_num_ks = num_ks;

    // Sort k: the fast sieve checks membership with a binary search. The permutation is undone in finalize,
    // so for the caller the input and output order stays the same.
    g_sparse_perm.resize(num_ks);
    for (uint32_t i = 0; i < num_ks; ++i) g_sparse_perm[i] = i;
    std::sort(g_sparse_perm.begin(), g_sparse_perm.end(), [&](uint32_t a, uint32_t b) { return h_ks[a] < h_ks[b]; });
    std::vector<uint64_t> sorted_ks(num_ks);
    for (uint32_t i = 0; i < num_ks; ++i) sorted_ks[i] = h_ks[g_sparse_perm[i]];
    g_sparse_kmin = num_ks ? sorted_ks.front() : 0;
    g_sparse_kmax = num_ks ? sorted_ks.back() : 0;

    cudaMalloc(&d_sparse_is_active, num_ks * sizeof(uint8_t));
    cudaMalloc(&d_sparse_ks, num_ks * sizeof(uint64_t));

    cudaMemset(d_sparse_is_active, 1, num_ks * sizeof(uint8_t));
    cudaMemcpy(d_sparse_ks, sorted_ks.data(), num_ks * sizeof(uint64_t), cudaMemcpyHostToDevice);

    cudaMalloc(&d_internal_prime_batch, max_primes_per_batch * sizeof(uint64_t));
    cudaMalloc(&d_internal_prime_count, sizeof(int));
    cudaMemset(d_internal_prime_count, 0, sizeof(int));
    g_t_gen = g_t_extract = g_t_check = 0.0;
}

extern "C" void process_sparse_prime_batch_gpu_from_vram(uint32_t n) {
    int current_count = 0;
    cudaMemcpy(&current_count, d_internal_prime_count, sizeof(int), cudaMemcpyDeviceToHost);

    if (current_count > 0) {
        SieveTimer _t(g_t_check);
        int threads = 256;
        int blocks = (current_count + threads - 1) / threads;

        check_sparse_candidates_kernel_fast<<<blocks, threads>>>(
            d_sparse_is_active, d_sparse_ks, current_num_ks, g_sparse_kmin, g_sparse_kmax,
            d_internal_prime_batch, current_count, n
        );
        cudaError_t err = cudaDeviceSynchronize();
        if (err != cudaSuccess) {
            printf("\n[FATAL KERNEL ERROR] Sparse sieve kernel error: %s\n", cudaGetErrorString(err));
        }
        cudaMemset(d_internal_prime_count, 0, sizeof(int));
    }
}

extern "C" void flush_sparse_prime_batch_gpu_from_vram(uint32_t n) {
    process_sparse_prime_batch_gpu_from_vram(n);
}

extern "C" void finalize_sparse_gpu_sieve(uint8_t* h_is_active) {
    std::vector<uint8_t> tmp(current_num_ks);
    cudaMemcpy(tmp.data(), d_sparse_is_active, current_num_ks * sizeof(uint8_t), cudaMemcpyDeviceToHost);
    for (uint32_t i = 0; i < current_num_ks; ++i) h_is_active[g_sparse_perm[i]] = tmp[i];
    sieve_prof_print("SPARSE");

    cudaFree(d_sparse_is_active);
    cudaFree(d_sparse_ks);

    if (d_internal_prime_batch != nullptr) { cudaFree(d_internal_prime_batch); d_internal_prime_batch = nullptr; }
    if (d_internal_prime_count != nullptr) { cudaFree(d_internal_prime_count); d_internal_prime_count = nullptr; }
    if (d_vram_bit_mask != nullptr) { cudaFree(d_vram_bit_mask); d_vram_bit_mask = nullptr; }
}

// Sparse sieve of (k, n) pairs with several n: init sorts the pairs by (n, k) and builds the segments; finalize returns
// is_active in the input order.
static uint32_t* d_multi_seg_n = nullptr;
static uint32_t* d_multi_seg_off = nullptr;
static uint32_t g_multi_nseg = 0;

extern "C" uint32_t init_sparse_multi_gpu_sieve(const uint64_t* h_ks, const uint32_t* h_ns, uint32_t num, uint64_t max_primes_per_batch) {
    current_num_ks = num;
    g_sparse_perm.resize(num);
    for (uint32_t i = 0; i < num; ++i) g_sparse_perm[i] = i;
    std::sort(g_sparse_perm.begin(), g_sparse_perm.end(), [&](uint32_t a, uint32_t b) {
        return h_ns[a] != h_ns[b] ? h_ns[a] < h_ns[b] : h_ks[a] < h_ks[b];
    });
    std::vector<uint64_t> sorted_ks(num);
    std::vector<uint32_t> seg_n, seg_off;
    for (uint32_t i = 0; i < num; ++i) {
        const uint32_t j = g_sparse_perm[i];
        sorted_ks[i] = h_ks[j];
        if (seg_n.empty() || seg_n.back() != h_ns[j]) { seg_n.push_back(h_ns[j]); seg_off.push_back(i); }
    }
    seg_off.push_back(num);
    g_multi_nseg = (uint32_t)seg_n.size();

    cudaMalloc(&d_sparse_is_active, num * sizeof(uint8_t));
    cudaMalloc(&d_sparse_ks, num * sizeof(uint64_t));
    cudaMalloc(&d_multi_seg_n, seg_n.size() * sizeof(uint32_t));
    cudaMalloc(&d_multi_seg_off, seg_off.size() * sizeof(uint32_t));
    cudaMemset(d_sparse_is_active, 1, num * sizeof(uint8_t));
    cudaMemcpy(d_sparse_ks, sorted_ks.data(), num * sizeof(uint64_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_multi_seg_n, seg_n.data(), seg_n.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_multi_seg_off, seg_off.data(), seg_off.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);

    cudaMalloc(&d_internal_prime_batch, max_primes_per_batch * sizeof(uint64_t));
    cudaMalloc(&d_internal_prime_count, sizeof(int));
    cudaMemset(d_internal_prime_count, 0, sizeof(int));
    g_t_gen = g_t_extract = g_t_check = 0.0;
    return g_multi_nseg;
}

extern "C" void process_sparse_multi_prime_batch_gpu_from_vram(void) {
    int current_count = 0;
    cudaMemcpy(&current_count, d_internal_prime_count, sizeof(int), cudaMemcpyDeviceToHost);
    if (current_count > 0) {
        SieveTimer _t(g_t_check);
        const int threads = 256;
        const int blocks = (current_count + threads - 1) / threads;
        check_sparse_multi_kernel<<<blocks, threads>>>(d_sparse_is_active, d_sparse_ks, d_multi_seg_n, d_multi_seg_off,
                                                       g_multi_nseg, d_internal_prime_batch, (uint64_t)current_count);
        cudaError_t err = cudaDeviceSynchronize();
        if (err != cudaSuccess) printf("\n[FATAL KERNEL ERROR] Sparse sieve (several n) kernel error: %s\n", cudaGetErrorString(err));
        cudaMemset(d_internal_prime_count, 0, sizeof(int));
    }
}

extern "C" void finalize_sparse_multi_gpu_sieve(uint8_t* h_is_active) {
    finalize_sparse_gpu_sieve(h_is_active);
    if (d_multi_seg_n) { cudaFree(d_multi_seg_n); d_multi_seg_n = nullptr; }
    if (d_multi_seg_off) { cudaFree(d_multi_seg_off); d_multi_seg_off = nullptr; }
    g_multi_nseg = 0;
}

extern "C" void finalize_gpu_sieve(uint8_t* h_is_candidate) {
    cudaMemcpy(h_is_candidate, d_is_candidate, current_range_size * sizeof(uint8_t), cudaMemcpyDeviceToHost);
    sieve_prof_print("FULL/N-RANGE");

    if (d_is_candidate != nullptr) { cudaFree(d_is_candidate); d_is_candidate = nullptr; }
    if (d_internal_prime_batch != nullptr) { cudaFree(d_internal_prime_batch); d_internal_prime_batch = nullptr; }
    if (d_internal_prime_count != nullptr) { cudaFree(d_internal_prime_count); d_internal_prime_count = nullptr; }
    if (d_vram_bit_mask != nullptr) { cudaFree(d_vram_bit_mask); d_vram_bit_mask = nullptr; }
    if (d_small_primes_vram != nullptr) { cudaFree(d_small_primes_vram); d_small_primes_vram = nullptr; }
    qr_free();
    res_free();

    // CRITICAL: reset the state for further tests in the same process
    current_allocated_window_size = 0; 
}

// =========================================================================
// SIEVE FOR VARIABLE N (FIXED K)
// =========================================================================
// Wrapper called from C++
extern "C" void process_prime_batch_gpu_for_n_range(uint64_t k_val, uint32_t n_start, uint32_t n_end) {
    int current_count = 0;
    cudaMemcpy(&current_count, d_internal_prime_count, sizeof(int), cudaMemcpyDeviceToHost);

    if (current_count > 0) {
        g_primes_tested += (uint64_t)current_count;
        SieveTimer _t_chk(g_t_check);
        const uint32_t range = n_end - n_start + 1;
        // LOTR_NSIEVE_BSGS: 0 = the plain walk, 1 = baby-step giant-step v1, 2 = v2, unset/other = v3
        static const int bsgs_mode = [] {
            const char* e = std::getenv("LOTR_NSIEVE_BSGS");
            return (e && *e == '0') ? 0 : (e && *e == '1') ? 1 : (e && *e == '2') ? 2 : 3;
        }();
        // LOTR_NSIEVE_QR: unset = the power residue filter, 1 = only the quadratic residue filter (5.8 release),
        // 0 = v3 without a filter (comparisons)
        static const int qr = [] {
            const char* e = std::getenv("LOTR_NSIEVE_QR");
            return (e && *e == '0') ? 0 : (e && *e == '1') ? 1 : 2;
        }();
        if (bsgs_mode != 0 && range >= BSGS_MIN_RANGE) {
            const int mb = (bsgs_mode == 3) ? bsgs3_pick_mb(range) : 8;
            static bool told = false;                // --detail only
            if (g_detail && !told) {
                std::printf("\n[SIEVE] N-range check: baby-step giant-step v%d, table %d per prime%s\n", bsgs_mode, 1 << mb,
                            bsgs_mode != 3 || !qr ? "" : qr == 1 ? ", quadratic residue filter" : ", power residue filter");
                told = true;
            }
            if (bsgs_mode == 1) {
                const uint64_t blocks = ((uint64_t)current_count + BSGS_WARPS - 1) / BSGS_WARPS;
                check_n_range_bsgs_kernel<<<(unsigned)blocks, BSGS_WARPS * 32>>>(d_is_candidate, d_internal_prime_batch, k_val, n_start, range, current_count);
            } else if (bsgs_mode == 2) {
                const uint64_t blocks = ((uint64_t)current_count + BSGS2_WARPS - 1) / BSGS2_WARPS;
                check_n_range_bsgs2_kernel<<<(unsigned)blocks, BSGS2_WARPS * 32>>>(d_is_candidate, d_internal_prime_batch, k_val, n_start, range, current_count);
            } else if (qr == 2) {                    // the power residue filter: meta + counts, bucket lists, one launch per bucket
                const uint64_t cnt = (uint64_t)current_count;
                if (cnt > d_res_cap) {
                    res_free();
                    if (cudaMalloc(&d_res_meta, cnt * sizeof(uint32_t)) != cudaSuccess ||
                        cudaMalloc(&d_res_p, cnt * sizeof(uint64_t)) != cudaSuccess ||
                        cudaMalloc(&d_res_meta2, cnt * sizeof(uint32_t)) != cudaSuccess ||
                        cudaMalloc(&d_res_cnt, 2 * RES_BUCKETS * sizeof(int)) != cudaSuccess) {
                        printf("\n[FATAL] the power residue filter: no VRAM for %llu primes\n", (unsigned long long)cnt);
                        exit(1);
                    }
                    d_res_cap = cnt;
                }
                const unsigned blocks = (unsigned)((cnt + 255) / 256);
                cudaMemset(d_res_cnt, 0, RES_BUCKETS * sizeof(int));
                bsgs_res_split_kernel<<<blocks, 256>>>(d_internal_prime_batch, cnt, k_val, n_start, range, d_res_meta, d_res_cnt);
                int nb[RES_BUCKETS], off[RES_BUCKETS], kept = 0;
                cudaMemcpy(nb, d_res_cnt, RES_BUCKETS * sizeof(int), cudaMemcpyDeviceToHost);
                for (int b = 0; b < RES_BUCKETS; ++b) { off[b] = kept; kept += nb[b]; }
                cudaMemcpy(d_res_cnt + RES_BUCKETS, off, RES_BUCKETS * sizeof(int), cudaMemcpyHostToDevice);
                bsgs_res_scatter_kernel<<<blocks, 256>>>(d_internal_prime_batch, d_res_meta, cnt, d_res_cnt + RES_BUCKETS,
                                                         d_res_p, d_res_meta2);
                static bool told3 = false;
                if (g_detail && !told3) {
                    std::printf("[SIEVE] power residue filter: %d of %d primes skipped; by stride M (2^b..2^(b+1)-1):",
                                current_count - kept, current_count);
                    for (int b = 0; b < RES_BUCKETS; ++b) if (nb[b]) std::printf(" %d:%d", 1 << b, nb[b]);
                    std::printf("\n");
                    told3 = true;
                }
                for (int b = 0; b < RES_BUCKETS; ++b) {
                    if (!nb[b]) continue;
                    const uint32_t rb = (range + (1u << b) - 1) >> b;
                    launch_bsgs_res_mb(bsgs_res_pick_mb(rb), d_is_candidate, d_res_p + off[b], d_res_meta2 + off[b], k_val,
                                       n_start, range, (uint64_t)nb[b]);
                }
            } else if (qr) {                         // split into the full and the half list, then one launch each
                const uint64_t cnt = (uint64_t)current_count;
                if (cnt > d_qr_cap) {
                    qr_free();
                    if (cudaMalloc(&d_qr_lists, 2 * cnt * sizeof(uint64_t)) != cudaSuccess ||
                        cudaMalloc(&d_qr_cnt, 2 * sizeof(int)) != cudaSuccess) {
                        printf("\n[FATAL] the quadratic residue split: no VRAM for %llu primes\n", (unsigned long long)cnt);
                        exit(1);
                    }
                    d_qr_cap = cnt;
                }
                uint64_t* d_full = d_qr_lists;
                uint64_t* d_half = d_qr_lists + d_qr_cap;
                cudaMemset(d_qr_cnt, 0, 2 * sizeof(int));
                bsgs_qr_split_kernel<<<(unsigned)((cnt + 255) / 256), 256>>>(d_internal_prime_batch, cnt, k_val, d_full, d_half, d_qr_cnt);
                int nc[2] = { 0, 0 };
                cudaMemcpy(nc, d_qr_cnt, 2 * sizeof(int), cudaMemcpyDeviceToHost);
                const int mb_half = bsgs3_pick_mb((range + 1) / 2);
                static bool told2 = false;
                if (g_detail && !told2) {
                    std::printf("[SIEVE] quadratic residue split: %d full (m %d), %d half range (m %d) of %d primes\n",
                                nc[0], 1 << mb, nc[1], 1 << mb_half, current_count);
                    told2 = true;
                }
                launch_bsgs3_mb(mb, d_is_candidate, d_full, k_val, n_start, range, (uint64_t)nc[0], 1);
                launch_bsgs3_mb(mb_half, d_is_candidate, d_half, k_val, n_start, range, (uint64_t)nc[1], 1);
            } else {
                launch_bsgs3_mb(mb, d_is_candidate, d_internal_prime_batch, k_val, n_start, range, (uint64_t)current_count, 0);
            }
        } else {
            int threads = 256;
            int blocks = (current_count + threads - 1) / threads;
            check_proth_candidates_n_range_kernel_fast<<<blocks, threads>>>(d_is_candidate, d_internal_prime_batch, k_val, n_start, n_end, current_count);
        }

        cudaError_t err = cudaDeviceSynchronize();
        if (err != cudaSuccess) {
            printf("\n[FATAL KERNEL ERROR] N-Range Kernel Error: %s\n", cudaGetErrorString(err));
        }
        
        cudaMemset(d_internal_prime_count, 0, sizeof(int));
    }
}

extern "C" void flush_prime_batch_gpu_for_n_range(uint64_t k_val, uint32_t n_start, uint32_t n_end) {
    process_prime_batch_gpu_for_n_range(k_val, n_start, n_end);
}

extern "C" void set_gpu_sieve_mask(const uint8_t* h_mask, size_t size) {
    if (d_is_candidate) {
        cudaMemcpy(d_is_candidate, h_mask, size * sizeof(uint8_t), cudaMemcpyHostToDevice);
    }
}

