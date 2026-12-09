// Copyright (C) Damian Koba.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

// P-1 factoring before the Proth test on the card (--pm1 B1, --pm1-b2 B2; pm1.cpp). Pollard's method: a prime p | N
// with p - 1 = (B1-smooth part) x (at most one prime q <= B2) divides gcd(3^(E*q) - 1, N), E = prod of the prime
// powers <= B1. Stage 1: x = 3^E by squarings and products with stored transforms of small odd powers of 3 (a sliding
// window). Stage 2 (B1 < q <= B2): q = k*D +- j (j < D/2, gcd(j, D) = 1), and x^((kD)^2) - x^(j^2) holds both
// (kD)^2 - j^2 = (kD - j)(kD + j): one product per pair of candidates, the x^(j^2) as stored transforms (as many as the
// card memory holds: D = 210 .. 2310), the giant steps x^((kD)^2) by two products each.

#include <cstdint>
#include <string>
#include <functional>
#include <gmp.h>

struct GpuEngine;

void pm1_set_bounds(uint64_t B1, uint64_t B2);   // B1 = 0: off; B2 = 0: 30 x B1
bool pm1_enabled();
// --pm1-only: P-1 alone, no Proth test afterwards (the candidates without a factor are tested later; their P-1 is then
// skipped through pm1_done.txt)
void pm1_set_only(bool on);
bool pm1_only();
uint64_t pm1_b1();
uint64_t pm1_b2();
// the work of one P-1 with the current bounds in units of about one squaring (stage 1 + stage 2, an estimate): the
// batch ETA of --pm1-only (Pm1Out::work reports them as the run goes)
uint64_t pm1_units();
bool pm1_done_before(uint64_t k, unsigned n);   // in pm1_done.txt with these bounds (or larger): skipped

struct Pm1Out {
    std::function<void(const std::string&)> live;   // the progress (in place in a terminal); may be empty
    std::function<void(const std::string&)> line;   // a normal line
    std::function<void(uint64_t)> work;             // work units done since the last call (pm1_units in all); may be empty
};
// P-1 of N = k*2^n + 1 on g (the engine of the test: its slots and T buffers are used and freed again; the caller
// loads its own values afterwards). 1 = a factor found (the composite.txt line written, the P-1 checkpoint removed),
// 0 = no factor (pm1_done.txt line) or already done before. A CUDA error throws (the checkpoint pm1_k*_n*.bin kept).
int pm1_run_gpu(GpuEngine* g, uint64_t k, unsigned n, const mpz_t N, const Pm1Out& out);
