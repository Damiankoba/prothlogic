// Copyright (C) Damian Koba.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdint>
#include <utility>
#include <vector>

// Sieve of a list of k*2^n+1 (pairs k, n) on the CPU, no card: every odd m in [pstart, pmax) without a factor below
// 2^20 is checked (primes and such composites - a composite divisor removes a candidate just as well):
// k*2^n+1 == 0 (mod m)  <=>  k == -2^-n (mod m), and as k < m that is k == m - (2^-n mod m).
// For lists with few N close together (the span of N at most CPU_SIEVE_MAX_SPAN): one power 2^-n0 per m, the next N
// by halving. Checkpoint cpusieve_<list>.ck every 5 minutes (resumed by the same command).
// *ok = false (and the list unchanged) when the list or the range does not suit the CPU sieve.
constexpr unsigned CPU_SIEVE_MAX_SPAN = 4096;

std::vector<std::pair<uint64_t, unsigned>> execute_cpu_multi_sieve(
    const std::vector<std::pair<uint64_t, unsigned>>& pairs, uint64_t pstart, uint64_t pmax, int threads, bool* ok);
