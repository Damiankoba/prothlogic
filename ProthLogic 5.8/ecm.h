// Copyright (C) Damian Koba.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

// ECM (Lenstra's elliptic curve method) on the card before the Proth test, after P-1 (--ecm B1, --ecm-b2 B2,
// --ecm-curves C; ecm.cpp). Montgomery curves B y^2 = x^3 + A x^2 + x in Suyama's parametrization (sigma = 6, 7, ...:
// the group order is divisible by 12), x-only coordinates (X:Z). A prime p | N is found when the order of the curve
// mod p is B1-smooth except for at most one prime q <= B2. Stage 1: the Montgomery ladder over E = the product of the
// prime powers <= B1. Stage 2 (B1 < q <= B2): q = m*D +- j, the product of X_m Z_j - X_j Z_m (j D the baby steps, m D Q
// the giant steps).

#include <cstdint>
#include <gmp.h>
#include "pm1.h"   // Pm1Out

struct GpuEngine;

void ecm_set(uint64_t B1, uint64_t B2, unsigned curves);   // B1 = 0: off; B2 = 0: 100 x B1; curves = 0: 40
bool ecm_enabled();
uint64_t ecm_b1();
uint64_t ecm_b2();
unsigned ecm_curves();
// the work of all curves of one candidate in units of about one squaring (an estimate: the batch ETA of --ecm-only)
uint64_t ecm_units();
bool ecm_done_before(uint64_t k, unsigned n);   // in ecm_done.txt with these bounds and curves (or more): skipped
// ECM of N = k*2^n + 1 on g (the engine of the test: its slots and T buffers are used and freed again; the caller loads
// its own values afterwards). 1 = a factor found (the composite.txt line written, the checkpoint removed), 0 = no
// factor (ecm_done.txt line) or already done before. A CUDA error throws (the checkpoint ecm_k*_n*.bin kept).
int ecm_run_gpu(GpuEngine* g, uint64_t k, unsigned n, const mpz_t N, const Pm1Out& out);
