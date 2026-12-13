# ProthLogic 5.8: Architecture

This page explains how ProthLogic 5.8 works inside: how a test runs, how the CPU and GPU engines square
large numbers, and how the sieve works. It is meant for readers who want to understand or change the code.

## Contents

1. [The big picture](#1-the-big-picture)
2. [Source files](#2-source-files)
3. [One Proth test](#3-one-proth-test)
4. [The CPU engine](#4-the-cpu-engine)
5. [The GPU engines](#5-the-gpu-engines)
6. [Sieving and factoring](#6-sieving-and-factoring)
7. [Running many tests: workers and the card](#7-running-many-tests-workers-and-the-card)
8. [Glossary](#8-glossary)

Technical words are explained briefly in the [glossary](#8-glossary) at the end.

---

## 1. The big picture

```
command line (cli.cpp)
   │
   ├─ sieve on the GPU (presieve_core.cpp → gpu_engine.cu)      removes candidates with small factors
   ├─ or sieve of a list on the CPU (cpu_sieve.cpp)             the same, deeper, while the card tests
   │
   └─ list of candidates
         │
         dispatch (dcore.cpp)                                    calibration, queue, workers, pinning
           ├─ CPU workers  → Proth test (proth_logic.cpp) → CPU engine (fft_engine.cpp, fft_pack_vbmi.cpp)
           └─ card workers → [P-1 (pm1.cpp), ECM (ecm.cpp)] → Proth test (proth_logic.cpp)
                                                              → GPU engine (gpu_proth_engine.cu, gpu_hybrid.cuh)
                                     │
                      result lines, primes.txt, composite.txt, checkpoints
```

The same test code runs on the CPU and on the GPU. Only the engine that squares the numbers is different.
This is why checkpoints and results are the same on both.

---

## 2. Source files

| File | Contents |
|---|---|
| `cli.cpp` | command-line options, reading candidate files, choosing the mode, the start of the program |
| `dcore.cpp` | dispatch: CPU calibration, the queue, workers and threads, pinning, `--tune`, the card workers |
| `worker.cpp` | runs one task on one worker |
| `pipeline_proth.cpp` | turns a list of k into tasks |
| `auto_config.cpp` | automatic number of workers |
| `proth_logic.cpp` | the Proth test itself (CPU and GPU), the Gerbicz–Li check, progress lines, results |
| `checkpoint_manager.cpp` | writing and reading checkpoints safely |
| `storage_core.cpp` | appending result lines to files |
| `fft_engine.cpp` | the CPU transforms: Stockham, two-pass Bailey, batch-8 column kernels, IBDWT |
| `fft_pack_vbmi.cpp` | the CPU digit conversion (pack), carries and reduction mod N (unpack) |
| `fft_factorizer.cpp` | splits a transform length into radix steps |
| `fft_types.h` | the CPU engine context (`FFTContext`) |
| `gpu_proth_engine.cu` | the GPU API, the classic GPU engine, choosing the engine and the number of candidates |
| `gpu_hybrid.cuh` | the hybrid GPU engine (included by `gpu_proth_engine.cu`) |
| `gpu_engine.cu` | the GPU sieve |
| `presieve_core.cpp` | the sieve driver on the CPU side |
| `cpu_sieve.cpp` | the sieve of a candidate list on CPU threads (`--sieve-cpu`) |
| `pm1.cpp` | P-1 factoring on the card (`--pm1`) |
| `ecm.cpp` | ECM factoring on the card (`--ecm`) |
| `fft_stub.cpp`, `gpu_stub.cpp` | empty stand-ins for builds without the CPU engine or without CUDA |
| `build.sh` | detects the hardware and builds |

---

## 3. One Proth test

### The test

For N = k·2ⁿ + 1, the program picks a base *a* with Jacobi symbol (a/N) = −1 and computes

    a^((N−1)/2) = (a^k)^(2^(n−1))  mod N

as a^k (a short GMP power) followed by n − 1 squarings. N is prime exactly when the result is N − 1.
The squarings take almost all of the time, so they are what the engines do.

### The scaled form

Reducing a product modulo N normally needs a division. ProthLogic avoids it.
Because k·2ⁿ ≡ −1 (mod N), a square S split at bit n as S = L + H·2ⁿ gives

    −k·S ≡ H − k·L   (mod N)

This needs only a multiplication by the small k and a subtraction. The program therefore stores
Y = X·2ⁿ mod N instead of X. Then −k·Y² = X²·2ⁿ, which is again in the same form, so every squaring keeps it.
The conversion to and from Y happens only at the start, when saving a checkpoint, and at the end.
Checkpoints always hold the plain X, so they do not depend on the engine.

### The Gerbicz–Li check

The squarings are done in blocks of L × M squarings (256 × 256 by default on the CPU, 512 × 512 on the GPU). Let v₀ be the value at the start
of a block and vⱼ the value after j·L squarings. During the block the program also keeps the product

    d = v₀ · v₁ · … · v_(M−1)

Squaring each factor L times turns d into v₁ · … · v_M, so at the end

    v₀ · d^(2^L) ≡ d · v_M   (mod N)

must hold. Checking this costs L extra squarings and M + 1 products, about 1% of the block.
A wrong bit anywhere in the block breaks the equation with near certainty. Then the block is repeated
from v₀, which was itself verified. Only verified values are saved.

### Checkpoints

After every verified block the plain X is written to a temporary file, which is then renamed over the
old checkpoint, so a crash never leaves a half-written file. Large checkpoints are also flushed to disk
(`fsync`). The time spent so far goes to a `.time` file next to it.

---

## 4. The CPU engine

The CPU engine multiplies with floating-point FFTs using AVX-512.

### Digits

The number is cut into digits of B bits (16 by default, up to 20). The digits are **balanced**: each lies
between −2^(B−1) and 2^(B−1) instead of 0 and 2^B. This makes the values in the transform much smaller
and lowers the rounding error by about two orders of magnitude.

The balanced digits are computed without a carry chain. With f the B-bit fields of x and h the top bit
of each field,

    d_i = f_i − h_i·2^B + h_(i−1)

The terms telescope, so the sum of d_i·2^(B·i) is exactly x. In the large transforms this step is done
inside the first pass, so it needs no pass over memory of its own.

### The square through a real FFT

A square of a number with 2N digits needs a transform of the product, which has twice as many digits.
ProthLogic stores the 2N real digits as N complex numbers (even digits in the real part, odd in the imaginary part)
and fills the upper half with zeros. One forward FFT, one step that squares the spectrum and untangles the
even and odd parts, and one inverse FFT give the square. That is two transforms per squaring.

### Transform layout

For large lengths the transform is split as a matrix (two-pass Bailey):

1. **pass A:** transforms of the columns;
2. **middle:** twiddle factors, transforms of the rows, the squaring of the spectrum and the inverse row
   transforms, all in one pass while the data is in the cache;
3. **pass B':** the inverse column transforms.

So each squaring reads and writes the data about three times. The column transforms work on 8 columns at once,
one column per AVX-512 lane ("batch-8"). Supported lengths are 2ᵖ, 3·2ᵖ and 7·2ᵖ, so the length can follow the
number size closely.

### The IBDWT

For small k there is a second method, the irrational-base discrete weighted transform. It puts L digits of
varying size (positions e_j = ⌈j·β⌉, β = (n + log₂k)/L) into the transform and multiplies them by weights
a_j = 2^(e_j − j·β). With these weights the cyclic convolution is exactly the product modulo k·2ⁿ + 1 up to
the factor k, and no zero padding is needed: the transform is half as long.

The price is precision: the weights lose about ½·log₂k bits per digit. So the IBDWT wins for small k and
is not used for large k. The calibration decides (see below).

For long runs the IBDWT keeps the digits in its own form between squarings and merges the last pass of
one squaring with the first pass of the next. This saves a full pass over memory each time.

### Reduction modulo N

After the inverse transform the coefficients are rounded to integers, the carries are propagated
(8 independent carry chains in the 8 AVX-512 lanes, then joined) and the scaled reduction H − k·L
from section 3 brings the value back below N. All of these steps run in parallel over the threads.

### Calibration and self-tests

Before a batch, the program tries the possible lengths for the largest n and k of the batch, smallest first:

- each length must pass a **self-test**: the square of a random number is compared with GMP;
- 100 squarings measure the **rounding error**, which must stay well below the limit.

The shortest length that passes is used. During the run the rounding error of every block is checked again
(`Max Err` must stay below 0.45).

---

## 5. The GPU engines

The GPU engines use number-theoretic transforms (NTT): transforms modulo primes below 2³¹.
Integer arithmetic is exact, so there is no rounding error. The result is recovered from several primes
with the Chinese remainder theorem (CRT).

The arithmetic modulo p uses Montgomery multiplication on 32-bit words.

### The classic engine

- primes of the form c·2^e + 1 (15·2²⁷+1, 27·2²⁶+1, 7·2²⁶+1, 45·2²⁴+1), 3 or 4 of them;
- the number is stored as digits of b bits, zero-padded to twice its length;
- forward NTT, pointwise square, inverse NTT;
- CRT (Garner's method) gives each exact coefficient, then the coefficients are split into b-bit parts,
  summed per position, and the scaled reduction is applied;
- a few neighbour passes bring the digits back to nearly balanced form. A digit is never brought to the
  canonical form, so no long carry chain is needed on the card.

### The hybrid engine

The hybrid engine removes the zero padding, like the IBDWT on the CPU, but with exact arithmetic.

- primes of the form p = c·2^e − 1, with p ≡ 3 (mod 4). For such p, −1 is not a square, so
  GF(p²) = F_p[i] with i² = −1 exists: "complex numbers modulo p". One of the primes is 2³¹ − 1;
- the weighted convolution of length L becomes a cyclic transform of length L/2 over GF(p²);
- the weights need an L-th root of k·2ⁿ modulo p, so the primes are chosen for each k;
- the transform is half as long as in the classic engine and uses a complex value per pair of digits,
  which moves much less data.

How the bound works: every output coefficient must stay below half the product P of the primes, so that the
CRT gives it exactly. The plan chooses the digit size and the number of primes so that this holds for the
**worst case** of the input, not just a typical one.

### Wide digits

For large numbers the hybrid engine can use digits of about 80 bits with 6 or 7 primes, instead of 40 bits
with 3 or 4. The transform is then half as long again. With 7 primes the bound holds for the worst case.
With 6 primes it holds for the typical size of the coefficients, and the Gerbicz–Li check guards the rest.

### Mixed length

The transform lengths need not be powers of two. For the largest sizes the 7-prime wide plan can also use the
length 7·2¹⁹ digits (7·2¹⁸ complex values). For 100 million digits this means digits of about 91 bits at 7·2¹⁹
instead of about 80 bits at 2²², so about 12.5% less data per squaring. The primes are the 31-bit primes
c·7·2¹⁹ − 1, so that 7 divides p + 1 and GF(p²) has the roots of unity of order 7·2ᵉ; the block pass then has a
radix-7 step (blocks of 3584 values).

The same idea works at a small size: around n = 5 million the plan can use 7·2¹³ digits (7·2¹² complex values)
of about 88 bits instead of 2¹⁶ digits of about 77 bits, again with 7 primes, so again 12.5% less data. Here the
whole transform is one radix-8 pass over 8 rows of 3584 values (the digits are packed in the same pass), then
the same radix-7 block pass. This size is taken only when the worst-case bound holds. Measured on an RTX 5080
with 5 candidates at once: a test of k·2⁵⁰⁰⁰⁰⁰⁰ + 1 takes about 10% less time, with the same RES64.

For some k the worst-case bound does not fit at this length, while the bound for the typical size of the
coefficients still has a margin of 4 bits. Such a plan is marked *statistical*: the Gerbicz–Li check guards it, and
two failed checks in a row rebuild the engine with a worst-case plan. `LOTR_GPU_MIX=0` turns the mixed length off.

### Structure of one squaring on the card

For the largest sizes (for example 100 million digits, 2²¹ complex values × 7 primes) a squaring is four
passes over memory:

1. **column pass, forward:** the digits are packed into GF(p²) with their weights, and the outer levels of
   the transform are computed on tiles of 8 columns held in shared memory;
2. **block pass:** the lowest 12 levels of the forward transform, the pointwise square and the lowest 12 levels
   of the inverse transform, on blocks of 4096 values;
3. **column pass, inverse:** the outer levels of the inverse transform;
4. **CRT pass:** unweighting, CRT, splitting into digits, the wrap-around correction for k·2ⁿ and the neighbour
   passes, all in one kernel.

A whole batch of squarings is recorded once as a CUDA Graph and replayed, so the CPU does almost nothing.

### Choosing the engine and the plan

- the hybrid engine is used whenever it has a plan for n and k (from 2¹⁴ complex values on);
- for large numbers the normal plan and the 7-prime wide plan are timed against each other, both are checked
  to give the same value, and the faster one is kept;
- for large k without a hybrid plan, the classic engine is timed against the 7-prime wide plan in the same way;
- small candidates share the card: a quick test measures 1, 2, 3, ... candidates at once and keeps the fastest.

---

## 6. Sieving and factoring

### The GPU sieve

The sieve tries many primes p at once on the card. For each p it finds which candidates p divides.

**Fixed n, range of k.** p divides k·2ⁿ + 1 exactly when k ≡ −2⁻ⁿ (mod p). One modular power per prime gives
that k, and every k ≡ it in the range is removed. Powers of 2 are computed with Montgomery arithmetic where
"multiply by 2" is only an addition.

**Fixed k, range of n.** p divides k·2ⁿ + 1 exactly when k·2ⁿ ≡ −1 (mod p). This is a discrete logarithm,
solved by **baby-step giant-step**. Write n = n₀ + g·m + j with 0 ≤ j < m:

- baby steps: the m values −2⁻ʲ go into a hash table in shared memory (each step is one halving mod p);
- giant steps: c = k·2^(n₀+g·m) for g = 0, 1, 2, ... (one multiplication each), each looked up in the table.

A match gives n = n₀ + g·m + j. A range of R values of n costs about m + R/m steps instead of R, and m is chosen
near √R / 2. One warp (a group of 32 GPU threads that run together) handles one prime. Table entries are short fingerprints; every match is checked exactly,
so a fingerprint clash can never remove a candidate by mistake.

**Quadratic residue filter.** Before the search, one Jacobi symbol (−k | p) tells a lot about the answer
(public math: 2 is a square mod p exactly when p ≡ ±1 (mod 8)):

- p ≡ ±1 (mod 8): every 2ⁿ is a square mod p, so if −k is not a square, k·2ⁿ ≡ −1 has no solution and the
  whole prime is skipped (about a quarter of all primes);
- p ≡ ±3 (mod 8): 2ⁿ is a square only for even n, so the symbol fixes the parity of n, and the search walks
  over powers of 4 through half of the range.

The primes are split on the card into a "full range" list and a "half range" list, and each list gets its
own launch with its own table size, so warps of one block do equal work. Together this halves the work per
prime; the list of survivors is identical.

**Power residue filter.** The same idea works for every small prime power q^e that divides p − 1; ProthLogic
uses 2, 4, 8, 16, 3, 9, 5 and 7. From k·2ⁿ ≡ −1 it follows that 2ⁿ·(−k) ≡ 1, and raising both sides to
h = (p − 1)/q^e moves them into the subgroup of order q^e: aⁿ·c ≡ 1 with a = 2^h and c = (−k)^h. Either c is not
a power of a (then no n exists and the prime is skipped), or n is fixed modulo the order of a (at most 16 values
to try). The classes of all q are combined with the Chinese remainder theorem into n ≡ r (mod M), and the
baby-step giant-step search runs only over n = n₀ + M·i, with the base 2^M. About 43% of the primes are skipped
and the mean step M is about 26; the work per prime is about 1.5 to 2 times smaller than with the quadratic
residue filter alone. The primes are grouped by M, and each group gets its own launch and table size.
`LOTR_NSIEVE_QR=1` uses only the quadratic residue filter, `LOTR_NSIEVE_QR=0` no filter (for comparisons);
the list of survivors is the same in all three cases.

The primes themselves are produced on the card with a segmented sieve of Eratosthenes. The work in a window is
spread evenly over the threads: the primes 3 to 31 by a wheel (each 64-bit word starts as the mask of the numbers
without these factors, no loop per prime), the primes up to 8191 by one warp per prime (the lanes mark multiples
32·p apart), the rest by one thread per prime. The primes are then read out with one thread per 32-bit word and
one atomic addition per warp. Together with the next point this made a list sieve about 2.8 times faster (RTX
5080, a list of 1171 candidates of ~41 million digits sieved at 10¹⁵).

**Fewer primes for the windows.** In the sieves that check each number directly (lists, and a range of k for
one n), the windows are sieved only by the primes up to 3·10⁵. The numbers checked are then the primes and
some composites q without a small factor. That changes nothing in the result: a prime factor of such a q is
either below the start of the sieve or in the range, where it is checked itself, and q dividing a candidate is
a true factor anyway. The window generation becomes cheaper (the same list: 88.9 s with all primes, 76.2 s with the primes up to 3·10⁵).
The baby-step giant-step sieve over n still uses only primes, as its filters need the order of 2 mod p.

### The CPU sieve

`--sieve-cpu T` sieves a candidate file on T CPU threads, with no card, so the CPU can sieve a list deeper while
the card tests. It is meant for very large candidates with n close together (a span of at most 4096).

The same condition as above, k ≡ −2⁻ⁿ (mod m), is checked for every odd m in [`--pstart`, `--pmax`) that has no
factor below 2²⁰. Such an m need not be prime: a composite m that divides a candidate removes it just as well,
and it saves the exact sieve of Eratosthenes at that size. The numbers m come from a segmented sieve (blocks that
fit the L2 cache) with a precomputed pattern for 3·5·7·11·13. For each m, 2⁻ⁿ is one modular power in
Montgomery form (a square per bit, a halving for a 1 bit) for the smallest n, and every next n is one halving;
k = m − (2⁻ⁿ mod m) is then looked up in the sorted k values of that n. Four moduli run side by side, since their
multiplications are independent. The threads run at the lowest priority, and a checkpoint (`cpusieve_*.ck`) is
written every 5 minutes.

### P-1 and ECM on the card

For candidates of millions of digits, a factor beyond the reach of the sieve can still be found much faster
than the test.

- **P-1** (`pm1.cpp`): stage 1 computes x = 3^E with E the product of the prime powers up to B1, stage 2 covers
  one more prime q = mD ± j up to B2 through the differences x^((mD)²) − x^(j²) (one product per pair of primes);
  gcd(x − 1, N) and the gcd of the stage 2 product give the factor. A product costs
  about one squaring, because the multiplication by a stored transform is fused into the squaring passes.
- **ECM** (`ecm.cpp`): Montgomery curves with Suyama's parametrization (σ = 6, 7, ...), x-only arithmetic
  (doubling and differential addition, the Montgomery ladder in stage 1, baby steps and giant steps in stage 2).
  Each curve finds a factor p when the order of the curve mod p is smooth, so many curves give many chances.

Both keep every value on the card in the scaled form of the engine (sums, differences and products keep it), so
the gcd with N needs no conversion. The gcd runs on the CPU while the card goes on. Both write a checkpoint every
5 minutes, and a value read back with digits out of their bounds sends the run back to the last checkpoint.

---

## 7. Running many tests: workers and the card

### Workers

The queue holds the candidates. Each worker takes the next one, tests it with its threads, and takes the next.
With `--pin`, each worker and its threads are fixed to their own cores, and a worker stays inside one CCD
(core complex with its own L3 cache) when it fits.

### The card as a worker

With `--gpu` the card takes candidates from the same queue. It can run several engines at once, each with its
own CUDA stream and CPU thread, so several small candidates fill the card.

At the end of a batch the card often finishes its work long before a CPU worker that is still in the middle of a
large candidate. Then the card asks that worker to stop at its next checkpoint, loads the checkpoint and finishes
the test itself. The reported time is the sum of both parts.

### When something fails

| Problem | What happens |
|---|---|
| a block fails the Gerbicz–Li check | the block is repeated from its verified start |
| the rounding error on the CPU is too large | the block is rejected; the IBDWT moves to a longer length |
| the card fails 5 checks in a row, or a CUDA error | the candidate goes back to the CPU, from its checkpoint |
| the card has no plan for a candidate | the candidate goes to the CPU (with `--gpu-only` it is listed as not tested) |
| a checkpoint cannot be read | a loud warning, the file is kept as `.bad`, the test starts again |

---

## 8. Glossary

| Word | Meaning |
|---|---|
| AVX-512 | CPU instructions that work on 512 bits at once, for example 8 floating-point numbers of 64 bits |
| lane | one of those 8 numbers in an AVX-512 register; the 8 lanes are computed together |
| baby-step giant-step | a way to find n in k·2ⁿ ≡ −1 (mod p) with about √R steps instead of R (section 6) |
| balanced digits | digits between −2^(B−1) and 2^(B−1) instead of 0 and 2^B (section 4) |
| CCD | core complex: a group of CPU cores with its own L3 cache (6 or 8 cores on Ryzen) |
| CRT | Chinese remainder theorem: rebuilds a large number from its remainders modulo several primes |
| CUDA | NVIDIA's system for running programs on its graphics cards |
| CUDA Graph | a recorded sequence of GPU work that can be replayed with one command, which saves CPU time |
| CUDA stream | a queue of GPU work; work in different streams can run at the same time |
| discrete logarithm | finding the power n in an equation like k·2ⁿ ≡ −1 (mod p) |
| FFT | fast Fourier transform: the fast way to multiply very large numbers, with floating-point values |
| GF(p²) | "complex numbers modulo p": pairs a + b·i with i² = −1, all computed modulo p |
| GMP | a standard library for exact arithmetic on large numbers, used here for checks and small steps |
| IBDWT | irrational-base discrete weighted transform: a transform that multiplies modulo k·2ⁿ + 1 directly, without zero padding (section 4) |
| Jacobi symbol | tells whether a number can be a square modulo N; the test needs a base *a* with (a/N) = −1 |
| kernel | one program that runs on the graphics card, on many threads at once |
| L2 / L3 cache | small, fast memory on the chip that keeps recently used data |
| Montgomery multiplication | a way to compute a·b mod p without a slow division |
| NTT | number-theoretic transform: an FFT with exact integers modulo a prime, so without rounding error |
| pass | one complete read and write of the data in memory; fewer passes = faster |
| radix | how many values one step of a transform combines (2, 4, 8, ...) |
| shared memory | a small, fast memory inside the graphics card, shared by the threads of one block |
| sieve of Eratosthenes | the classic method to list all primes up to a limit |
| thread | one line of execution; a CPU worker uses several, a card runs thousands |
| tile | a small piece of the data, loaded into fast memory and processed there |
| twiddle factors | the fixed multipliers (roots of unity) used inside an FFT or NTT |
| warp | a group of 32 GPU threads that always run the same instruction together |
| zero padding | filling the second half of a transform with zeros, so the product does not wrap around |
