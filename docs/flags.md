# ProthLogic 5.8: Options at a Glance

A one-page list of all command-line options. The [User Guide](user-guide.md) explains each of them in more detail,
and [Tuning and Diagnostics](tuning-and-diagnostics.md) lists the environment variables (`LOTR_*`).
Running `./prothlogic` without arguments prints a short help.

## Building

| Command | What it builds |
|---|---|
| `./build.sh` | the full program: AVX-512 CPU engine, plus the GPU part when `nvcc` and an NVIDIA card are present |
| `./build.sh gpu` | the GPU part only (sieve and tests on the card), for CPUs without AVX-512 |
| `./build.sh profile` | with `[PROFILE]` timing lines |
| `./build.sh warn` | with compiler warnings |

## What to test

| Option | Meaning |
|---|---|
| `"K*2^N+1"` | one number, e.g. `./prothlogic "25902068371*2^1110912+1"` (keep the quotes) |
| `--k K --n N` | the same number, given by its parts |
| `--n N --k A-B` | fixed n, every k from A to B (sieved first) |
| `--k K --n A-B` | fixed k, every n from A to B (sieved first) |
| `--in-file file.txt` | the candidates in a file: ABC format (as written by `--out-sieve`, readable by LLR2) or lines `k 2 n 1` |

`--k` and `--n` take one value or a range `A-B`; numbers may be written in full (`5000000`) or short (`5e6`).
A range of k and a range of n at the same time is not a mode: fix one of them, or list the pairs in a file.
The older form `--k-start A --k-end B` / `--n-start A --n-end B` still works.

## Sieving

| Option | Meaning |
|---|---|
| `--pmax P` | sieve depth: primes up to P are tried (default 5e10; `1e12` style is accepted) |
| `--pmax auto` | the GPU sieve stops by itself where removing one more candidate costs more than one test (the test is timed on the card at the n two thirds into the range); a file starts from its `Sieved to` depth |
| `--test-secs S` | with `--pmax auto`: the time of one test in seconds, instead of timing it on the card (e.g. for tests on the CPU or another machine) |
| `--pstart P` | start at P instead of the beginning: sieves an existing file deeper |
| `--sieve-only` | sieve and stop, test nothing |
| `--out-sieve file.txt` | write the survivors to this file (ABC format with `// Sieved to P`) |
| `--sparse-sieve` | with `--in-file` and `--n`: sieve only the k values in the file; a file with several k and several n (without `--n`) is sieved in one pass for all its n |
| `--sieve-cpu T` | with `--in-file`: sieve the list on T CPU threads instead of the card (0 = all but 2); for n close together (span ≤ 4096), `--pstart` ≥ 2²⁰ and above the largest k |

## Factoring before the test (P-1, ECM)

| Option | Meaning |
|---|---|
| `--pm1 B1` | P-1 on the card before every test, stage 1 bound B1 (e.g. `1e6`); needs `--gpu` or `--gpu-only` |
| `--pm1-b2 B2` | stage 2 bound (default 30 × B1) |
| `--pm1-only` | with `--pm1`: only P-1, no Proth tests (a factor goes to `composite.txt`, the rest to `pm1_done.txt`) |
| `--ecm B1` | ECM on the card before every test, after P-1, stage 1 bound B1 (e.g. `11000`); needs `--gpu` or `--gpu-only` |
| `--ecm-b2 B2` | ECM stage 2 bound (default 100 × B1) |
| `--ecm-curves C` | number of curves (default 40) |
| `--ecm-only` | with `--ecm` (and `--pm1`): only factoring, no Proth tests (the rest goes to `ecm_done.txt`) |

## CPU and GPU

| Option | Meaning |
|---|---|
| `--workers W` | candidates tested at the same time (default: automatic) |
| `--threads T` | threads per candidate (default 1) |
| `--pin` | keep each worker and its threads on fixed CPU cores |
| `--gpu` | the card works as one more worker, next to the CPU workers |
| `--gpu-only` | only the card tests; the CPU just feeds it (about 2% of one core) |
| `--tune` | measure the splits of workers × threads that use all cores, test nothing |
| `--tune-all` | also measure splits that leave some cores free |
| `--tune-secs S` | seconds per measured split (default 20) |

## Output

| Option | Meaning |
|---|---|
| `--detail` | the chosen transform, calibration, speed estimate and the largest rounding error |
| `--report N` | plain `[STEP]` lines every N % instead of the live line (for logs) |
| `--out-primes file` | where primes are written (default `primes.txt`) |

Results go to `primes.txt` and `composite.txt` (with RES64). Candidates already listed there are skipped
when the same run is started again. Checkpoints `check_k*_n*.bin` move freely between CPU, GPU and machines.

## Examples

```bash
# one number, 4 threads
./prothlogic "25902068371*2^1110912+1" --threads 4

# sieve a fixed k over a range of n to 1e12, save the survivors
./prothlogic --k 43 --n 5000000-20000000 --pmax 1e12 --sieve-only --out-sieve sieve.txt

# sieve a range of k for one n
./prothlogic --n 3321928 --k 1-1000000 --pmax 1e12 --sieve-only --out-sieve list.txt

# sieve as deep as it pays off (the card times one test first), save the survivors
./prothlogic --k 43 --n 5000000-20000000 --pmax auto --sieve-only --out-sieve sieve_auto.txt

# P-1 on the whole list first, the survivors are tested later
./prothlogic --in-file sieve.txt --pm1 1e6 --pm1-only

# sieve a list of large candidates deeper on 30 CPU threads, while the card tests something else
./prothlogic --in-file big.txt --pstart 1e13 --pmax 1e15 --sieve-only --sieve-cpu 30 --out-sieve big_1e15.txt

# test the list on the card and the CPU together
./prothlogic --in-file sieve.txt --gpu

# the card alone, while the CPU does something else
./prothlogic --in-file sieve.txt --gpu-only
```

## Common mistakes

- `--sieve-only` without `--out-sieve` throws the survivors away.
- Two processes on the same file test the same candidates; use one process with `--workers 2` instead.
- An error like `Missing required parameter --k-start` with `--k` means an old version (5.7) is running.
- A range like `--k 1-1000` needs the current version: an older 5.8 silently reads only the first number
  (k = 1). There, use `--k-start 1 --k-end 1000`.
