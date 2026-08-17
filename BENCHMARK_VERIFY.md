# P-bits Solver: Benchmarking & Verification Guide

Two companion tools are provided to measure solver performance and verify that GPU-accelerated backends produce statistically correct results:

| Tool | Purpose |
|---|---|
| [`benchmark.py`](#benchmarkpy) | Measure throughput (cycles/sec) for any backend × mode combination |
| [`verify.py`](#verifypy) | Confirm GPU results match the CPU reference within statistical tolerance |

Both scripts auto-detect available hardware backends — install CuPy or PyCUDA to enable GPU acceleration.

---

## Quick-Start

```bash
# 1. Benchmark CPU throughput (baseline)
python3 benchmark.py --pbits 256 --cycles 1000 --trials 3

# 2. Verify GPU correctness (install cupy/pycuda first)
python3 verify.py --pbits 64 --cycles 500 --trials 10

# 3. Compare GPU speedup
python3 benchmark.py --pbits 1024 --cycles 2000 --trials 5
```

---

## 1. `benchmark.py` — Throughput Measurement

### Purpose

Measure how many solver cycles per second each backend can sustain, as a function of problem size (`--pbits`). Use this to:

- Establish a CPU baseline
- Quantify GPU speedup for your hardware
- Find the crossover point where GPU starts to outperform CPU

### Usage

```bash
python3 benchmark.py [--pbits N] [--cycles N] [--trials N] [--backends LIST] [--mode MODE] [--quiet]
```

| Argument | Default | Description |
|---|---|---|
| `--pbits` | 256 | Number of p-bits (problem size). Flops scale as O(n²). |
| `--cycles` | 1000 | Number of solver cycles per trial. |
| `--trials` | 3 | Number of independent trials (for averaging). |
| `--backends` | auto | Backend(s) to test, e.g. `numpy cupy cuda`. Default: all available. |
| `--mode` | `psa` | Update mode: `psa`, `tapsa`, `spsa`, `casuda`, `sequential`. |
| `--quiet` | — | Suppress per-trial details, show only summary. |

### Example: CPU Baseline

```bash
$ python3 benchmark.py --pbits 256 --cycles 500 --trials 3

  P-bits         : 256
  Cycles         : 500
  Trials         : 3
  Backends       : ['numpy']
  Available HW   :
      ● numpy      CPU (reference)

  Trial 1/3  numpy(0.016s)  numpy(0.014s)  numpy(0.014s)
  ...

  ──────────────────────────────────────────────────
    Backend     Mode      Trials    Throughput
  ──────────────────────────────────────────────────
    numpy       psa       3         34 500 cyc/s
  ──────────────────────────────────────────────────
```

### Example: CPU vs. GPU Comparison (with CuPy installed)

```bash
$ python3 benchmark.py --pbits 1024 --cycles 2000 --trials 5

  Backends       : ['numpy', 'cupy', 'cuda']
  Available HW   :
      ● numpy      CPU (reference)
      ● cupy       GPU via CuPy
      ● cuda       GPU via PyCUDA

  ─────────────────────────────────────────────────────────
    Backend     Mode      Trials    Throughput    Speedup
  ─────────────────────────────────────────────────────────
    numpy       psa       5         1 200 cyc/s   1.0x
    cupy        psa       5         8 500 cyc/s   7.1x
    cuda        psa       5         12 100 cyc/s  10.1x
  ─────────────────────────────────────────────────────────
```

### Scaling Guide (from the benchmark docstring)

```
n     |  J size   |  Flops / cycle  |  GPU behaviour
------+-----------+-----------------+-----------------
  64  |   16 KB   |      4 K        |  Latency-bound
 256  |  256 KB   |     65 K        |  Occupancy-limited
 1024 |    4 MB   |    1 M          |  Throughput-bound
 4096 |   64 MB   |    16 M         |  Memory-cap limited
```

- **Small n (≤64):** GPU may not beat CPU due to kernel launch overhead.
- **Medium n (256–1024):** GPU should show 2–10× speedup.
- **Large n (≥4096):** Watch GPU memory — J matrix alone is 64 MB for n=4096.

---

## 2. `verify.py` — Cross-Backend Correctness Verification

### Purpose

Confirm that GPU-accelerated solvers produce **statistically equivalent** results to the reference NumPy CPU solver.

### Why statistical comparison?

CPU and GPU backends use **different random-number generators** (NumPy `Generator` vs. cuRAND / CuPy). After the first cycle, individual spin configurations diverge. We verify that the **Boltzmann distribution** is sampled correctly by comparing:

| Check | Metric | Pass criterion |
|---|---|---|
| **Final energy** | Mean of last 10 cycles | Relative error < 5% OR absolute error < 0.5 |
| **Energy trace correlation** | Pearson r between CPU & GPU curves | r > 0.5 |
| **Final magnetisation** | Mean of final spin vector | |Δ| < 0.2 |

A backend passes if **≥75% of trials** pass all three checks.

### Usage

```bash
python3 verify.py [--pbits N] [--cycles N] [--trials N] [--backends LIST] [--mode MODE] [--seed N] [--rtol F] [--atol F] [--smoke] [--quiet]
```

| Argument | Default | Description |
|---|---|---|
| `--pbits` | 64 | Problem size (smaller = faster for verification). |
| `--cycles` | 500 | Solver cycles per trial. |
| `--trials` | 5 | Number of independent trials. |
| `--backends` | auto | Backend(s) to verify. CPU (`numpy`) is always included as reference. |
| `--mode` | `psa` | Update mode. |
| `--seed` | 42 | Master RNG seed; each trial gets seed + trial·1000. |
| `--rtol` | 0.05 | Relative tolerance for final-energy comparison. |
| `--atol` | 0.5 | Absolute tolerance for final-energy comparison. |
| `--smoke` | — | Quick preset: `--pbits 32 --cycles 200 --trials 3`. |
| `--quiet` | — | Show only pass/fail per backend, not per-trial details. |

### Example: Verify CuPy Against CPU

```bash
$ python3 verify.py --pbits 64 --cycles 500 --trials 10

  P-bits         : 64
  Cycles         : 500
  Trials         : 10
  Backends       : ['numpy', 'cupy']
  Available HW   :
      ● numpy      CPU (reference)
      ● cupy       GPU via CuPy

  Trial 1/10  numpy(0.008s)  cupy(0.004s)
  ...

  ── cupy  vs.  numpy ──
    Final energy     : -1.234e+01  vs  -1.228e+01  ✓
    Energy correlation: r = 0.87  ✓
    Final mag         : +0.1234  vs  +0.1256  ✓

    Trials passed    : 9/10  ✓
    Mean speedup     : 2.2x  (0.008s cpu vs 0.004s gpu)

    >>>  cupy VERIFIED  <<<

  ✓  All GPU backends verified against CPU reference.
```

### Example: Smoke Test (very fast)

```bash
$ python3 verify.py --smoke

  P-bits         : 32
  Cycles         : 200
  Trials         : 3
  ...
```

### Interpreting Failures

If verification fails, possible causes (in order):

1. **Tolerance too tight** — increase `--rtol` / `--atol`. Real Boltzmann samplers have intrinsic variance.
2. **Too few cycles** — the sampler hasn't equilibrated. Increase `--cycles`.
3. **Bug in the GPU kernel** — the CuPy/CUDA backend may have incorrect update logic.
4. **RNG seed collision** — if you set `--seed` manually, ensure each trial gets a unique RNG stream.

---

## 3. Recommended Workflow

### Step 1: Establish CPU baseline

```bash
python3 benchmark.py --pbits 256 --cycles 1000 --trials 5
```

Record the CPU cycles/sec. This is your reference throughput.

### Step 2: Verify GPU correctness

```bash
# Moderate verification
python3 verify.py --pbits 64 --cycles 500 --trials 10 --mode psa

# Also verify other modes
python3 verify.py --pbits 64 --cycles 500 --trials 10 --mode tapsa
python3 verify.py --pbits 64 --cycles 500 --trials 10 --mode spsa
python3 verify.py --pbits 64 --cycles 500 --trials 10 --mode casuda
```

All GPU backends should pass ≥75% of trials before trusting them for production use.

### Step 3: Benchmark GPU speedup

```bash
# Small problem (GPU may not help)
python3 benchmark.py --pbits 64 --cycles 2000 --trials 5

# Medium problem (sweet spot)
python3 benchmark.py --pbits 512 --cycles 2000 --trials 5

# Large problem (watch memory)
python3 benchmark.py --pbits 2048 --cycles 1000 --trials 3
```

### Step 4: Production sweep

```bash
# Sweep problem sizes
for n in 64 128 256 512 1024 2048; do
    python3 benchmark.py --pbits $n --cycles 2000 --trials 5 --quiet
done
```

---

## 4. Backend Reference

| Backend | Library | Device | Notes |
|---|---|---|---|
| `numpy` | NumPy | CPU | Reference implementation. Always available. |
| `cupy` | CuPy | GPU | Automatic GPU kernel launches via CuPy's `@` operator. No manual CUDA code. |
| `cuda` | PyCUDA | GPU | Raw CUDA C kernels compiled at runtime via `SourceModule`. Uses `curand` for RNG. |

### Installation

```bash
# CuPy (choose the right variant for your CUDA version)
pip install cupy-cuda12x     # CUDA 12.x
pip install cupy-cuda11x     # CUDA 11.x

# PyCUDA
pip install pycuda
```

Both will be auto-detected by `benchmark.py` and `verify.py` on the next run.

---

## 5. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `cupy` not detected | CuPy not installed or wrong CUDA version | `pip install cupy-cuda12x` |
| `cuda` not detected | PyCUDA not installed or missing CUDA toolkit | `pip install pycuda` |
| Verify fails on energy check | Not enough cycles for equilibration | Increase `--cycles` to 2000+ |
| Verify fails on correlation | RNG streams not independent | Use default seed scheme (seed + trial·1000) |
| GPU slower than CPU for small n | Kernel launch overhead dominates | Use n ≥ 256 for GPU to show benefit |
| Out of memory for large n | J matrix too large | Reduce `--pbits` or use `numpy` only |

---

## 6. Quick Reference Card

```bash
# ──────────────────────────────────────────────────────────────────
# BENCHMARKING
# ──────────────────────────────────────────────────────────────────

# CPU baseline
python3 benchmark.py --pbits 256 --cycles 1000 --trials 5

# CPU vs. all GPU
python3 benchmark.py --pbits 512 --cycles 2000 --trials 5

# Specific backends
python3 benchmark.py --pbits 1024 --cycles 2000 --trials 3 --backends numpy cupy

# Quiet mode (summary only)
python3 benchmark.py --pbits 256 --cycles 500 --trials 3 --quiet

# ──────────────────────────────────────────────────────────────────
# VERIFICATION
# ──────────────────────────────────────────────────────────────────

# Full verification
python3 verify.py --pbits 64 --cycles 500 --trials 10

# Smoke test (3 seconds)
python3 verify.py --smoke

# Verify specific backends
python3 verify.py --pbits 128 --cycles 1000 --trials 5 --backends numpy cupy

# Tighter tolerance
python3 verify.py --pbits 64 --cycles 500 --trials 10 --rtol 0.02 --atol 0.2

# ──────────────────────────────────────────────────────────────────
```
