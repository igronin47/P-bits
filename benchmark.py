#!/usr/bin/env python3
"""
================================================================================
 P-bits Benchmark Suite

 Scopes
 ------
 This benchmark generates random Ising spin-glass instances of size ``n_pbits``
 and measures the throughput (cycles/sec) of every solver backend:

    • ``numpy`` — single-threaded CPU (reference)
    • ``cupy``  — GPU accelerated via CuPy (no manual CUDA kernels)
    • ``cuda``  — raw PyCUDA kernels compiled at run time

 Usage
 -----
     python3 benchmark.py --pbits 1024 --cycles 1000 --trials 3

 All four update modes are run for every backend so you can compare both
 absolute speed and energy-convergence quality.

 Compute characteristics
 -----------------------
 The inner loop of every update cycle is:

     I_i  = i0 * (h_i + Σ_j J_ij * σ_j)          [dense dot-product]

 Each p-bit's local field is a dot-product of size n (the whole spin vector).
 Therefore:

     • One cycle costs O(n²) flops on the J·σ multiply.
     • With TApSA / SpSA / CaSuDa the overhead per p-bit is O(1) extra.
     • Total cost: Nt · O(n²) flops.

 GPU parallelism (CUDA / CuPy)
 -----------------------------
     • In ``psa`` / ``tapsa`` / ``spsa`` / ``casuda`` modes every p-bit gets
       its own GPU thread.  The J·σ dot is a sequential reduction inside the
       thread, so the GPU parallelises across p-bits (n-way) while each thread
       serialises over n columns.
     • Memory footprint: J (n² floats) ≈ 4n² bytes, h + σ + variability arrays
       ≈ 5n floats.  The J matrix dominates for large n.
     • Arithmetic intensity (flops / byte) ≈ O(n) per thread — grows with n,
       so larger problems become increasingly compute-bound on GPU.

 Scaling
 -------
     n     |  J size   |  Flops / cycle  |  GPU scaling
     ------+-----------+-----------------+---------------
       64  |   16 KB   |      4 K        |  latency-bound
      256  |  256 KB   |     65 K        |  good occupancy
     1024  |    4 MB   |    1 M          |  throughput-bound
     4096  |   64 MB   |    16 M         |  memory-cap limited

 (c) 2026  P-bits project
================================================================================
"""

import time
import numpy as np
import argparse
import sys
import os

# ──────────────────────────────────────────────────────────────────────────────
# Make p_kit importable
# ──────────────────────────────────────────────────────────────────────────────

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CURRENT_DIR)

# ──────────────────────────────────────────────────────────────────────────────
# Backend detection
# ──────────────────────────────────────────────────────────────────────────────

_AVAILABLE_BACKENDS = ["numpy"]  # always available

try:
    import cupy as cp  # noqa: F401
    _AVAILABLE_BACKENDS.append("cupy")
except Exception:
    pass

try:
    import pycuda.autoinit  # noqa: F401
    import pycuda.driver as cuda  # noqa: F401
    from pycuda.compiler import SourceModule  # noqa: F401
    _AVAILABLE_BACKENDS.append("cuda")
except Exception:
    pass

# ──────────────────────────────────────────────────────────────────────────────
# Imports (after path fix)
# ──────────────────────────────────────────────────────────────────────────────

from cuda_solver import CudaSolver


# ──────────────────────────────────────────────────────────────────────────────
# Random Ising spin glass generator
# ──────────────────────────────────────────────────────────────────────────────

def generate_ising_spin_glass(n_pbits, seed=42):
    """
    Create a fully-connected random Ising spin-glass instance.

    Parameters
    ----------
    n_pbits : int
        Number of p-bits (spins).
    seed    : int
        RNG seed for reproducibility.

    Returns
    -------
    J : np.ndarray, shape (n, n), float32
        Coupling matrix, symmetric, with diagonal zero.
    h : np.ndarray, shape (n,), float32
        Local biases.
    """
    rng = np.random.default_rng(seed)

    # Couplings: uniform in [-1, +1]
    J = rng.uniform(-1.0, 1.0, size=(n_pbits, n_pbits)).astype(np.float32)

    # Symmetrise and zero diagonal
    J = 0.5 * (J + J.T)
    J.flat[:: n_pbits + 1] = 0.0

    # Biases: uniform in [-0.5, +0.5]
    h = rng.uniform(-0.5, 0.5, size=n_pbits).astype(np.float32)

    return J, h


# ──────────────────────────────────────────────────────────────────────────────
# Benchmark runner
# ──────────────────────────────────────────────────────────────────────────────

def run_benchmark(
    n_pbits: int = 256,
    n_cycles: int = 1000,
    n_trials: int = 3,
    backends: list | None = None,
    modes: list | None = None,
    verbose: bool = True,
):
    """
    Benchmark all combinations of backends × update modes.

    Parameters
    ----------
    n_pbits   : Number of p-bits (problem size).
    n_cycles  : Number of solver cycles per trial.
    n_trials  : Number of independent trials for statistics.
    backends  : List of backends to test (default: all available).
    modes     : List of update modes (default: all four).
    verbose   : Print progress.

    Returns
    -------
    results : dict
        ``results[(backend, mode)] = {"times": [...], "energies": [...], ...}``
    """
    if backends is None:
        backends = _AVAILABLE_BACKENDS
    if modes is None:
        modes = ["psa", "tapsa", "spsa", "casuda"]

    # ── generate problem once ────────────────────────────────────────────────
    J, h = generate_ising_spin_glass(n_pbits, seed=42)

    results = {}

    for backend in backends:
        for mode in modes:
            trial_times = []
            trial_final_energies = []

            if verbose:
                print(f"\n  backend={backend}  mode={mode}", end="", flush=True)

            for trial in range(n_trials):
                # Every backend uses CudaSolver; for 'numpy' it internally
                # falls back to the pure-NumPy reference path.
                solver = CudaSolver(
                    Nt=n_cycles,
                    dt=0.1667,
                    i0=0.5,
                    update_mode=mode,
                    backend=backend,
                    alpha=4,
                    p_stall=0.5,
                )

                t0 = time.perf_counter()
                energies, sigma = solver.solve((J, h))
                elapsed = time.perf_counter() - t0

                trial_times.append(elapsed)
                trial_final_energies.append(float(energies[-1]))

                if verbose:
                    print(".", end="", flush=True)

            results[(backend, mode)] = {
                "times": trial_times,
                "energies": trial_final_energies,
            }

            if verbose:
                print(f"  done — mean time {np.mean(trial_times):.4f} s")

    return results


# ──────────────────────────────────────────────────────────────────────────────
# Pretty printer
# ──────────────────────────────────────────────────────────────────────────────

def print_report(results, n_pbits, n_cycles):
    """Print a summary table."""
    print("\n" + "=" * 72)
    print(f"  BENCHMARK REPORT  —  n_pbits={n_pbits}  cycles={n_cycles}")
    print("=" * 72)

    print(f"\n  {'Backend':<12} {'Mode':<12} {'Time (s)':<12} {'Cycles/s':<12}  Energy")
    print(f"  {'─' * 12} {'─' * 12} {'─' * 12} {'─' * 12}  {'─' * 12}")

    keys = sorted(results.keys(), key=lambda k: (k[0], k[1]))
    for backend, mode in keys:
        r = results[(backend, mode)]
        t = np.mean(r["times"])
        cps = n_cycles / t if t > 0 else float("inf")
        e = np.mean(r["energies"])
        print(f"  {backend:<12} {mode:<12} {t:<12.4f} {cps:<12.1f}  {e:+.4e}")


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="P-bits benchmark — measure solver throughput vs problem size"
    )

    parser.add_argument(
        "--pbits", type=int, default=256,
        help="Number of p-bits (problem size); scales as O(n²) flops per cycle",
    )
    parser.add_argument(
        "--cycles", type=int, default=500,
        help="Number of solver cycles per trial",
    )
    parser.add_argument(
        "--trials", type=int, default=3,
        help="Number of independent trials (for statistics)",
    )
    parser.add_argument(
        "--backends", nargs="+", default=None,
        choices=["numpy", "cupy", "cuda"],
        help="Backend(s) to test (default: all available)",
    )
    parser.add_argument(
        "--modes", nargs="+", default=None,
        choices=["psa", "tapsa", "spsa", "casuda", "sequential"],
        help="Update mode(s) to test (default: all parallel modes)",
    )
    parser.add_argument(
        "--quiet", action="store_true",
        help="Suppress per-trial progress",
    )

    args = parser.parse_args()

    # ── show available backends ──────────────────────────────────────────────
    print(f"  Available backends: {_AVAILABLE_BACKENDS}")
    print(f"  Problem size:       {args.pbits} p-bits")
    print(f"  Cycles per trial:   {args.cycles}")
    print(f"  Trials:             {args.trials}")

    results = run_benchmark(
        n_pbits=args.pbits,
        n_cycles=args.cycles,
        n_trials=args.trials,
        backends=args.backends,
        modes=args.modes,
        verbose=not args.quiet,
    )

    print_report(results, args.pbits, args.cycles)
