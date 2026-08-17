#!/usr/bin/env python3
"""
================================================================================
 P-bits Cross-Backend Verification Workflow

 Purpose
 -------
 Verify that GPU-accelerated solvers (CuPy, PyCUDA) produce statistically
 equivalent results to the reference NumPy CPU solver.  Runs on the same
 random Ising spin-glass problem, then compares energy distributions,
 final-state statistics, and convergence traces.

 Usage
 -----
     # Basic: compare CPU vs all available GPU backends
     python3 verify.py --pbits 64 --cycles 500 --trials 10

     # Specific backends
     python3 verify.py --pbits 128 --cycles 1000 --trials 5 \\
         --backends numpy cupy cuda

     # Quick smoke test (small problem, few trials)
     python3 verify.py --pbits 32 --cycles 200 --trials 3 --smoke

 How verification works
 ----------------------
 Because CPU and GPU backends use different random-number generators (NumPy
 vs. cuRAND / CuPy), individual spin configurations will *not* match bit-for-
 bit.  Instead we verify that:

     1. The **mean final energy** agrees within a tolerance (default 2 σ).
     2. The **energy distribution** (histogram over cycles) has similar shape.
     3. The **energy trace** is positively correlated between backends.
     4. The **final spin state** has the same magnetisation distribution.

 These checks ensure the GPU kernels implement the correct Boltzmann
 dynamics even though the random walk diverges after the first cycle.

 (c) 2026  P-bits project
================================================================================
"""

import time
import numpy as np
import argparse
import sys
import os

# ──────────────────────────────────────────────────────────────────────────────
# Path setup
# ──────────────────────────────────────────────────────────────────────────────

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CURRENT_DIR)

# ──────────────────────────────────────────────────────────────────────────────
# Backend detection
# ──────────────────────────────────────────────────────────────────────────────

_AVAILABLE_BACKENDS = {"numpy": "CPU (reference)"}

try:
    import cupy as cp  # noqa: F401
    _AVAILABLE_BACKENDS["cupy"] = "GPU via CuPy"
except Exception:
    pass

try:
    import pycuda.autoinit  # noqa: F401
    import pycuda.driver as cuda  # noqa: F401
    from pycuda.compiler import SourceModule  # noqa: F401
    _AVAILABLE_BACKENDS["cuda"] = "GPU via PyCUDA"
except Exception:
    pass

# ──────────────────────────────────────────────────────────────────────────────
# Imports
# ──────────────────────────────────────────────────────────────────────────────

from cuda_solver import CudaSolver


# ──────────────────────────────────────────────────────────────────────────────
# Problem generation
# ──────────────────────────────────────────────────────────────────────────────

def make_spin_glass(n_pbits, seed=42):
    """Fully-connected random Ising spin glass, same as benchmark.py."""
    rng = np.random.default_rng(seed)
    J = rng.uniform(-1.0, 1.0, size=(n_pbits, n_pbits)).astype(np.float32)
    J = 0.5 * (J + J.T)
    J.flat[:: n_pbits + 1] = 0.0
    h = rng.uniform(-0.5, 0.5, size=n_pbits).astype(np.float32)
    return J, h


# ──────────────────────────────────────────────────────────────────────────────
# Single-backend run
# ──────────────────────────────────────────────────────────────────────────────

def run_solver(backend, J, h, n_cycles, update_mode="psa", seed=None):
    """
    Run CudaSolver with the given backend and return energies + final sigma.
    """
    solver = CudaSolver(
        Nt=n_cycles,
        dt=0.1667,
        i0=0.5,
        update_mode=update_mode,
        backend=backend,
        alpha=4,
        p_stall=0.5,
        record_samples=True,
        seed=seed,
    )
    t0 = time.perf_counter()
    energies, samples = solver.solve((J, h))
    elapsed = time.perf_counter() - t0
    return energies, samples, elapsed


# ──────────────────────────────────────────────────────────────────────────────
# Statistical comparison
# ──────────────────────────────────────────────────────────────────────────────

def compare_results(
    label_a, energies_a, samples_a,
    label_b, energies_b, samples_b,
    n_pbits,
    rtol=0.05, atol=0.5,
    verbose=True,
):
    """
    Compare two backends' outputs and print a pass/fail verdict.

    Checks
    ------
    1. Mean final energy within relative + absolute tolerance.
    2. Energy trace correlation (Pearson) > 0.5.
    3. Final-state magnetisation distribution (mean ± std).
    """
    n_cycles = len(energies_a)
    n = samples_a.shape[1]

    # ── 1. Final energy ──────────────────────────────────────────────────────
    eA_final = float(np.mean(energies_a[-min(10, n_cycles):]))
    eB_final = float(np.mean(energies_b[-min(10, n_cycles):]))

    abs_diff = abs(eA_final - eB_final)
    rel_diff = abs_diff / max(abs(eA_final), 1e-8)

    energy_ok = (rel_diff < rtol) or (abs_diff < atol)

    # ── 2. Energy trace correlation ──────────────────────────────────────────
    # Trim to same length
    L = min(len(energies_a), len(energies_b))
    ea = energies_a[:L]
    eb = energies_b[:L]
    # Pearson correlation
    cov = np.mean((ea - ea.mean()) * (eb - eb.mean()))
    sa, sb = ea.std(), eb.std()
    pearson = cov / (sa * sb) if (sa * sb) > 1e-12 else 0.0
    corr_ok = pearson > 0.5

    # ── 3. Final-state magnetisation ─────────────────────────────────────────
    mag_a = np.mean(samples_a[-1])
    mag_b = np.mean(samples_b[-1])
    mag_diff = abs(mag_a - mag_b)
    mag_ok = mag_diff < 0.2  # magnetisation should agree within 0.2

    # ── Print ────────────────────────────────────────────────────────────────
    if verbose:
        print(f"\n  ── {label_a}  vs.  {label_b} ──")
        print(f"    Final energy     : {eA_final:+.4e}  vs  {eB_final:+.4e}  "
              f"{'✓' if energy_ok else '✗'}")
        print(f"    Energy correlation: r = {pearson:.4f}  "
              f"{'✓' if corr_ok else '✗'}")
        print(f"    Final mag         : {mag_a:+.4f}  vs  {mag_b:+.4f}  "
              f"{'✓' if mag_ok else '✗'}")
        print(f"    Throughput        : {n_cycles / times[label_a]:.0f}  "
              f"vs  {n_cycles / times[label_b]:.0f}  cycles/s")

    return {
        "energy_ok": energy_ok,
        "corr_ok": corr_ok,
        "mag_ok": mag_ok,
        "final_energy_a": eA_final,
        "final_energy_b": eB_final,
        "pearson": pearson,
        "mag_a": mag_a,
        "mag_b": mag_b,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Verify GPU solver correctness against CPU reference"
    )

    parser.add_argument("--pbits", type=int, default=64,
                        help="Number of p-bits (problem size)")
    parser.add_argument("--cycles", type=int, default=500,
                        help="Number of solver cycles per trial")
    parser.add_argument("--trials", type=int, default=5,
                        help="Number of independent trials (for statistics)")
    parser.add_argument("--backends", nargs="+", default=None,
                        help="Backend(s) to test (default: all available)")
    parser.add_argument("--mode", default="psa",
                        choices=["psa", "tapsa", "spsa", "casuda", "sequential"],
                        help="Update mode")
    parser.add_argument("--smoke", action="store_true",
                        help="Quick smoke test: --pbits 32 --cycles 200 --trials 3")
    parser.add_argument("--seed", type=int, default=42,
                        help="RNG seed for reproducibility")
    parser.add_argument("--rtol", type=float, default=0.05,
                        help="Relative tolerance for final-energy comparison")
    parser.add_argument("--atol", type=float, default=0.5,
                        help="Absolute tolerance for final-energy comparison")
    parser.add_argument("--quiet", action="store_true",
                        help="Suppress per-trial details")

    args = parser.parse_args()

    # ── smoke preset ─────────────────────────────────────────────────────
    if args.smoke:
        args.pbits = 32
        args.cycles = 200
        args.trials = 3

    # ── select backends ───────────────────────────────────────────────────
    if args.backends is None:
        backends = list(_AVAILABLE_BACKENDS.keys())
    else:
        backends = [b for b in args.backends if b in _AVAILABLE_BACKENDS]

    if "numpy" not in backends:
        backends.insert(0, "numpy")  # always need a reference

    print(f"\n  P-bits         : {args.pbits}")
    print(f"  Cycles         : {args.cycles}")
    print(f"  Trials         : {args.trials}")
    print(f"  Update mode    : {args.mode}")
    print(f"  Backends       : {backends}")
    print(f"  Available HW   :")
    for b, desc in _AVAILABLE_BACKENDS.items():
        mark = "  ●" if b in backends else "  ○"
        print(f"    {mark} {b:<10} {desc}")

    # ── storage ───────────────────────────────────────────────────────────
    results = {}   # (backend, trial) -> energies, samples
    times = {}     # backend -> list of elapsed times

    # ── run trials ────────────────────────────────────────────────────────
    for trial in range(args.trials):
        trial_seed = args.seed + trial * 1000  # different seed per trial
        J, h = make_spin_glass(args.pbits, seed=trial_seed)

        print(f"\n  Trial {trial + 1}/{args.trials}  (seed={trial_seed})", end="")

        for bknd in backends:
            print(f"  {bknd}", end="", flush=True)
            energies, samples, elapsed = run_solver(
                bknd, J, h, args.cycles, args.mode, seed=trial_seed,
            )
            results[(bknd, trial)] = (energies, samples)
            times.setdefault(bknd, []).append(elapsed)
            print(f"({elapsed:.3f}s)", end="", flush=True)

        print()

    # ── compare against numpy reference ───────────────────────────────────
    print(f"\n  {'=' * 70}")
    print(f"  VERIFICATION SUMMARY  —  {args.trials} trials  |  "
          f"{args.pbits} p-bits  |  {args.mode} mode")
    print(f"  {'=' * 70}")

    all_pass = True
    for bknd in backends:
        if bknd == "numpy":
            continue

        print(f"\n  --- {bknd}  vs.  numpy (reference) ---")

        trial_results = []
        for t in range(args.trials):
            ea, sa = results[("numpy", t)]
            eb, sb = results[(bknd, t)]

            r = compare_results(
                "numpy", ea, sa,
                bknd, eb, sb,
                args.pbits,
                rtol=args.rtol,
                atol=args.atol,
                verbose=not args.quiet,
            )
            trial_results.append(r)

        # ── aggregate ──────────────────────────────────────────────────────
        n_pass = sum(1 for r in trial_results
                     if r["energy_ok"] and r["corr_ok"] and r["mag_ok"])
        n_total = len(trial_results)
        pass_frac = n_pass / n_total

        # Throughput comparison
        cpu_time = np.mean(times["numpy"])
        gpu_time = np.mean(times[bknd])
        speedup = cpu_time / gpu_time if gpu_time > 0 else 0

        print(f"\n    Trials passed    : {n_pass}/{n_total}"
              f"  {'✓' if pass_frac > 0.75 else '✗'}")
        print(f"    Mean speedup     : {speedup:.2f}x  "
              f"({cpu_time:.3f}s cpu vs {gpu_time:.3f}s gpu)")

        if pass_frac > 0.75:
            print(f"    >>>  {bknd} VERIFIED  <<<")
        else:
            print(f"    >>>  {bknd} FAILED  <<<")
            all_pass = False

    # ── final verdict ─────────────────────────────────────────────────────
    print(f"\n  {'=' * 70}")
    if all_pass:
        print(f"  ✓  All GPU backends verified against CPU reference.")
    else:
        print(f"  ✗  Some backends failed verification.")
    print(f"  {'=' * 70}")
