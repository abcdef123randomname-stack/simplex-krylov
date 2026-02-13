#!/usr/bin/env python
"""Benchmark: compare HiGHS, Direct LU, and multiple iterative backends.

Solves one or more LPs, builds a comparison table, and exports to Excel.

Usage:
    # Built-in test problems
    python scripts/benchmark.py --output results.xlsx

    # MPS files
    python scripts/benchmark.py problem1.mps problem2.mps --output results.xlsx

    # All MPS files in a directory
    python scripts/benchmark.py --mps-dir /path/to/mps/ --output results.xlsx
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from simplex_krylov.benchmark.excel_export import export_to_excel
from simplex_krylov.benchmark.runner import BenchmarkResult, run_benchmark
from simplex_krylov.config import SolverConfig
from simplex_krylov.io.mps import read_mps_to_general
from simplex_krylov.lp_model import make_lp_leq
from simplex_krylov.types import LP_GENERAL, LP_LEQ


# =====================================================================
# Built-in test problems
# =====================================================================


def _builtin_problems() -> list[tuple[str, LP_LEQ]]:
    """Return a collection of built-in test LPs."""
    problems: list[tuple[str, LP_LEQ]] = []

    rng = np.random.default_rng(42)

    # ------------------------------------------------------------------
    # 50-variable random LP — density 0.25  (small, well-conditioned)
    # ------------------------------------------------------------------
    m, n = 25, 50
    A = sparse.random(m, n, density=0.25, random_state=rng, format="csc").multiply(10.0)
    x_feas = rng.uniform(0.5, 5.0, size=n)
    b = np.asarray(A @ x_feas).ravel() + rng.uniform(1.0, 10.0, size=m)
    c = rng.standard_normal(n)
    problems.append(("random_50x25", make_lp_leq(A=A, b=b, c=c)))

    # ------------------------------------------------------------------
    # Helper: build a feasible & bounded sparse LP at target density.
    #
    # Strategy:
    #   1. Generate A at the target density.
    #   2. Fill in so every row AND column has ≥1 nonzero (needed for
    #      feasibility / boundedness at very low densities).
    #   3. Append an identity block  I_n  (variable upper bounds
    #      x_j ≤ U_j) so the LP is always bounded, even when some
    #      cost coefficients are negative.
    #   4. Construct b from a known feasible point x_feas > 0.
    # ------------------------------------------------------------------
    def _make_sparse_lp(
        m: int,
        n: int,
        density: float,
        seed: int,
    ) -> LP_LEQ:
        r = np.random.default_rng(seed)

        A_base = sparse.random(m, n, density=density, random_state=r, format="lil").multiply(10.0)
        A_lil = A_base.tolil()

        # Ensure every row has ≥1 nonzero
        for i in range(m):
            if len(A_lil.rows[i]) == 0:
                j = r.integers(0, n)
                A_lil[i, j] = r.uniform(1.0, 5.0)

        # Ensure every column has ≥1 nonzero (prevents unboundedness)
        A_csc = A_lil.tocsc()
        A_lil2 = A_csc.tolil()
        for j in range(n):
            col_nnz = A_csc.indptr[j + 1] - A_csc.indptr[j]
            if col_nnz == 0:
                i = r.integers(0, m)
                A_lil2[i, j] = r.uniform(1.0, 5.0)
        A_core = A_lil2.tocsc()

        # Variable upper bounds: x_j ≤ U_j  →  append I_n rows
        upper = r.uniform(50.0, 200.0, size=n)
        A_full = sparse.vstack([A_core, sparse.eye(n, format="csc")], format="csc")

        # Feasible interior point
        x_feas = r.uniform(0.5, 5.0, size=n)
        b_core = np.asarray(A_core @ x_feas).ravel() + r.uniform(1.0, 10.0, size=m)
        b_full = np.concatenate([b_core, upper])

        c = r.standard_normal(n)
        return make_lp_leq(A=A_full, b=b_full, c=c)

    # ------------------------------------------------------------------
    # 100-variable random sparse LP — ~1 % density
    # ------------------------------------------------------------------
    problems.append(("random_100x50", _make_sparse_lp(50, 100, 0.01, seed=100)))

    # ------------------------------------------------------------------
    # 500-variable random sparse LP — ~1 % density
    # ------------------------------------------------------------------
    problems.append(("random_500x250", _make_sparse_lp(250, 500, 0.01, seed=500)))

    return problems


# =====================================================================
# Main
# =====================================================================


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark simplex backends and export comparison to Excel."
    )
    parser.add_argument(
        "mps_files",
        nargs="*",
        help="MPS file(s) to solve. If omitted, uses built-in test problems.",
    )
    parser.add_argument(
        "--mps-dir",
        type=str,
        default=None,
        help="Directory of .mps files to solve.",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default="benchmark_results.xlsx",
        help="Output Excel file (default: benchmark_results.xlsx)",
    )
    parser.add_argument(
        "--max-iters",
        type=int,
        default=10000,
        help="Max simplex iterations per solve (default: 10000)",
    )
    parser.add_argument(
        "--accuracy-tol",
        type=float,
        default=1e-6,
        help="Accuracy tolerance for pass/fail (default: 1e-6)",
    )
    parser.add_argument(
        "--big-m",
        type=float,
        default=1e6,
        help="Big-M penalty for artificial variables (default: 1e6)",
    )
    parser.add_argument(
        "--obj-rel-gap",
        type=float,
        default=None,
        help=(
            "Relative objective convergence tolerance.  "
            "If the relative change in objective over --obj-gap-window "
            "iterations is below this, stop early.  "
            "Example: 1e-8 means 'stop when objective barely changes'. "
            "Default: None (disabled, rely on max-iters or optimality only)."
        ),
    )
    parser.add_argument(
        "--obj-gap-window",
        type=int,
        default=50,
        help=(
            "Number of past iterations to look back when checking "
            "objective convergence (default: 50)."
        ),
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable progress bars",
    )

    args = parser.parse_args()

    solver_config = SolverConfig(
        max_iters=args.max_iters,
        log=False,
        collect_logs=False,
        progress=not args.no_progress,
        obj_rel_gap=args.obj_rel_gap,
        obj_gap_window=args.obj_gap_window,
    )

    # Print termination criteria summary
    print("=== Solver termination criteria (any one triggers exit) ===")
    print(f"  1. Optimality:   min reduced cost >= -{solver_config.opt_tol:.0e}")
    print(f"  2. Iter limit:   iterations >= {solver_config.max_iters}")
    if solver_config.obj_rel_gap is not None:
        print(
            f"  3. Obj converge: |Δobj|/|obj| < {solver_config.obj_rel_gap:.0e} "
            f"over {solver_config.obj_gap_window} iters"
        )
    else:
        print("  3. Obj converge: disabled")
    print()

    # Collect problems to solve
    problems: list[tuple[str, LP_LEQ | LP_GENERAL]] = []

    if args.mps_dir:
        mps_dir = Path(args.mps_dir)
        for mps_file in sorted(mps_dir.glob("*.mps")):
            try:
                lp = read_mps_to_general(mps_file)
                problems.append((mps_file.stem, lp))
                print(f"  Loaded {mps_file.name}: {lp.A.shape[0]} rows, {lp.A.shape[1]} vars")
            except Exception as e:
                print(f"  SKIP {mps_file.name}: {e}")

    for mps_path in args.mps_files:
        try:
            lp = read_mps_to_general(mps_path)
            problems.append((Path(mps_path).stem, lp))
            print(f"  Loaded {Path(mps_path).name}: {lp.A.shape[0]} rows, {lp.A.shape[1]} vars")
        except Exception as e:
            print(f"  SKIP {mps_path}: {e}")

    if not problems:
        print("No MPS files provided. Using built-in test problems.\n")
        problems = _builtin_problems()

    # Run benchmarks
    all_results: list[BenchmarkResult] = []
    for name, lp in problems:
        m, n = lp.A.shape
        print(f"\nBenchmarking '{name}' ({m} rows x {n} vars) ...")
        bench = run_benchmark(
            lp,
            problem_name=name,
            solver_config=solver_config,
            accuracy_tol=args.accuracy_tol,
            big_m=args.big_m,
        )
        all_results.append(bench)

        # Print summary table
        highs = bench.highs_result
        obj_s = f"{highs.objective:.8e}" if highs.objective is not None else "N/A"
        print(
            f"\n  HiGHS reference: status={highs.status}, obj={obj_s}, time={highs.wall_time:.4f}s"
        )
        print(
            f"  {'Method':<22s} {'Params':<30s} {'Status':<12s} {'Obj':>16s} {'|Err|':>11s} {'Iters':>6s} {'Time':>8s} {'Acc':>5s}"
        )
        print(
            f"  {'-' * 22} {'-' * 30} {'-' * 12} {'-' * 16} {'-' * 11} {'-' * 6} {'-' * 8} {'-' * 5}"
        )
        for mr in bench.method_results:
            tag = "PASS" if mr.accuracy_pass else "FAIL"
            obj_str = f"{mr.objective:+.8e}" if mr.objective is not None else "N/A"
            err_str = f"{mr.obj_error_vs_highs:.2e}" if mr.obj_error_vs_highs is not None else "N/A"
            print(
                f"  {mr.method_name:<22s} {mr.parameters:<30s} {mr.status:<12s} "
                f"{obj_str:>16s} {err_str:>11s} {mr.iterations:>6d} {mr.wall_time:>7.3f}s [{tag}]"
            )

    # Export to Excel
    print(f"\nExporting to {args.output} ...")
    export_to_excel(all_results, args.output, accuracy_tol=args.accuracy_tol)
    print(f"Done! Results saved to: {args.output}")


if __name__ == "__main__":
    main()
