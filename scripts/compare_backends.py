#!/usr/bin/env python
"""Compare direct LU vs iterative GMRES backends on the same MPS problem.

Usage:
    python scripts/compare_backends.py path/to/problem.mps [--log]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from simplex_krylov.config import IterativeSolverConfig, SolverConfig
from simplex_krylov.io.mps import read_mps_to_leq
from simplex_krylov.linsolve import DirectLUSolver, IterativeSolver
from simplex_krylov.preprocess import to_standard_form
from simplex_krylov.solvers import primal_revised_simplex


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare direct vs iterative backends.")
    parser.add_argument("mps_file", type=str, help="Path to the .mps file")
    parser.add_argument("--log", action="store_true", help="Print per-iteration logs")
    parser.add_argument("--max-iters", type=int, default=10000)

    args = parser.parse_args()

    lp_leq = read_mps_to_leq(args.mps_file)
    lp_std = to_standard_form(lp_leq)
    print(f"Problem: {lp_std.num_constraints} constraints, {lp_std.num_orig_vars} original vars\n")

    config = SolverConfig(
        max_iters=args.max_iters,
        log=args.log,
        collect_logs=True,
    )

    results = {}
    for name, backend in [
        ("Direct LU", DirectLUSolver()),
        ("Iterative GMRES+ILU", IterativeSolver(IterativeSolverConfig())),
    ]:
        print(f"--- {name} ---")
        t0 = time.perf_counter()
        result = primal_revised_simplex(lp_std, backend, config)
        elapsed = time.perf_counter() - t0

        print(f"  Status:     {result.status.value}")
        print(f"  Iterations: {result.iterations}")
        if result.objective is not None:
            print(f"  Objective:  {result.objective:.10e}")
        print(f"  Wall time:  {elapsed:.4f} s\n")
        results[name] = result

    # Compare objectives if both optimal
    if all(r.status.value == "optimal" for r in results.values()):
        objs = [r.objective for r in results.values()]
        diff = abs(objs[0] - objs[1])
        print(f"Objective difference: {diff:.2e}")
        if diff < 1e-6:
            print("PASS: Both backends agree on optimal objective.")
        else:
            print("WARNING: Objectives differ significantly.")


if __name__ == "__main__":
    main()
