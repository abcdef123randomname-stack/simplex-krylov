#!/usr/bin/env python
"""Solve a single MPS file and print results.

Usage:
    python scripts/solve_one.py path/to/problem.mps [--backend direct|iterative] [--log]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure the src directory is importable when running as a script
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from simplex_krylov.config import IterativeSolverConfig, SolverConfig
from simplex_krylov.io.mps import read_mps_to_leq
from simplex_krylov.linsolve import DirectLUSolver, IterativeSolver
from simplex_krylov.logging.exporters import export_csv, export_json
from simplex_krylov.preprocess import to_standard_form
from simplex_krylov.solvers import primal_revised_simplex


def main() -> None:
    parser = argparse.ArgumentParser(description="Solve an MPS file with simplex-krylov.")
    parser.add_argument("mps_file", type=str, help="Path to the .mps file")
    parser.add_argument(
        "--backend",
        choices=["direct", "iterative"],
        default="direct",
        help="Basis-solve backend (default: direct)",
    )
    parser.add_argument("--log", action="store_true", help="Print per-iteration logs")
    parser.add_argument("--export-csv", type=str, default=None, help="Export logs to CSV file")
    parser.add_argument("--export-json", type=str, default=None, help="Export logs to JSON file")
    parser.add_argument("--max-iters", type=int, default=10000, help="Max simplex iterations")

    args = parser.parse_args()

    # Read and convert
    lp_leq = read_mps_to_leq(args.mps_file)
    print(f"Read MPS: {lp_leq.A.shape[0]} constraints, {lp_leq.A.shape[1]} variables")

    lp_std = to_standard_form(lp_leq)
    print(
        f"Standard form: {lp_std.A.shape[0]} constraints, "
        f"{lp_std.A.shape[1]} total vars ({lp_std.num_orig_vars} original + "
        f"{lp_std.num_constraints} slacks)"
    )

    # Choose backend
    if args.backend == "direct":
        backend = DirectLUSolver()
    else:
        backend = IterativeSolver(IterativeSolverConfig())

    config = SolverConfig(
        max_iters=args.max_iters,
        log=args.log,
        collect_logs=True,
    )

    # Solve
    result = primal_revised_simplex(lp_std, backend, config)

    # Report
    print(f"\nStatus:     {result.status.value}")
    print(f"Iterations: {result.iterations}")
    if result.objective is not None:
        print(f"Objective:  {result.objective:.10e}")
    if result.x is not None:
        nz = (result.x > 1e-10).sum()
        print(f"Solution:   {len(result.x)} vars, {nz} nonzero")

    # Export
    if args.export_csv and result.log_records:
        export_csv(result.log_records, args.export_csv)
        print(f"Exported CSV to {args.export_csv}")
    if args.export_json and result.log_records:
        export_json(result.log_records, args.export_json)
        print(f"Exported JSON to {args.export_json}")


if __name__ == "__main__":
    main()
