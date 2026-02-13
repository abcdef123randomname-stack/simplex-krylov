#!/usr/bin/env python
"""Batch-solve all MPS files in a directory with both backends.

Usage:
    python scripts/batch_run.py /path/to/mps_folder/ [--max-iters 10000]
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
    parser = argparse.ArgumentParser(description="Batch-solve MPS files.")
    parser.add_argument("mps_dir", type=str, help="Directory containing .mps files")
    parser.add_argument("--max-iters", type=int, default=10000)
    args = parser.parse_args()

    mps_dir = Path(args.mps_dir)
    mps_files = sorted(mps_dir.glob("*.mps"))

    if not mps_files:
        print(f"No .mps files found in {mps_dir}")
        return

    config = SolverConfig(max_iters=args.max_iters, log=False, collect_logs=False)

    print(
        f"{'Problem':<20} {'m':>5} {'n':>5} {'Backend':<15} {'Status':<12} {'Obj':>16} {'Iters':>6} {'Time':>8}"
    )
    print("-" * 100)

    for mps_file in mps_files:
        try:
            lp_leq = read_mps_to_leq(mps_file)
            lp_std = to_standard_form(lp_leq)
        except Exception as e:
            print(f"{mps_file.stem:<20}  ERROR reading: {e}")
            continue

        m, n = lp_std.num_constraints, lp_std.num_orig_vars

        for bname, backend in [
            ("Direct", DirectLUSolver()),
            ("GMRES+ILU", IterativeSolver(IterativeSolverConfig())),
        ]:
            t0 = time.perf_counter()
            try:
                result = primal_revised_simplex(lp_std, backend, config)
                elapsed = time.perf_counter() - t0
                obj_str = f"{result.objective:.8e}" if result.objective is not None else "N/A"
                print(
                    f"{mps_file.stem:<20} {m:>5} {n:>5} {bname:<15} "
                    f"{result.status.value:<12} {obj_str:>16} {result.iterations:>6} "
                    f"{elapsed:>7.3f}s"
                )
            except Exception as e:
                elapsed = time.perf_counter() - t0
                print(
                    f"{mps_file.stem:<20} {m:>5} {n:>5} {bname:<15} "
                    f"{'ERROR':<12} {'N/A':>16} {'N/A':>6} {elapsed:>7.3f}s  {e}"
                )


if __name__ == "__main__":
    main()
