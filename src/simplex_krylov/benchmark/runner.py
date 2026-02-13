"""Benchmark runner: solve an LP with HiGHS + multiple simplex backends, collect metrics."""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from simplex_krylov.benchmark.reference import (
    ReferenceResult,
    solve_with_highs_general,
    solve_with_highs_leq,
)
from simplex_krylov.config import IterativeSolverConfig, KrylovMethod, SolverConfig
from simplex_krylov.linsolve import DirectLUSolver, IterativeSolver
from simplex_krylov.linsolve.base import BasisSolverBase
from simplex_krylov.preprocess.standardize import to_standard_form, to_standard_form_general
from simplex_krylov.solvers import primal_revised_simplex
from simplex_krylov.types import LP_GENERAL, LP_LEQ


@dataclass
class MethodResult:
    """Result of one solver method on one LP."""

    method_name: str
    parameters: str
    status: str
    objective: float | None
    obj_error_vs_highs: float | None
    max_infeasibility: float | None
    solution_diff_norm: float | None
    iterations: int
    wall_time: float
    accuracy_pass: bool


@dataclass
class BenchmarkResult:
    """Full benchmark result for one LP problem."""

    problem_name: str
    num_constraints: int
    num_variables: int
    highs_result: ReferenceResult
    method_results: list[MethodResult] = field(default_factory=list)


def _compute_infeasibility_leq(lp: LP_LEQ, x: NDArray | None) -> float | None:
    """Compute max constraint violation for LP_LEQ: max(Ax - b, 0) and max(-x, 0)."""
    if x is None:
        return None
    Ax = lp.A @ x
    constraint_viol = np.maximum(Ax - lp.b, 0.0).max() if len(lp.b) > 0 else 0.0
    bound_viol = np.maximum(-x, 0.0).max()
    return float(max(constraint_viol, bound_viol))


def _compute_infeasibility_general(lp: LP_GENERAL, x: NDArray | None) -> float | None:
    """Compute max constraint violation for LP_GENERAL."""
    if x is None:
        return None
    Ax = np.asarray(lp.A @ x).ravel()
    max_viol = 0.0
    for i, rt in enumerate(lp.row_types):
        if rt == "L":
            max_viol = max(max_viol, Ax[i] - lp.b[i])
        elif rt == "G":
            max_viol = max(max_viol, lp.b[i] - Ax[i])
        elif rt == "E":
            max_viol = max(max_viol, abs(Ax[i] - lp.b[i]))
    # Variable bound violations
    lb_viol = np.maximum(lp.var_lb - x, 0.0)
    ub_viol = np.maximum(x - lp.var_ub, 0.0)
    max_viol = max(max_viol, float(lb_viol.max()), float(ub_viol.max()))
    return float(max_viol)


def _default_method_configs() -> list[tuple[str, str, BasisSolverBase]]:
    """Return the default set of (name, params_str, backend) to benchmark."""
    methods: list[tuple[str, str, BasisSolverBase]] = []

    # --- Direct LU ---
    methods.append(("Direct LU", "splu", DirectLUSolver()))

    # --- GMRES variants ---
    for tol in [1e-10, 1e-8, 1e-6]:
        for use_ilu in [True, False]:
            cfg = IterativeSolverConfig(method=KrylovMethod.GMRES, tol=tol, use_ilu=use_ilu)
            ilu_tag = "+ILU" if use_ilu else ""
            name = f"GMRES{ilu_tag}"
            params = f"tol={tol:.0e}"
            if use_ilu:
                params += f", ilu_drop={cfg.ilu_drop_tol:.0e}"
            methods.append((name, params, IterativeSolver(cfg)))

    # --- BiCGSTAB variants ---
    for tol in [1e-10, 1e-8]:
        for use_ilu in [True, False]:
            cfg = IterativeSolverConfig(method=KrylovMethod.BICGSTAB, tol=tol, use_ilu=use_ilu)
            ilu_tag = "+ILU" if use_ilu else ""
            name = f"BiCGSTAB{ilu_tag}"
            params = f"tol={tol:.0e}"
            if use_ilu:
                params += f", ilu_drop={cfg.ilu_drop_tol:.0e}"
            methods.append((name, params, IterativeSolver(cfg)))

    # --- LGMRES + ILU ---
    cfg = IterativeSolverConfig(method=KrylovMethod.LGMRES, tol=1e-10, use_ilu=True)
    methods.append(("LGMRES+ILU", f"tol={cfg.tol:.0e}", IterativeSolver(cfg)))

    # --- GCROT(m,k) + ILU ---
    cfg = IterativeSolverConfig(method=KrylovMethod.GCROTMK, tol=1e-10, use_ilu=True)
    methods.append(("GCROT(m,k)+ILU", f"tol={cfg.tol:.0e}", IterativeSolver(cfg)))

    return methods


def run_benchmark(
    lp: LP_LEQ | LP_GENERAL,
    problem_name: str = "LP",
    solver_config: SolverConfig | None = None,
    method_configs: list[tuple[str, str, BasisSolverBase]] | None = None,
    accuracy_tol: float = 1e-6,
    big_m: float = 1e6,
) -> BenchmarkResult:
    """Run a full benchmark: HiGHS reference + all method variants.

    Parameters
    ----------
    lp : LP_LEQ or LP_GENERAL
        The LP to solve.
    problem_name : str
        Human-readable name for the problem.
    solver_config : SolverConfig, optional
        Simplex solver config (shared across all backends).
    method_configs : list of (name, params_str, backend), optional
        Custom list of backends to test.
    accuracy_tol : float
        Tolerance for declaring accuracy pass/fail vs HiGHS.
    big_m : float
        Big-M penalty for artificial variables (LP_GENERAL only).

    Returns
    -------
    BenchmarkResult
    """
    if solver_config is None:
        solver_config = SolverConfig(log=False, collect_logs=False)

    if method_configs is None:
        method_configs = _default_method_configs()

    is_general = isinstance(lp, LP_GENERAL)
    m = lp.A.shape[0]
    n = lp.A.shape[1]

    # --- Step 1: HiGHS reference ---
    if is_general:
        highs_ref = solve_with_highs_general(lp)
    else:
        highs_ref = solve_with_highs_leq(lp)

    bench = BenchmarkResult(
        problem_name=problem_name,
        num_constraints=m,
        num_variables=n,
        highs_result=highs_ref,
    )

    # --- Step 2: Standard form (shared) ---
    if is_general:
        lp_std = to_standard_form_general(lp, big_m=big_m)
    else:
        lp_std = to_standard_form(lp)

    # --- Step 3: Run each method ---
    n_methods = len(method_configs)
    for method_idx, (method_name, params_str, backend) in enumerate(method_configs, 1):
        # Print method header for progress visibility
        label = f"{method_name} ({params_str})"
        sys.stdout.write(f"\r  [{method_idx:>2}/{n_methods}] {label:<50s}")
        sys.stdout.flush()

        # Enable progress bar inside the solver
        run_config = SolverConfig(
            max_iters=solver_config.max_iters,
            opt_tol=solver_config.opt_tol,
            pivot_tol=solver_config.pivot_tol,
            feas_tol=solver_config.feas_tol,
            log=solver_config.log,
            collect_logs=solver_config.collect_logs,
            progress=solver_config.progress,
        )

        t0 = time.perf_counter()
        try:
            result = primal_revised_simplex(lp_std, backend, run_config)
            elapsed = time.perf_counter() - t0

            obj = result.objective
            x_orig = result.x

            # Objective error vs HiGHS
            if obj is not None and highs_ref.objective is not None:
                obj_error = abs(obj - highs_ref.objective)
            else:
                obj_error = None

            # Max infeasibility
            if is_general:
                max_infeas = _compute_infeasibility_general(lp, x_orig)
            else:
                max_infeas = _compute_infeasibility_leq(lp, x_orig)

            # Solution difference norm vs HiGHS
            if x_orig is not None and highs_ref.x is not None:
                if len(x_orig) == len(highs_ref.x):
                    sol_diff = float(np.linalg.norm(x_orig - highs_ref.x))
                else:
                    sol_diff = None
            else:
                sol_diff = None

            # Accuracy pass? Accept both "optimal" and "converged" status
            is_good = result.status.value in ("optimal", "converged")
            acc_pass = (
                is_good
                and obj_error is not None
                and obj_error < accuracy_tol
                and max_infeas is not None
                and max_infeas < accuracy_tol
            )

            bench.method_results.append(
                MethodResult(
                    method_name=method_name,
                    parameters=params_str,
                    status=result.status.value,
                    objective=obj,
                    obj_error_vs_highs=obj_error,
                    max_infeasibility=max_infeas,
                    solution_diff_norm=sol_diff,
                    iterations=result.iterations,
                    wall_time=elapsed,
                    accuracy_pass=acc_pass,
                )
            )
        except Exception as e:
            elapsed = time.perf_counter() - t0
            bench.method_results.append(
                MethodResult(
                    method_name=method_name,
                    parameters=params_str,
                    status=f"ERROR: {e}",
                    objective=None,
                    obj_error_vs_highs=None,
                    max_infeasibility=None,
                    solution_diff_norm=None,
                    iterations=0,
                    wall_time=elapsed,
                    accuracy_pass=False,
                )
            )

    return bench
