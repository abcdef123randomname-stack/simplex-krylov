"""Primal revised simplex method."""

from __future__ import annotations

import numpy as np

from simplex_krylov.config import SolverConfig
from simplex_krylov.linsolve.base import BasisSolverBase
from simplex_krylov.solvers.basis import BasisManager
from simplex_krylov.solvers.pricing import compute_reduced_costs, dantzig_pricing
from simplex_krylov.solvers.pivot_rules import ratio_test
from simplex_krylov.types import (
    LP_STD,
    IterationRecord,
    IterativeSolveInfo,
    SolveResult,
    SolveStatus,
)
from simplex_krylov.utils.progress import ProgressBar


def primal_revised_simplex(
    lp: LP_STD,
    backend: BasisSolverBase,
    config: SolverConfig | None = None,
) -> SolveResult:
    """Solve an LP in standard form using primal revised simplex.

    Parameters
    ----------
    lp : LP_STD
        LP in standard form (from ``to_standard_form``).
    backend : BasisSolverBase
        Linear system backend (DirectLUSolver or IterativeSolver).
    config : SolverConfig, optional
        Solver configuration.  Defaults to SolverConfig().

    Returns
    -------
    SolveResult
        Contains status, optimal solution (original vars), objective,
        iteration count, and optional log records.
    """
    if config is None:
        config = SolverConfig()

    A = lp.A
    b = lp.b
    c = lp.c
    n_total = A.shape[1]

    # Use the initial basis from LP_STD (set by standardization)
    initial_basis = lp.initial_basis.copy()
    basis_mgr = BasisManager(A, initial_basis, backend)

    log_records: list[IterationRecord] = []

    # Track the last known solution for partial-progress reporting
    last_x_B: np.ndarray | None = None
    last_B_idx: np.ndarray | None = None
    last_objective: float | None = None

    # Numerical safeguard: scale threshold with problem size
    # For larger problems, allow proportionally larger residuals
    num_threshold = config.feas_tol * max(1e4, 10.0 * np.linalg.norm(b) + 1.0)

    # Objective convergence tracking (ring buffer)
    use_obj_gap = config.obj_rel_gap is not None
    gap_window = config.obj_gap_window
    obj_history: list[float] = []  # up to gap_window + 1 entries

    # Progress bar (only created when config.progress is True)
    pbar: ProgressBar | None = None
    if config.progress:
        pbar = ProgressBar(total=config.max_iters, prefix="simplex", width=25)

    for iteration in range(config.max_iters):
        B_idx = basis_mgr.basis_indices.copy()
        N_idx = basis_mgr.nonbasic_indices

        # ----------------------------------------------------------
        # Step 1: Compute basic solution  x_B = B^{-1} b
        # ----------------------------------------------------------
        x_B, xb_info = basis_mgr.solve(b)

        # Current objective (true objective, excluding Big-M costs)
        x_full = _build_full_solution(x_B, B_idx, n_total)
        true_obj = float(lp.c[: lp.num_orig_vars] @ x_full[: lp.num_orig_vars])

        # Track last solution
        last_x_B = x_B.copy()
        last_B_idx = B_idx.copy()
        last_objective = true_obj

        # Basis residual check
        B_mat = basis_mgr.get_B()
        basis_residual = float(np.linalg.norm(B_mat @ x_B - b))

        # ----------------------------------------------------------
        # Step 2: Compute dual multipliers  y = B^{-T} c_B
        # ----------------------------------------------------------
        c_B = c[B_idx]
        y, y_info = basis_mgr.solve_transpose(c_B)

        # Dual residual check
        dual_residual = float(np.linalg.norm(B_mat.T @ y - c_B))

        # ----------------------------------------------------------
        # Step 3: Compute reduced costs  cbar_N = c_N - A_N^T y
        # ----------------------------------------------------------
        c_N = c[N_idx]
        A_N = A[:, N_idx]
        reduced_costs = compute_reduced_costs(c_N, A_N, y)

        # ----------------------------------------------------------
        # Step 4: Optimality test
        # ----------------------------------------------------------
        entering_local, min_rc = dantzig_pricing(reduced_costs)

        # Build partial log record
        record = IterationRecord(
            iteration=iteration,
            objective=true_obj,
            min_reduced_cost=min_rc,
            basis_residual=basis_residual,
            dual_residual=dual_residual,
            solve_xb_info=_extract_iterative_info(xb_info),
            solve_y_info=_extract_iterative_info(y_info),
        )

        if min_rc >= -config.opt_tol:
            # Optimal
            record.entering_var = None
            record.leaving_var = None
            if config.collect_logs:
                log_records.append(record)
            if config.log:
                _print_iter(record, final=True)
            if pbar is not None:
                pbar.finish(f"OPTIMAL at iter {iteration + 1}, obj={true_obj:+.6e}")

            return SolveResult(
                status=SolveStatus.OPTIMAL,
                x=x_full[: lp.num_orig_vars],
                objective=true_obj,
                iterations=iteration + 1,
                log_records=log_records,
            )

        # ----------------------------------------------------------
        # Step 4b: Objective convergence test (early stop by precision)
        # ----------------------------------------------------------
        if use_obj_gap:
            obj_history.append(true_obj)
            if len(obj_history) > gap_window:
                old_obj = obj_history[-gap_window - 1]
                rel_change = abs(true_obj - old_obj) / max(1.0, abs(true_obj))
                if rel_change < config.obj_rel_gap:
                    record.entering_var = None
                    record.leaving_var = None
                    if config.collect_logs:
                        log_records.append(record)
                    if pbar is not None:
                        pbar.finish(
                            f"CONVERGED at iter {iteration + 1}, "
                            f"obj={true_obj:+.6e}, "
                            f"Δobj/obj={rel_change:.2e} < {config.obj_rel_gap:.0e}"
                        )
                    return SolveResult(
                        status=SolveStatus.CONVERGED,
                        x=x_full[: lp.num_orig_vars],
                        objective=true_obj,
                        iterations=iteration + 1,
                        log_records=log_records,
                    )

        # ----------------------------------------------------------
        # Step 5: Entering variable (global index)
        # ----------------------------------------------------------
        entering_global = int(N_idx[entering_local])
        record.entering_var = entering_global

        # ----------------------------------------------------------
        # Step 6: Direction  d = B^{-1} a_j
        # ----------------------------------------------------------
        a_j = np.asarray(A[:, entering_global].toarray()).ravel()
        d, d_info = basis_mgr.solve(a_j)

        record.solve_d_info = _extract_iterative_info(d_info)

        # ----------------------------------------------------------
        # Step 7: Ratio test → leaving variable
        # ----------------------------------------------------------
        leaving_pos, step = ratio_test(x_B, d, config.pivot_tol)

        if leaving_pos is None:
            # Unbounded
            record.leaving_var = None
            record.step_length = None
            if config.collect_logs:
                log_records.append(record)
            if config.log:
                _print_iter(record, final=True)
            if pbar is not None:
                pbar.finish(f"UNBOUNDED at iter {iteration + 1}")

            return SolveResult(
                status=SolveStatus.UNBOUNDED,
                iterations=iteration + 1,
                log_records=log_records,
            )

        leaving_global = int(B_idx[leaving_pos])
        record.leaving_var = leaving_global
        record.step_length = step

        if config.collect_logs:
            log_records.append(record)
        if config.log:
            _print_iter(record)

        # ----------------------------------------------------------
        # Step 8: Numerical safeguard
        # ----------------------------------------------------------
        if basis_residual > num_threshold:
            if pbar is not None:
                pbar.finish(f"NUMERICAL at iter {iteration + 1}, |res|={basis_residual:.2e}")
            x_full = _build_full_solution(x_B, B_idx, n_total)
            return SolveResult(
                status=SolveStatus.NUMERICAL,
                x=x_full[: lp.num_orig_vars],
                objective=true_obj,
                iterations=iteration + 1,
                log_records=log_records,
            )

        # ----------------------------------------------------------
        # Step 9: Progress bar update
        # ----------------------------------------------------------
        if pbar is not None:
            pbar.update(
                iteration + 1,
                suffix=f"obj={true_obj:+.4e} rc={min_rc:+.2e} |res|={basis_residual:.1e}",
            )

        # ----------------------------------------------------------
        # Step 10: Pivot
        # ----------------------------------------------------------
        basis_mgr.pivot(entering_global, leaving_pos)

    # Iteration limit reached — return current best solution
    if pbar is not None:
        pbar.finish(f"ITER_LIMIT ({config.max_iters}), obj={last_objective:+.6e}")
    x_full = _build_full_solution(last_x_B, last_B_idx, n_total)
    return SolveResult(
        status=SolveStatus.ITER_LIMIT,
        x=x_full[: lp.num_orig_vars],
        objective=last_objective,
        iterations=config.max_iters,
        log_records=log_records,
    )


# ======================================================================
# Helpers
# ======================================================================


def _build_full_solution(x_B: np.ndarray, B_idx: np.ndarray, n_total: int) -> np.ndarray:
    """Reconstruct full x vector from basic values."""
    x = np.zeros(n_total)
    x[B_idx] = x_B
    return x


def _extract_iterative_info(info: dict) -> IterativeSolveInfo | None:
    """Extract IterativeSolveInfo from backend info dict, if present."""
    return info.get("iterative_info")


def _print_iter(record: IterationRecord, final: bool = False) -> None:
    """Print a concise iteration summary to console."""
    tag = "OPT" if final and record.entering_var is None else "   "
    parts = [
        f"iter {record.iteration:5d}",
        f"obj {record.objective:+14.8e}",
        f"rc {record.min_reduced_cost:+10.3e}",
    ]
    if record.entering_var is not None:
        parts.append(f"enter {record.entering_var:4d}")
    if record.leaving_var is not None:
        parts.append(f"leave {record.leaving_var:4d}")
    if record.step_length is not None:
        parts.append(f"step {record.step_length:10.4e}")
    if record.basis_residual is not None:
        parts.append(f"|Bxb-b| {record.basis_residual:.2e}")
    if record.solve_xb_info is not None:
        parts.append(f"gmres_xb {record.solve_xb_info.gmres_iters}")

    print(f"[{tag}] " + " | ".join(parts))
