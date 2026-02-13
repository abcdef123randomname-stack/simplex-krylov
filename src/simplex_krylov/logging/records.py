"""Convert iteration records to flat dictionaries for export."""

from __future__ import annotations

from simplex_krylov.types import IterationRecord, IterativeSolveInfo


def _solve_info_to_dict(prefix: str, info: IterativeSolveInfo | None) -> dict:
    """Flatten an IterativeSolveInfo into a dict with prefixed keys."""
    if info is None:
        return {}
    return {
        f"{prefix}_converged": info.converged,
        f"{prefix}_gmres_iters": info.gmres_iters,
        f"{prefix}_residual_norm": info.residual_norm,
        f"{prefix}_info_flag": info.info_flag,
    }


def record_to_dict(rec: IterationRecord) -> dict:
    """Convert a single IterationRecord to a flat dictionary."""
    d: dict = {
        "iteration": rec.iteration,
        "objective": rec.objective,
        "min_reduced_cost": rec.min_reduced_cost,
        "entering_var": rec.entering_var,
        "leaving_var": rec.leaving_var,
        "step_length": rec.step_length,
        "basis_residual": rec.basis_residual,
        "dual_residual": rec.dual_residual,
    }
    d.update(_solve_info_to_dict("xb", rec.solve_xb_info))
    d.update(_solve_info_to_dict("y", rec.solve_y_info))
    d.update(_solve_info_to_dict("d", rec.solve_d_info))
    return d


def records_to_dicts(records: list[IterationRecord]) -> list[dict]:
    """Convert a list of IterationRecords to a list of flat dicts."""
    return [record_to_dict(r) for r in records]
