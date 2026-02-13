"""HiGHS reference solver via scipy.optimize.linprog.

SciPy >= 1.7 ships with the HiGHS LP solver as its default backend for
``linprog``.  We use it to obtain a trusted reference solution for each LP,
against which our simplex implementations are compared.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linprog

from simplex_krylov.types import LP_GENERAL, LP_LEQ


@dataclass
class ReferenceResult:
    """Result from the HiGHS reference solver."""

    status: str  # "optimal", "infeasible", "unbounded", "error"
    x: NDArray | None
    objective: float | None
    wall_time: float  # seconds
    message: str


def solve_with_highs_leq(lp: LP_LEQ) -> ReferenceResult:
    """Solve an LP_LEQ using scipy.optimize.linprog (HiGHS backend)."""
    m, n = lp.A.shape
    A_dense = lp.A.toarray() if hasattr(lp.A, "toarray") else np.asarray(lp.A)

    t0 = time.perf_counter()
    try:
        res = linprog(
            c=lp.c,
            A_ub=A_dense,
            b_ub=lp.b,
            bounds=[(0, None)] * n,
            method="highs",
        )
        return _wrap_linprog_result(res, time.perf_counter() - t0)
    except Exception as e:
        return ReferenceResult(
            status="error",
            x=None,
            objective=None,
            wall_time=time.perf_counter() - t0,
            message=str(e),
        )


def solve_with_highs_general(lp: LP_GENERAL) -> ReferenceResult:
    """Solve an LP_GENERAL using scipy.optimize.linprog (HiGHS backend).

    Translates row types and variable bounds into linprog's interface.
    """
    m, n = lp.A.shape
    A_full = lp.A.toarray() if hasattr(lp.A, "toarray") else np.asarray(lp.A)

    # Separate into A_ub (<=), A_eq (=), and handle G (>=) by flipping
    ub_rows_A, ub_rows_b = [], []
    eq_rows_A, eq_rows_b = [], []

    for i, rt in enumerate(lp.row_types):
        if rt == "L":
            ub_rows_A.append(A_full[i, :])
            ub_rows_b.append(lp.b[i])
        elif rt == "G":
            # Ax >= b  →  -Ax <= -b
            ub_rows_A.append(-A_full[i, :])
            ub_rows_b.append(-lp.b[i])
        elif rt == "E":
            eq_rows_A.append(A_full[i, :])
            eq_rows_b.append(lp.b[i])

    A_ub = np.array(ub_rows_A) if ub_rows_A else None
    b_ub = np.array(ub_rows_b) if ub_rows_b else None
    A_eq = np.array(eq_rows_A) if eq_rows_A else None
    b_eq = np.array(eq_rows_b) if eq_rows_b else None

    # Variable bounds
    bounds = [(float(lp.var_lb[j]), float(lp.var_ub[j])) for j in range(n)]
    # Replace inf with None for linprog
    bounds = [
        (lb if np.isfinite(lb) else None, ub if np.isfinite(ub) else None) for lb, ub in bounds
    ]

    t0 = time.perf_counter()
    try:
        res = linprog(
            c=lp.c,
            A_ub=A_ub,
            b_ub=b_ub,
            A_eq=A_eq,
            b_eq=b_eq,
            bounds=bounds,
            method="highs",
        )
        return _wrap_linprog_result(res, time.perf_counter() - t0)
    except Exception as e:
        return ReferenceResult(
            status="error",
            x=None,
            objective=None,
            wall_time=time.perf_counter() - t0,
            message=str(e),
        )


# Keep backward compatibility
solve_with_highs = solve_with_highs_leq


def _wrap_linprog_result(res, elapsed: float) -> ReferenceResult:
    """Wrap a scipy linprog result into a ReferenceResult."""
    if res.success:
        return ReferenceResult(
            status="optimal",
            x=res.x,
            objective=float(res.fun),
            wall_time=elapsed,
            message=res.message,
        )
    msg_lower = res.message.lower()
    if "infeasible" in msg_lower:
        status = "infeasible"
    elif "unbounded" in msg_lower:
        status = "unbounded"
    else:
        status = "error"
    return ReferenceResult(
        status=status,
        x=None,
        objective=None,
        wall_time=elapsed,
        message=res.message,
    )
