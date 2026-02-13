"""Core data types for the simplex-krylov solver."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np
from numpy.typing import NDArray
from scipy import sparse


class SolveStatus(Enum):
    """Termination status of the simplex solver."""

    OPTIMAL = "optimal"
    CONVERGED = "converged"
    UNBOUNDED = "unbounded"
    ITER_LIMIT = "iter_limit"
    NUMERICAL = "numerical"


@dataclass
class LP_LEQ:
    """LP in the accepted input form:  min c'x  s.t.  Ax <= b, x >= 0, b >= 0.

    Attributes
    ----------
    A : sparse.spmatrix
        Constraint matrix (m x n), sparse.
    b : NDArray
        Right-hand side vector (m,).  Must be >= 0 for MVP.
    c : NDArray
        Objective coefficients (n,).
    """

    A: sparse.spmatrix
    b: NDArray
    c: NDArray


@dataclass
class LP_GENERAL:
    """LP with mixed constraint types:  min c'x  s.t.  row constraints, var bounds.

    Each row has a type: 'L' (<=), 'G' (>=), or 'E' (=).

    Attributes
    ----------
    A : sparse.spmatrix
        Constraint matrix (m x n), sparse.
    b : NDArray
        Right-hand side vector (m,).
    c : NDArray
        Objective coefficients (n,).
    row_types : list[str]
        Constraint type per row: 'L', 'G', or 'E'.
    var_lb : NDArray
        Lower bounds per variable (n,), default 0.
    var_ub : NDArray
        Upper bounds per variable (n,), default +inf.
    """

    A: sparse.spmatrix
    b: NDArray
    c: NDArray
    row_types: list[str]
    var_lb: NDArray
    var_ub: NDArray


@dataclass
class LP_STD:
    """LP in standard form:  min c'x  s.t.  Ax = b, x >= 0.

    After conversion, A is (m x n_total) and the variables may include
    original variables, slacks, surpluses, and artificials.

    Attributes
    ----------
    A : sparse.csc_matrix
        Augmented constraint matrix in CSC format.
    b : NDArray
        Right-hand side (m,).
    c : NDArray
        Objective coefficients (n_total,).
    num_orig_vars : int
        Number of original (non-slack/artificial) variables.
    num_constraints : int
        Number of constraints.
    initial_basis : NDArray
        Column indices of the initial feasible basis.
    num_artificials : int
        Number of artificial variables (for Big-M).  If > 0, check that
        they are zero at optimality to confirm feasibility.
    """

    A: sparse.csc_matrix
    b: NDArray
    c: NDArray
    num_orig_vars: int
    num_constraints: int
    initial_basis: NDArray = field(default_factory=lambda: np.array([], dtype=int))
    num_artificials: int = 0


@dataclass
class IterativeSolveInfo:
    """Stats from one iterative (GMRES) solve call."""

    converged: bool
    gmres_iters: int
    residual_norm: float
    info_flag: int  # 0 = success, >0 = not converged, <0 = illegal input


@dataclass
class IterationRecord:
    """Per-simplex-iteration log record."""

    iteration: int
    objective: float
    min_reduced_cost: float
    entering_var: int | None = None
    leaving_var: int | None = None
    step_length: float | None = None
    basis_residual: float | None = None
    dual_residual: float | None = None

    # Iterative-solve specific (None for direct backend)
    solve_xb_info: IterativeSolveInfo | None = None
    solve_y_info: IterativeSolveInfo | None = None
    solve_d_info: IterativeSolveInfo | None = None


@dataclass
class SolveResult:
    """Result returned by the simplex solver.

    Attributes
    ----------
    status : SolveStatus
        Termination status.
    x : NDArray | None
        Optimal primal solution (original variables only), or None.
    objective : float | None
        Optimal objective value, or None.
    iterations : int
        Number of simplex iterations performed.
    log_records : list[IterationRecord]
        Per-iteration log records (if collect_logs was True).
    """

    status: SolveStatus
    x: NDArray | None = None
    objective: float | None = None
    iterations: int = 0
    log_records: list[IterationRecord] = field(default_factory=list)
