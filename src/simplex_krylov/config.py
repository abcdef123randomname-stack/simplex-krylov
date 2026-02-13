"""Solver configuration dataclass."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class KrylovMethod(Enum):
    """Supported Krylov iterative methods."""

    GMRES = "gmres"
    BICGSTAB = "bicgstab"
    LGMRES = "lgmres"
    CGS = "cgs"
    GCROTMK = "gcrotmk"


@dataclass
class SolverConfig:
    """Configuration for the primal revised simplex solver.

    The solver exits when **any** of the following conditions is met:
      1. Optimality: min reduced cost >= -opt_tol.
      2. Iteration limit: iterations >= max_iters.
      3. Objective convergence: relative objective change over
         ``obj_gap_window`` iterations < ``obj_rel_gap`` (if set).
      4. Numerical issue: basis residual exceeds threshold.

    Attributes
    ----------
    max_iters : int
        Maximum number of simplex iterations before termination.
    opt_tol : float
        Optimality tolerance: if min reduced cost >= -opt_tol, declare optimal.
    pivot_tol : float
        Positivity threshold for the ratio test (d_r must exceed this).
    feas_tol : float
        Feasibility / residual tolerance for basis solve checks.
    obj_rel_gap : float | None
        If set, the solver stops early when the relative change in objective
        over the last ``obj_gap_window`` iterations is below this value.
        For example, ``1e-8`` means "stop when objective barely changes".
        ``None`` disables this criterion (default).
    obj_gap_window : int
        Number of past iterations to look back when evaluating objective
        convergence.  Only used when ``obj_rel_gap`` is set.
    log : bool
        If True, print per-iteration info to console.
    collect_logs : bool
        If True, collect per-iteration records in a list for export.
    progress : bool
        If True, display a live progress bar during solving.
    """

    max_iters: int = 10_000
    opt_tol: float = 1e-8
    pivot_tol: float = 1e-8
    feas_tol: float = 1e-8
    obj_rel_gap: float | None = None
    obj_gap_window: int = 50
    log: bool = False
    collect_logs: bool = True
    progress: bool = False


@dataclass
class IterativeSolverConfig:
    """Configuration specific to the iterative Krylov basis-solve backend.

    Attributes
    ----------
    method : KrylovMethod
        Which Krylov method to use (GMRES, BiCGSTAB, LGMRES, etc.).
    tol : float
        Krylov solver relative tolerance.
    maxiter : int
        Maximum Krylov iterations per solve.
    use_ilu : bool
        Whether to build an ILU preconditioner on refactor.
    ilu_drop_tol : float
        Drop tolerance for ILU factorization.
    ilu_fill_factor : float
        Fill factor for ILU factorization.
    """

    method: KrylovMethod = KrylovMethod.GMRES
    tol: float = 1e-10
    maxiter: int = 200
    use_ilu: bool = True
    ilu_drop_tol: float = 1e-4
    ilu_fill_factor: float = 10.0

    @property
    def label(self) -> str:
        """Human-readable label for this configuration."""
        parts = [self.method.value.upper()]
        if self.use_ilu:
            parts.append("ILU")
        parts.append(f"tol={self.tol:.0e}")
        return "+".join(parts)
