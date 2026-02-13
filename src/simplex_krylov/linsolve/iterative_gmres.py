"""Iterative Krylov basis-solve backend (GMRES, BiCGSTAB, LGMRES, etc.)."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from numpy.typing import NDArray
from scipy import sparse
from scipy.sparse.linalg import (
    LinearOperator,
    bicgstab,
    cgs,
    gcrotmk,
    gmres,
    lgmres,
    spilu,
)

from simplex_krylov.config import IterativeSolverConfig, KrylovMethod
from simplex_krylov.linsolve.base import BasisSolverBase
from simplex_krylov.types import IterativeSolveInfo


# Map KrylovMethod enum to scipy solver functions
_KRYLOV_SOLVERS: dict[KrylovMethod, Callable] = {
    KrylovMethod.GMRES: gmres,
    KrylovMethod.BICGSTAB: bicgstab,
    KrylovMethod.LGMRES: lgmres,
    KrylovMethod.CGS: cgs,
    KrylovMethod.GCROTMK: gcrotmk,
}


class IterativeSolver(BasisSolverBase):
    """Basis solve via a Krylov method with optional ILU preconditioning.

    Supports GMRES, BiCGSTAB, LGMRES, CGS, and GCROT(m,k).
    On ``refactor(B)``, optionally builds an ILU preconditioner.
    """

    def __init__(self, config: IterativeSolverConfig | None = None) -> None:
        self.config = config or IterativeSolverConfig()
        self._B: sparse.csc_matrix | None = None
        self._precond: LinearOperator | None = None
        self._precond_T: LinearOperator | None = None

    # ------------------------------------------------------------------
    def refactor(self, B: sparse.spmatrix) -> None:
        """Store B and (optionally) build ILU preconditioner."""
        self._B = sparse.csc_matrix(B)
        self._precond = None
        self._precond_T = None

        if self.config.use_ilu:
            try:
                ilu = spilu(
                    self._B,
                    drop_tol=self.config.ilu_drop_tol,
                    fill_factor=self.config.ilu_fill_factor,
                )
                m = self._B.shape[0]
                self._precond = LinearOperator(shape=(m, m), matvec=ilu.solve)
                # For the transpose system, build ILU of B^T
                ilu_T = spilu(
                    self._B.T.tocsc(),
                    drop_tol=self.config.ilu_drop_tol,
                    fill_factor=self.config.ilu_fill_factor,
                )
                self._precond_T = LinearOperator(shape=(m, m), matvec=ilu_T.solve)
            except RuntimeError:
                # ILU may fail on singular/near-singular matrices; proceed without
                self._precond = None
                self._precond_T = None

    # ------------------------------------------------------------------
    def solve(self, rhs: NDArray) -> tuple[NDArray, dict[str, Any]]:
        """Solve B x = rhs via the configured Krylov method."""
        if self._B is None:
            raise RuntimeError("Must call refactor() before solve().")

        x, info_dict = self._krylov_solve(self._B, rhs, self._precond)
        return x, info_dict

    # ------------------------------------------------------------------
    def solve_transpose(self, rhs: NDArray) -> tuple[NDArray, dict[str, Any]]:
        """Solve B^T x = rhs via the configured Krylov method."""
        if self._B is None:
            raise RuntimeError("Must call refactor() before solve_transpose().")

        B_T = self._B.T.tocsc()
        x, info_dict = self._krylov_solve(B_T, rhs, self._precond_T)
        return x, info_dict

    # ------------------------------------------------------------------
    def _krylov_solve(
        self,
        A: sparse.spmatrix,
        rhs: NDArray,
        M: LinearOperator | None,
    ) -> tuple[NDArray, dict[str, Any]]:
        """Run the selected Krylov solver and package stats."""
        method = self.config.method
        solver_fn = _KRYLOV_SOLVERS[method]

        # Track iteration count via callback
        iter_count = [0]

        def _callback(xk: Any) -> None:
            iter_count[0] += 1

        # Build keyword args — different solvers accept slightly different params
        kwargs: dict[str, Any] = {
            "maxiter": self.config.maxiter,
            "M": M,
        }

        # Tolerance parameter name differs across scipy versions and solvers
        if method == KrylovMethod.GMRES:
            kwargs["rtol"] = self.config.tol
            kwargs["callback"] = _callback
            kwargs["callback_type"] = "legacy"
        elif method == KrylovMethod.LGMRES:
            kwargs["rtol"] = self.config.tol
            # lgmres doesn't support callback_type
        elif method in (KrylovMethod.BICGSTAB, KrylovMethod.CGS):
            kwargs["rtol"] = self.config.tol
            kwargs["callback"] = _callback
        elif method == KrylovMethod.GCROTMK:
            kwargs["rtol"] = self.config.tol
            kwargs["callback"] = _callback

        x, info_flag = solver_fn(A, rhs.astype(float), **kwargs)

        residual_norm = float(np.linalg.norm(A @ x - rhs))
        converged = info_flag == 0

        solve_info = IterativeSolveInfo(
            converged=converged,
            gmres_iters=iter_count[0],
            residual_norm=residual_norm,
            info_flag=info_flag,
        )

        info_dict: dict[str, Any] = {
            "residual_norm": residual_norm,
            "iterative_info": solve_info,
        }
        return x, info_dict
