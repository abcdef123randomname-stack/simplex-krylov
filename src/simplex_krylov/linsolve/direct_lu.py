"""Direct sparse LU basis-solve backend."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import sparse
from scipy.sparse.linalg import SuperLU, splu

from simplex_krylov.linsolve.base import BasisSolverBase


class DirectLUSolver(BasisSolverBase):
    """Basis solve via sparse LU factorization (scipy.sparse.linalg.splu).

    On ``refactor(B)`` the basis is LU-factored.  Subsequent solves use
    the factored form for O(m) triangular solves.
    """

    def __init__(self) -> None:
        self._lu: SuperLU | None = None
        self._B: sparse.csc_matrix | None = None

    # ------------------------------------------------------------------
    def refactor(self, B: sparse.spmatrix) -> None:
        """LU-factorize B."""
        B_csc = sparse.csc_matrix(B)
        self._B = B_csc
        self._lu = splu(B_csc)

    # ------------------------------------------------------------------
    def solve(self, rhs: NDArray) -> tuple[NDArray, dict[str, Any]]:
        """Solve B x = rhs via LU."""
        if self._lu is None:
            raise RuntimeError("Must call refactor() before solve().")

        x = self._lu.solve(rhs.astype(float))

        # Compute residual for instrumentation
        residual = np.linalg.norm(self._B @ x - rhs)
        info: dict[str, Any] = {"residual_norm": residual}
        return x, info

    # ------------------------------------------------------------------
    def solve_transpose(self, rhs: NDArray) -> tuple[NDArray, dict[str, Any]]:
        """Solve B^T x = rhs via LU."""
        if self._lu is None:
            raise RuntimeError("Must call refactor() before solve_transpose().")

        x = self._lu.solve(rhs.astype(float), trans="T")

        # Compute residual for instrumentation
        residual = np.linalg.norm(self._B.T @ x - rhs)
        info: dict[str, Any] = {"residual_norm": residual}
        return x, info
