"""Basis manager: tracks basis indices, extracts B, triggers refactor."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy import sparse

from simplex_krylov.linsolve.base import BasisSolverBase


class BasisManager:
    """Manages the current basis for the primal revised simplex method.

    Keeps track of which column indices are basic, extracts the basis
    matrix B from the full constraint matrix A, and delegates linear
    system solves to a pluggable backend.

    Parameters
    ----------
    A : sparse.csc_matrix
        Full constraint matrix (m x n_total) in standard form.
    basis_indices : NDArray[int]
        Initial basis column indices, shape (m,).
    backend : BasisSolverBase
        Linear system solver backend (direct or iterative).
    """

    def __init__(
        self,
        A: sparse.csc_matrix,
        basis_indices: NDArray,
        backend: BasisSolverBase,
    ) -> None:
        self.A = A
        self.basis_indices = np.array(basis_indices, dtype=int)
        self.backend = backend
        self._m = A.shape[0]

        # Initial factorization
        self.refactor()

    # ------------------------------------------------------------------
    @property
    def nonbasic_indices(self) -> NDArray:
        """Return sorted array of non-basic column indices."""
        all_cols = np.arange(self.A.shape[1])
        return np.setdiff1d(all_cols, self.basis_indices)

    # ------------------------------------------------------------------
    def get_B(self) -> sparse.csc_matrix:
        """Extract the current basis matrix B = A[:, basis_indices]."""
        return self.A[:, self.basis_indices].tocsc()

    # ------------------------------------------------------------------
    def refactor(self) -> None:
        """Rebuild / refactorize the basis matrix via the backend."""
        B = self.get_B()
        self.backend.refactor(B)

    # ------------------------------------------------------------------
    def solve(self, rhs: NDArray) -> tuple[NDArray, dict]:
        """Solve B x = rhs."""
        return self.backend.solve(rhs)

    # ------------------------------------------------------------------
    def solve_transpose(self, rhs: NDArray) -> tuple[NDArray, dict]:
        """Solve B^T x = rhs."""
        return self.backend.solve_transpose(rhs)

    # ------------------------------------------------------------------
    def pivot(self, entering: int, leaving_pos: int) -> None:
        """Perform a pivot: swap entering column for leaving column.

        Parameters
        ----------
        entering : int
            Global column index of the entering variable.
        leaving_pos : int
            Position *within* basis_indices of the leaving variable.
        """
        self.basis_indices[leaving_pos] = entering
        # MVP: refactor every pivot
        self.refactor()
