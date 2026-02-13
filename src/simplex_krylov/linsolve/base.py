"""Abstract base class for basis-solve backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from numpy.typing import NDArray
from scipy import sparse


class BasisSolverBase(ABC):
    """Interface that every basis-solve backend must implement.

    A backend receives the current basis matrix B (sparse, square, m x m)
    via ``refactor(B)``, and then provides forward and transpose solves.
    """

    @abstractmethod
    def refactor(self, B: sparse.spmatrix) -> None:
        """(Re)factorize / prepare the basis matrix for subsequent solves.

        Parameters
        ----------
        B : sparse.spmatrix, shape (m, m)
            Current basis matrix.
        """

    @abstractmethod
    def solve(self, rhs: NDArray) -> tuple[NDArray, dict[str, Any]]:
        """Solve  B x = rhs.

        Parameters
        ----------
        rhs : NDArray, shape (m,)

        Returns
        -------
        x : NDArray, shape (m,)
            Solution vector.
        info : dict
            Backend-specific stats (e.g., residual, iterations).
        """

    @abstractmethod
    def solve_transpose(self, rhs: NDArray) -> tuple[NDArray, dict[str, Any]]:
        """Solve  B^T x = rhs.

        Parameters
        ----------
        rhs : NDArray, shape (m,)

        Returns
        -------
        x : NDArray, shape (m,)
            Solution vector.
        info : dict
            Backend-specific stats.
        """
