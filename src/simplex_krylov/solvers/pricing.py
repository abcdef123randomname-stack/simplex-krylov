"""Pricing: compute reduced costs and select entering variable."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy import sparse


def compute_reduced_costs(
    c_N: NDArray,
    A_N: sparse.spmatrix,
    y: NDArray,
) -> NDArray:
    """Compute reduced costs for non-basic variables.

    reduced_cost_N = c_N - A_N^T y

    Parameters
    ----------
    c_N : NDArray, shape (|N|,)
        Objective coefficients for non-basic variables.
    A_N : sparse matrix, shape (m, |N|)
        Columns of A corresponding to non-basic variables.
    y : NDArray, shape (m,)
        Dual multipliers (simplex multipliers).

    Returns
    -------
    NDArray, shape (|N|,)
        Reduced costs.
    """
    return c_N - A_N.T @ y


def dantzig_pricing(reduced_costs: NDArray) -> tuple[int, float]:
    """Dantzig's rule: choose the non-basic variable with the most negative reduced cost.

    Parameters
    ----------
    reduced_costs : NDArray, shape (|N|,)

    Returns
    -------
    idx : int
        Index into the non-basic set of the entering variable.
    min_rc : float
        The most negative reduced cost value.
    """
    idx = int(np.argmin(reduced_costs))
    return idx, float(reduced_costs[idx])
