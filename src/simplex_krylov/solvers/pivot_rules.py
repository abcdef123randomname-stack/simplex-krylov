"""Pivot rules: ratio test for selecting the leaving variable."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def ratio_test(
    x_B: NDArray,
    d: NDArray,
    pivot_tol: float = 1e-8,
) -> tuple[int | None, float | None]:
    """Standard ratio test to find the leaving variable.

    Finds:  i = argmin_{r : d_r > pivot_tol}  x_B[r] / d[r]

    Parameters
    ----------
    x_B : NDArray, shape (m,)
        Current basic variable values.
    d : NDArray, shape (m,)
        Direction vector  d = B^{-1} a_j  for the entering column.
    pivot_tol : float
        Minimum value of d_r to be considered positive.

    Returns
    -------
    leaving_pos : int or None
        Position in the basis of the leaving variable, or None if unbounded.
    step : float or None
        Step length (min ratio), or None if unbounded.
    """
    eligible = d > pivot_tol

    if not np.any(eligible):
        # All components of d are <= 0 → unbounded
        return None, None

    ratios = np.full_like(x_B, np.inf)
    ratios[eligible] = x_B[eligible] / d[eligible]

    leaving_pos = int(np.argmin(ratios))
    step = float(ratios[leaving_pos])
    return leaving_pos, step
