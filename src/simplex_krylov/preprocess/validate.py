"""Validation for LP inputs."""

from __future__ import annotations

import numpy as np

from simplex_krylov.types import LP_LEQ


def validate_lp_leq(lp: LP_LEQ) -> None:
    """Validate an LP_LEQ instance.

    Checks:
    - A is 2-D with shape (m, n)
    - b has shape (m,)
    - c has shape (n,)
    - b >= 0  (MVP restriction)

    Raises
    ------
    ValueError
        If any check fails.
    """
    m, n = lp.A.shape

    if lp.b.ndim != 1 or lp.b.shape[0] != m:
        raise ValueError(f"b has shape {lp.b.shape}, expected ({m},)")

    if lp.c.ndim != 1 or lp.c.shape[0] != n:
        raise ValueError(f"c has shape {lp.c.shape}, expected ({n},)")

    if np.any(lp.b < 0):
        raise ValueError("MVP requires b >= 0.  Found negative entries in b.")
