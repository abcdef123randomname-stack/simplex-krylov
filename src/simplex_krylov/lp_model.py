"""LP model construction helpers."""

from __future__ import annotations

import numpy as np
from scipy import sparse

from simplex_krylov.types import LP_LEQ


def make_lp_leq(
    A: np.ndarray | sparse.spmatrix,
    b: np.ndarray,
    c: np.ndarray,
) -> LP_LEQ:
    """Construct an LP_LEQ, converting A to sparse if needed.

    Parameters
    ----------
    A : array-like or sparse matrix, shape (m, n)
    b : array-like, shape (m,)
    c : array-like, shape (n,)

    Returns
    -------
    LP_LEQ
    """
    if not sparse.issparse(A):
        A = sparse.csc_matrix(np.asarray(A, dtype=float))
    else:
        A = sparse.csc_matrix(A)

    b = np.asarray(b, dtype=float).ravel()
    c = np.asarray(c, dtype=float).ravel()

    return LP_LEQ(A=A, b=b, c=c)
