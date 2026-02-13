"""Sparse matrix utility functions."""

from __future__ import annotations

from scipy import sparse


def ensure_csc(M: sparse.spmatrix) -> sparse.csc_matrix:
    """Convert a sparse matrix to CSC format if it isn't already."""
    if isinstance(M, sparse.csc_matrix):
        return M
    return sparse.csc_matrix(M)


def density(M: sparse.spmatrix) -> float:
    """Return the density (fraction of non-zeros) of a sparse matrix."""
    return M.nnz / (M.shape[0] * M.shape[1]) if M.shape[0] * M.shape[1] > 0 else 0.0
