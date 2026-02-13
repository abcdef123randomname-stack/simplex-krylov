"""Convert LP_LEQ or LP_GENERAL to standard form LP_STD.

Supports:
- LP_LEQ: simple slack conversion (all <= constraints, x >= 0)
- LP_GENERAL: Big-M method for mixed constraint types (L, G, E) and variable bounds
"""

from __future__ import annotations

import numpy as np
from scipy import sparse

from simplex_krylov.preprocess.validate import validate_lp_leq
from simplex_krylov.types import LP_GENERAL, LP_LEQ, LP_STD


def to_standard_form(lp: LP_LEQ) -> LP_STD:
    """Convert an LP_LEQ to standard (equality) form with slacks.

    Given:
        min  c'x   s.t.  Ax <= b,  x >= 0,  b >= 0

    Produces:
        min  [c; 0]'[x; s]   s.t.  [A | I][x; s] = b,  [x; s] >= 0

    The initial feasible basis is the set of slack variable indices.
    """
    validate_lp_leq(lp)

    m, n = lp.A.shape

    A_csc = sparse.csc_matrix(lp.A)
    I_m = sparse.eye(m, format="csc")
    A_std = sparse.hstack([A_csc, I_m], format="csc")

    c_std = np.concatenate([lp.c, np.zeros(m)])
    initial_basis = np.arange(n, n + m)

    return LP_STD(
        A=A_std,
        b=lp.b.copy(),
        c=c_std,
        num_orig_vars=n,
        num_constraints=m,
        initial_basis=initial_basis,
        num_artificials=0,
    )


def to_standard_form_general(
    lp: LP_GENERAL,
    big_m: float = 1e6,
) -> LP_STD:
    """Convert an LP_GENERAL to standard form using the Big-M method.

    Handles:
    - L (<=) rows: add slack  s >= 0  (basic)
    - G (>=) rows: add surplus s >= 0 (nonbasic) + artificial a >= 0 (basic, cost +M)
    - E (=)  rows: add artificial a >= 0 (basic, cost +M)
    - Variable bounds: converted to explicit constraints
    - Negative b_i: flip row to ensure b >= 0 for initial feasibility

    The initial basis consists of slacks (for L rows) and artificials (for G/E rows).
    At optimality, all artificial variables should be zero (within tolerance)
    for the original problem to be feasible.

    Parameters
    ----------
    lp : LP_GENERAL
        Input LP with mixed constraint types.
    big_m : float
        Big-M penalty for artificial variables.

    Returns
    -------
    LP_STD
        Standard form LP with initial basis.
    """
    A_orig = sparse.csc_matrix(lp.A)
    b_orig = lp.b.copy()
    c_orig = lp.c.copy()
    row_types = list(lp.row_types)
    m_orig, n_orig = A_orig.shape

    # ------------------------------------------------------------------
    # Step 0: Handle variable bounds → convert to explicit constraints
    # ------------------------------------------------------------------
    bound_rows_A: list[sparse.spmatrix] = []
    bound_rows_b: list[float] = []
    bound_row_types: list[str] = []

    # Handle finite lower bounds != 0 by variable shifting:
    #   x_orig = x_shifted + lb  →  substitute everywhere
    # For simplicity in MVP, we add bound constraints instead:
    #   x_j >= lb  →  -x_j <= -lb  (L row)
    #   x_j <= ub  →   x_j <= ub   (L row)
    for j in range(n_orig):
        lb = lp.var_lb[j]
        ub = lp.var_ub[j]

        # Lower bound (skip default lb=0, handled by x >= 0)
        if np.isfinite(lb) and lb != 0.0:
            if lb > 0:
                # x_j >= lb  →  -x_j <= -lb
                row = sparse.lil_matrix((1, n_orig))
                row[0, j] = -1.0
                bound_rows_A.append(row.tocsc())
                bound_rows_b.append(-lb)
                bound_row_types.append("L")
            elif lb < 0:
                # x_j >= lb (negative) — for now, add as G row
                row = sparse.lil_matrix((1, n_orig))
                row[0, j] = 1.0
                bound_rows_A.append(row.tocsc())
                bound_rows_b.append(lb)
                bound_row_types.append("G")

        # Upper bound
        if np.isfinite(ub):
            row = sparse.lil_matrix((1, n_orig))
            row[0, j] = 1.0
            bound_rows_A.append(row.tocsc())
            bound_rows_b.append(ub)
            bound_row_types.append("L")

    # Append bound constraints to the system
    if bound_rows_A:
        A_bounds = sparse.vstack(bound_rows_A, format="csc")
        A_orig = sparse.vstack([A_orig, A_bounds], format="csc")
        b_orig = np.concatenate([b_orig, bound_rows_b])
        row_types.extend(bound_row_types)

    m, n = A_orig.shape  # updated dimensions
    assert n == n_orig

    # ------------------------------------------------------------------
    # Step 1: Ensure b >= 0 by flipping rows as needed
    # ------------------------------------------------------------------
    A_lil = A_orig.tolil()  # for efficient row modifications
    for i in range(m):
        if b_orig[i] < 0:
            # Flip the row: negate A row, negate b, swap L ↔ G (E stays E)
            A_lil[i, :] = -A_lil[i, :]
            b_orig[i] = -b_orig[i]
            if row_types[i] == "L":
                row_types[i] = "G"
            elif row_types[i] == "G":
                row_types[i] = "L"
            # E stays E

    A_csc = A_lil.tocsc()

    # ------------------------------------------------------------------
    # Step 2: Build standard-form columns
    # ------------------------------------------------------------------
    # Count how many of each type
    n_L = sum(1 for rt in row_types if rt == "L")
    n_G = sum(1 for rt in row_types if rt == "G")
    n_E = sum(1 for rt in row_types if rt == "E")

    # Additional columns needed:
    #   L rows: 1 slack each
    #   G rows: 1 surplus + 1 artificial each
    #   E rows: 1 artificial each
    n_slacks = n_L
    n_surpluses = n_G
    n_artificials = n_G + n_E
    n_total = n_orig + n_slacks + n_surpluses + n_artificials

    # Build the augmented matrix
    # Columns: [orig vars | slacks(L) | surpluses(G) | artificials(G,E)]

    # Slack/surplus/artificial column entries
    extra_rows: list[int] = []
    extra_cols: list[int] = []
    extra_vals: list[float] = []

    initial_basis = np.zeros(m, dtype=int)
    col_offset_slack = n_orig
    col_offset_surplus = n_orig + n_slacks
    col_offset_artificial = n_orig + n_slacks + n_surpluses

    slack_idx = 0
    surplus_idx = 0
    art_idx = 0

    for i in range(m):
        rt = row_types[i]
        if rt == "L":
            # Add slack: +1 in this row
            col = col_offset_slack + slack_idx
            extra_rows.append(i)
            extra_cols.append(col)
            extra_vals.append(1.0)
            initial_basis[i] = col  # slack is basic
            slack_idx += 1

        elif rt == "G":
            # Add surplus: -1 in this row (nonbasic at 0)
            col_s = col_offset_surplus + surplus_idx
            extra_rows.append(i)
            extra_cols.append(col_s)
            extra_vals.append(-1.0)
            surplus_idx += 1

            # Add artificial: +1 in this row (basic)
            col_a = col_offset_artificial + art_idx
            extra_rows.append(i)
            extra_cols.append(col_a)
            extra_vals.append(1.0)
            initial_basis[i] = col_a  # artificial is basic
            art_idx += 1

        elif rt == "E":
            # Add artificial: +1 in this row (basic)
            col_a = col_offset_artificial + art_idx
            extra_rows.append(i)
            extra_cols.append(col_a)
            extra_vals.append(1.0)
            initial_basis[i] = col_a  # artificial is basic
            art_idx += 1

    # Build the extra columns as a sparse matrix and hstack
    if extra_rows:
        extra_block = sparse.coo_matrix(
            (extra_vals, (extra_rows, extra_cols)),
            shape=(m, n_total),
        ).tocsc()
        # Combine: original columns + extra columns
        A_std = sparse.hstack(
            [A_csc, sparse.csc_matrix((m, n_total - n_orig))],
            format="csc",
        )
        # Add the extra entries
        A_std = A_std + extra_block
    else:
        A_std = A_csc

    # ------------------------------------------------------------------
    # Step 3: Build objective vector
    # ------------------------------------------------------------------
    c_std = np.zeros(n_total)
    c_std[:n_orig] = c_orig
    # Slacks and surpluses have zero cost
    # Artificials have cost +big_m
    c_std[col_offset_artificial : col_offset_artificial + n_artificials] = big_m

    return LP_STD(
        A=A_std.tocsc(),
        b=b_orig,
        c=c_std,
        num_orig_vars=n_orig,
        num_constraints=m,
        initial_basis=initial_basis,
        num_artificials=n_artificials,
    )
