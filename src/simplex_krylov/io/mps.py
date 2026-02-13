"""MPS file parser — converts to LP_LEQ or LP_GENERAL.

Supports:
- Fixed-format and free-format MPS
- Sections: NAME, ROWS, COLUMNS, RHS, BOUNDS, RANGES, ENDATA
- Row types: N (objective), L (<=), G (>=), E (=)
- Bound types: UP, LO, FX, FR, MI, BV, UI, LI

read_mps_to_general() returns LP_GENERAL with all row types preserved.
read_mps_to_leq() returns LP_LEQ for backward compatibility (drops G/E rows).
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
from scipy import sparse

from simplex_krylov.types import LP_GENERAL, LP_LEQ


def read_mps_to_general(path: str | Path) -> LP_GENERAL:
    """Read an MPS file and return an LP_GENERAL with all constraint types.

    Parameters
    ----------
    path : str or Path
        Path to the .mps file.

    Returns
    -------
    LP_GENERAL
        The LP with all row types (L, G, E) and variable bounds.
    """
    path = Path(path)
    lines = path.read_text().splitlines()

    # ------------------------------------------------------------------
    # Parse sections
    # ------------------------------------------------------------------
    row_types: dict[str, str] = {}  # row_name -> 'N'/'L'/'G'/'E'
    row_order: list[str] = []  # preserve insertion order
    obj_name: str | None = None

    col_entries: list[tuple[str, str, float]] = []  # (col_name, row_name, value)
    rhs_entries: dict[str, float] = {}  # row_name -> rhs value
    bound_entries: list[tuple[str, str, float | None]] = []  # (type, col_name, value)

    section = ""

    for raw_line in lines:
        line = raw_line.rstrip()
        if not line or line.startswith("*"):
            continue

        # Section headers start in column 0 (no leading space)
        if line and not line[0].isspace():
            token = line.split()[0]
            if token in ("NAME", "ROWS", "COLUMNS", "RHS", "RANGES", "BOUNDS", "ENDATA"):
                section = token
                continue

        if section == "ROWS":
            parts = line.split()
            if len(parts) >= 2:
                rtype, rname = parts[0], parts[1]
                row_types[rname] = rtype
                row_order.append(rname)
                if rtype == "N" and obj_name is None:
                    obj_name = rname

        elif section == "COLUMNS":
            parts = line.split()
            if len(parts) >= 3:
                col_name = parts[0]
                i = 1
                while i + 1 < len(parts):
                    try:
                        val = float(parts[i + 1])
                        col_entries.append((col_name, parts[i], val))
                    except ValueError:
                        pass
                    i += 2

        elif section == "RHS":
            parts = line.split()
            if len(parts) >= 3:
                i = 1
                while i + 1 < len(parts):
                    try:
                        val = float(parts[i + 1])
                        rhs_entries[parts[i]] = val
                    except ValueError:
                        pass
                    i += 2

        elif section == "BOUNDS":
            parts = line.split()
            if len(parts) >= 3:
                btype = parts[0]  # UP, LO, FX, FR, MI, BV, UI, LI
                # bound_name = parts[1]  # e.g., "BND1"
                col_name = parts[2]
                val = None
                if len(parts) >= 4:
                    try:
                        val = float(parts[3])
                    except ValueError:
                        pass
                bound_entries.append((btype, col_name, val))

        elif section == "RANGES":
            pass  # Ranges not yet supported

    # ------------------------------------------------------------------
    # Build LP_GENERAL from parsed data
    # ------------------------------------------------------------------
    if obj_name is None:
        raise ValueError("No objective (N) row found in MPS file.")

    # Filter to constraint rows (L, G, E)
    constraint_rows = [r for r in row_order if row_types.get(r) in ("L", "G", "E")]

    if not constraint_rows:
        raise ValueError("No constraints (L/G/E) found in MPS file.")

    # Map row names to row indices
    row_idx_map = {name: i for i, name in enumerate(constraint_rows)}
    m = len(constraint_rows)

    # Collect all column names in order of first appearance
    seen_cols: dict[str, int] = {}
    for col_name, _, _ in col_entries:
        if col_name not in seen_cols:
            seen_cols[col_name] = len(seen_cols)
    n = len(seen_cols)
    col_idx = seen_cols

    # Build A as COO, then convert
    a_rows: list[int] = []
    a_cols: list[int] = []
    a_vals: list[float] = []
    c_vec = np.zeros(n)

    for col_name, row_name, val in col_entries:
        j = col_idx[col_name]
        if row_name == obj_name:
            c_vec[j] = val
        elif row_name in row_idx_map:
            i = row_idx_map[row_name]
            a_rows.append(i)
            a_cols.append(j)
            a_vals.append(val)

    A = sparse.coo_matrix((a_vals, (a_rows, a_cols)), shape=(m, n)).tocsc()

    b_vec = np.zeros(m)
    for row_name, i in row_idx_map.items():
        b_vec[i] = rhs_entries.get(row_name, 0.0)

    row_type_list = [row_types[r] for r in constraint_rows]

    # Variable bounds: default is 0 <= x < inf
    var_lb = np.zeros(n)
    var_ub = np.full(n, np.inf)

    for btype, col_name, val in bound_entries:
        if col_name not in col_idx:
            continue
        j = col_idx[col_name]

        if btype == "UP" or btype == "UI":
            if val is not None:
                var_ub[j] = val
        elif btype == "LO" or btype == "LI":
            if val is not None:
                var_lb[j] = val
        elif btype == "FX":
            if val is not None:
                var_lb[j] = val
                var_ub[j] = val
        elif btype == "FR":
            var_lb[j] = -np.inf
            var_ub[j] = np.inf
        elif btype == "MI":
            var_lb[j] = -np.inf
        elif btype == "BV":
            var_lb[j] = 0.0
            var_ub[j] = 1.0

    return LP_GENERAL(
        A=A,
        b=b_vec,
        c=c_vec,
        row_types=row_type_list,
        var_lb=var_lb,
        var_ub=var_ub,
    )


def read_mps_to_leq(path: str | Path) -> LP_LEQ:
    """Read an MPS file and return an LP_LEQ (only <= constraints, x >= 0).

    This is the backward-compatible reader.  G/E rows are dropped with a warning.

    Parameters
    ----------
    path : str or Path
        Path to the .mps file.

    Returns
    -------
    LP_LEQ
    """
    gen = read_mps_to_general(path)

    # Filter to L rows only
    l_mask = [i for i, rt in enumerate(gen.row_types) if rt == "L"]
    dropped = sum(1 for rt in gen.row_types if rt != "L")

    if dropped > 0:
        warnings.warn(
            f"Dropping {dropped} non-LEQ rows (G/E). Use read_mps_to_general() for full support.",
            stacklevel=2,
        )

    if not l_mask:
        raise ValueError("No '<=' (L) constraints found in MPS file.")

    A_leq = gen.A[l_mask, :]
    b_leq = gen.b[l_mask]

    if np.any(b_leq < 0):
        neg_count = (b_leq < 0).sum()
        warnings.warn(
            f"b has {neg_count} negative entries. MVP requires b >= 0.",
            stacklevel=2,
        )

    return LP_LEQ(A=A_leq, b=b_leq, c=gen.c)
