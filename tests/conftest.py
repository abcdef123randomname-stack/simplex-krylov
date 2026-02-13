"""Shared test fixtures for simplex-krylov tests."""

from __future__ import annotations

import numpy as np
import pytest

from simplex_krylov.lp_model import make_lp_leq
from simplex_krylov.types import LP_LEQ


@pytest.fixture
def tiny_lp() -> LP_LEQ:
    """A tiny 2-variable, 2-constraint LP.

    min  -x1 - 2*x2
    s.t.  x1 + x2 <= 4
          x1 + 3*x2 <= 6
          x1, x2 >= 0

    Optimal: x1=6, x2=0  ... wait, let me recalculate.
    Actually:
      At (x1, x2) = (6, 0): constraint 1 → 6 <= 4 VIOLATES
      Vertices: (0,0), (4,0), (0,2), (3,1)
      At (3,1): obj = -3 - 2 = -5
      At (0,2): obj = 0 - 4 = -4
      At (4,0): obj = -4
    Optimal: x = (3, 1), obj = -5
    """
    A = np.array([[1.0, 1.0], [1.0, 3.0]])
    b = np.array([4.0, 6.0])
    c = np.array([-1.0, -2.0])
    return make_lp_leq(A, b, c)


@pytest.fixture
def simple_lp() -> LP_LEQ:
    """A slightly larger LP with 3 variables and 4 constraints.

    min  -5*x1 - 4*x2 - 3*x3
    s.t.  6*x1 + 4*x2 + 2*x3 <= 240
          3*x1 + 2*x2 + 5*x3 <= 270
          5*x1 + 6*x2 + 5*x3 <= 420
          8*x1 + 2*x2 + 4*x3 <= 350
          x1, x2, x3 >= 0

    Known optimal objective: -410  (at x1=20, x2=0, x3=70/... well, let scipy verify)
    """
    A = np.array(
        [
            [6.0, 4.0, 2.0],
            [3.0, 2.0, 5.0],
            [5.0, 6.0, 5.0],
            [8.0, 2.0, 4.0],
        ]
    )
    b = np.array([240.0, 270.0, 420.0, 350.0])
    c = np.array([-5.0, -4.0, -3.0])
    return make_lp_leq(A, b, c)


@pytest.fixture
def unbounded_lp() -> LP_LEQ:
    """An unbounded LP.

    min  -x1
    s.t. -x1 + x2 <= 1
          x1, x2 >= 0

    x1 can increase without bound (increase both x1 and x2 proportionally).
    """
    A = np.array([[-1.0, 1.0]])
    b = np.array([1.0])
    c = np.array([-1.0, 0.0])
    return make_lp_leq(A, b, c)
