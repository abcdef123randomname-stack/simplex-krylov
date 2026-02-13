"""Tests for solving small LPs with the direct LU backend."""

from __future__ import annotations

import numpy as np

from simplex_krylov.config import SolverConfig
from simplex_krylov.linsolve import DirectLUSolver
from simplex_krylov.preprocess import to_standard_form
from simplex_krylov.solvers import primal_revised_simplex
from simplex_krylov.types import LP_LEQ, SolveStatus


class TestDirectSolverSmallLPs:
    """Solve small LPs with the direct LU backend and verify correctness."""

    def test_tiny_lp_optimal(self, tiny_lp: LP_LEQ) -> None:
        """Tiny LP should reach optimal.

        min  -x1 - 2*x2
        s.t.  x1 + x2 <= 4
              x1 + 3*x2 <= 6
        Optimal: x = (3, 1), obj = -5
        """
        lp_std = to_standard_form(tiny_lp)
        backend = DirectLUSolver()
        config = SolverConfig(log=False, collect_logs=True)

        result = primal_revised_simplex(lp_std, backend, config)

        assert result.status == SolveStatus.OPTIMAL
        assert result.objective is not None
        assert abs(result.objective - (-5.0)) < 1e-6
        assert result.x is not None
        np.testing.assert_allclose(result.x, [3.0, 1.0], atol=1e-6)

    def test_simple_lp_optimal(self, simple_lp: LP_LEQ) -> None:
        """Solve a 3-variable, 4-constraint LP and check feasibility."""
        lp_std = to_standard_form(simple_lp)
        backend = DirectLUSolver()
        config = SolverConfig(log=False, collect_logs=True)

        result = primal_revised_simplex(lp_std, backend, config)

        assert result.status == SolveStatus.OPTIMAL
        assert result.x is not None
        assert result.objective is not None

        # Verify feasibility: A_orig @ x <= b
        Ax = simple_lp.A @ result.x
        assert np.all(Ax <= simple_lp.b + 1e-6), (
            f"Feasibility violated: Ax = {Ax}, b = {simple_lp.b}"
        )

        # Verify non-negativity
        assert np.all(result.x >= -1e-8), f"Negativity: x = {result.x}"

        # Cross-check objective
        expected_obj = float(simple_lp.c @ result.x)
        assert abs(result.objective - expected_obj) < 1e-6

    def test_unbounded_detection(self, unbounded_lp: LP_LEQ) -> None:
        """Unbounded LP should be detected."""
        lp_std = to_standard_form(unbounded_lp)
        backend = DirectLUSolver()
        config = SolverConfig(log=False)

        result = primal_revised_simplex(lp_std, backend, config)

        assert result.status == SolveStatus.UNBOUNDED

    def test_log_records_collected(self, tiny_lp: LP_LEQ) -> None:
        """Verify that log records are collected when requested."""
        lp_std = to_standard_form(tiny_lp)
        backend = DirectLUSolver()
        config = SolverConfig(collect_logs=True)

        result = primal_revised_simplex(lp_std, backend, config)

        assert len(result.log_records) > 0
        # Last record should be the optimal declaration
        last = result.log_records[-1]
        assert last.objective is not None
        assert last.basis_residual is not None
        assert last.basis_residual < 1e-10

    def test_trivial_zero_objective(self) -> None:
        """A problem where the initial basis is already optimal.

        min  0*x1
        s.t. x1 <= 1
             x1 >= 0

        Slacks give x1=0, s1=1, obj=0.  Since c = [0], reduced cost = 0 >= -tol.
        """
        from simplex_krylov.lp_model import make_lp_leq

        lp = make_lp_leq(
            np.array([[1.0]]),
            np.array([1.0]),
            np.array([0.0]),
        )
        lp_std = to_standard_form(lp)
        backend = DirectLUSolver()
        result = primal_revised_simplex(lp_std, backend)

        assert result.status == SolveStatus.OPTIMAL
        assert result.objective is not None
        assert abs(result.objective) < 1e-10
