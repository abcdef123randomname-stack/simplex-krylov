"""Comparative tests: iterative GMRES backend vs direct LU backend."""

from __future__ import annotations

import numpy as np

from simplex_krylov.config import IterativeSolverConfig, SolverConfig
from simplex_krylov.linsolve import DirectLUSolver, IterativeSolver
from simplex_krylov.preprocess import to_standard_form
from simplex_krylov.solvers import primal_revised_simplex
from simplex_krylov.types import LP_LEQ, SolveStatus


class TestIterativeVsDirect:
    """Compare iterative and direct backends on the same problems."""

    def _solve_both(
        self,
        lp_leq: LP_LEQ,
        iter_config: IterativeSolverConfig | None = None,
    ):
        """Helper: solve with both backends, return (direct_result, iterative_result)."""
        lp_std = to_standard_form(lp_leq)
        solver_config = SolverConfig(log=False, collect_logs=True)

        direct = DirectLUSolver()
        iterative = IterativeSolver(iter_config or IterativeSolverConfig())

        res_d = primal_revised_simplex(lp_std, direct, solver_config)
        res_i = primal_revised_simplex(lp_std, iterative, solver_config)

        return res_d, res_i

    def test_tiny_lp_same_objective(self, tiny_lp: LP_LEQ) -> None:
        """Both backends should find the same optimal objective on tiny LP."""
        res_d, res_i = self._solve_both(tiny_lp)

        assert res_d.status == SolveStatus.OPTIMAL
        assert res_i.status == SolveStatus.OPTIMAL
        assert res_d.objective is not None
        assert res_i.objective is not None
        assert abs(res_d.objective - res_i.objective) < 1e-6, (
            f"Objectives differ: direct={res_d.objective}, iterative={res_i.objective}"
        )

    def test_tiny_lp_same_solution(self, tiny_lp: LP_LEQ) -> None:
        """Both backends should find the same optimal solution on tiny LP."""
        res_d, res_i = self._solve_both(tiny_lp)

        assert res_d.x is not None
        assert res_i.x is not None
        np.testing.assert_allclose(res_d.x, res_i.x, atol=1e-5)

    def test_simple_lp_same_objective(self, simple_lp: LP_LEQ) -> None:
        """Both backends should agree on the simple LP objective."""
        res_d, res_i = self._solve_both(simple_lp)

        assert res_d.status == SolveStatus.OPTIMAL
        assert res_i.status == SolveStatus.OPTIMAL
        assert res_d.objective is not None
        assert res_i.objective is not None
        assert abs(res_d.objective - res_i.objective) < 1e-6

    def test_unbounded_detected_by_both(self, unbounded_lp: LP_LEQ) -> None:
        """Both backends should detect unboundedness."""
        res_d, res_i = self._solve_both(unbounded_lp)

        assert res_d.status == SolveStatus.UNBOUNDED
        assert res_i.status == SolveStatus.UNBOUNDED

    def test_iterative_logs_contain_gmres_info(self, tiny_lp: LP_LEQ) -> None:
        """Iterative backend logs should include GMRES iteration stats."""
        lp_std = to_standard_form(tiny_lp)
        config = SolverConfig(log=False, collect_logs=True)
        backend = IterativeSolver(IterativeSolverConfig())

        result = primal_revised_simplex(lp_std, backend, config)

        assert result.status == SolveStatus.OPTIMAL
        assert len(result.log_records) > 0

        # At least some records should have iterative solve info
        has_xb_info = any(r.solve_xb_info is not None for r in result.log_records)
        has_y_info = any(r.solve_y_info is not None for r in result.log_records)
        assert has_xb_info, "Expected GMRES info for x_B solves"
        assert has_y_info, "Expected GMRES info for y solves"

    def test_iterative_without_ilu(self, tiny_lp: LP_LEQ) -> None:
        """Iterative backend without ILU should still work on small problems."""
        iter_cfg = IterativeSolverConfig(use_ilu=False)
        res_d, res_i = self._solve_both(tiny_lp, iter_config=iter_cfg)

        assert res_d.status == SolveStatus.OPTIMAL
        assert res_i.status == SolveStatus.OPTIMAL
        assert abs(res_d.objective - res_i.objective) < 1e-6
