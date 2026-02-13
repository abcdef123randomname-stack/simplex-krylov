"""Tests for LP standardization (slack variable conversion)."""

from __future__ import annotations

import numpy as np
import pytest

from simplex_krylov.lp_model import make_lp_leq
from simplex_krylov.preprocess import to_standard_form, validate_lp_leq
from simplex_krylov.types import LP_LEQ


class TestValidation:
    """Tests for validate_lp_leq."""

    def test_valid_lp(self, tiny_lp: LP_LEQ) -> None:
        """No exception for a valid LP."""
        validate_lp_leq(tiny_lp)

    def test_b_wrong_shape(self) -> None:
        lp = make_lp_leq(
            np.array([[1.0, 2.0]]),
            np.array([1.0, 2.0]),  # wrong: should be (1,)
            np.array([1.0, 1.0]),
        )
        with pytest.raises(ValueError, match="b has shape"):
            validate_lp_leq(lp)

    def test_c_wrong_shape(self) -> None:
        lp = make_lp_leq(
            np.array([[1.0, 2.0]]),
            np.array([1.0]),
            np.array([1.0]),  # wrong: should be (2,)
        )
        with pytest.raises(ValueError, match="c has shape"):
            validate_lp_leq(lp)

    def test_negative_b(self) -> None:
        lp = make_lp_leq(
            np.array([[1.0]]),
            np.array([-1.0]),
            np.array([1.0]),
        )
        with pytest.raises(ValueError, match="b >= 0"):
            validate_lp_leq(lp)


class TestStandardForm:
    """Tests for to_standard_form."""

    def test_dimensions(self, tiny_lp: LP_LEQ) -> None:
        """Check augmented matrix dimensions after slack conversion."""
        std = to_standard_form(tiny_lp)

        m, n = tiny_lp.A.shape
        assert std.A.shape == (m, n + m)
        assert std.c.shape == (n + m,)
        assert std.b.shape == (m,)
        assert std.num_orig_vars == n
        assert std.num_constraints == m

    def test_slack_columns_are_identity(self, tiny_lp: LP_LEQ) -> None:
        """The last m columns of the standard-form A should be an identity."""
        std = to_standard_form(tiny_lp)
        m = std.num_constraints
        n = std.num_orig_vars

        slack_block = std.A[:, n:].toarray()
        np.testing.assert_array_almost_equal(slack_block, np.eye(m))

    def test_objective_zeros_for_slacks(self, tiny_lp: LP_LEQ) -> None:
        """Slack variables should have zero cost."""
        std = to_standard_form(tiny_lp)
        n = std.num_orig_vars
        np.testing.assert_array_equal(std.c[n:], 0.0)

    def test_original_block_preserved(self, tiny_lp: LP_LEQ) -> None:
        """Original A block should be preserved in the standard form."""
        std = to_standard_form(tiny_lp)
        n = std.num_orig_vars

        orig_block = std.A[:, :n].toarray()
        np.testing.assert_array_almost_equal(orig_block, tiny_lp.A.toarray())

    def test_b_preserved(self, tiny_lp: LP_LEQ) -> None:
        """b should be unchanged."""
        std = to_standard_form(tiny_lp)
        np.testing.assert_array_almost_equal(std.b, tiny_lp.b)
