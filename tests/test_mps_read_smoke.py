"""Smoke tests for the MPS parser.

Since we don't bundle MPS files, these tests create small in-memory MPS content
and write to temporary files.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from simplex_krylov.io.mps import read_mps_to_leq


# A minimal MPS for:  min -x1 - x2  s.t.  x1 + x2 <= 4,  x1, x2 >= 0
TINY_MPS = """\
NAME          TINY
ROWS
 N  OBJ
 L  C1
COLUMNS
    X1        OBJ           -1.0   C1            1.0
    X2        OBJ           -1.0   C1            1.0
RHS
    RHS1      C1            4.0
BOUNDS
ENDATA
"""

# MPS with two constraints
TWO_CONSTRAINT_MPS = """\
NAME          TC
ROWS
 N  OBJ
 L  R1
 L  R2
COLUMNS
    X1        OBJ           -1.0   R1            1.0
    X1        R2             1.0
    X2        OBJ           -2.0   R1            1.0
    X2        R2             3.0
RHS
    RHS1      R1            4.0    R2            6.0
BOUNDS
ENDATA
"""


class TestMPSParser:
    def test_tiny_mps_dimensions(self, tmp_path: Path) -> None:
        """Parse a tiny MPS and check dimensions."""
        mps_file = tmp_path / "tiny.mps"
        mps_file.write_text(TINY_MPS)

        lp = read_mps_to_leq(mps_file)
        assert lp.A.shape == (1, 2)
        assert lp.b.shape == (1,)
        assert lp.c.shape == (2,)

    def test_tiny_mps_values(self, tmp_path: Path) -> None:
        """Check actual values from tiny MPS."""
        mps_file = tmp_path / "tiny.mps"
        mps_file.write_text(TINY_MPS)

        lp = read_mps_to_leq(mps_file)
        np.testing.assert_array_almost_equal(lp.A.toarray(), [[1.0, 1.0]])
        np.testing.assert_array_almost_equal(lp.b, [4.0])
        np.testing.assert_array_almost_equal(lp.c, [-1.0, -1.0])

    def test_two_constraint_mps(self, tmp_path: Path) -> None:
        """Parse an MPS with two constraints."""
        mps_file = tmp_path / "tc.mps"
        mps_file.write_text(TWO_CONSTRAINT_MPS)

        lp = read_mps_to_leq(mps_file)
        assert lp.A.shape == (2, 2)
        np.testing.assert_array_almost_equal(lp.b, [4.0, 6.0])
        np.testing.assert_array_almost_equal(lp.c, [-1.0, -2.0])

        # Check A matrix
        A_expected = np.array([[1.0, 1.0], [1.0, 3.0]])
        np.testing.assert_array_almost_equal(lp.A.toarray(), A_expected)

    def test_no_objective_raises(self, tmp_path: Path) -> None:
        """MPS with no N row should raise."""
        bad_mps = "NAME X\nROWS\n L R1\nCOLUMNS\nRHS\nENDATA\n"
        mps_file = tmp_path / "bad.mps"
        mps_file.write_text(bad_mps)

        with pytest.raises(ValueError, match="No objective"):
            read_mps_to_leq(mps_file)

    def test_no_leq_rows_raises(self, tmp_path: Path) -> None:
        """MPS with only an N row and no L rows should raise."""
        bad_mps = "NAME X\nROWS\n N OBJ\nCOLUMNS\n    X1  OBJ  1.0\nRHS\nENDATA\n"
        mps_file = tmp_path / "noleq.mps"
        mps_file.write_text(bad_mps)

        with pytest.raises(ValueError, match="No constraints"):
            read_mps_to_leq(mps_file)
