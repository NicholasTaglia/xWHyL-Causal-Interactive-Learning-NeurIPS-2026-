from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
BASELINES_DIR = REPO_ROOT / "baselines"
if str(BASELINES_DIR) not in sys.path:
    sys.path.insert(0, str(BASELINES_DIR))

from wrappers import LGESBaseline  # noqa: E402


def test_lges_drops_constant_columns() -> None:
    data = pd.DataFrame(
        {
            "constant": [3.0, 3.0, 3.0, 3.0],
            "varying": [0.0, 1.0, 2.0, 3.0],
        }
    )
    baseline = LGESBaseline()

    X, keep_indices, n_full = baseline._prepare_lges_data(data)

    # Only the varying column should remain
    assert X.shape[1] == 1
    assert n_full == 2
    np.testing.assert_array_equal(keep_indices, [1])
    np.testing.assert_allclose(X[:, 0], data["varying"].to_numpy())


def test_lges_keeps_all_when_no_constant() -> None:
    data = pd.DataFrame(
        {
            "a": [0.0, 1.0, 2.0, 3.0],
            "b": [3.0, 2.0, 1.0, 0.0],
        }
    )
    baseline = LGESBaseline()

    X, keep_indices, n_full = baseline._prepare_lges_data(data)

    assert X.shape[1] == 2
    assert n_full == 2
    np.testing.assert_array_equal(keep_indices, [0, 1])


def test_lges_adjacency_expanded_correctly() -> None:
    """Fit on data with constant columns; output adjacency has full size."""
    from wrappers import _drop_constant_columns, _expand_adjacency

    n_full = 4
    # Suppose columns 1 and 3 are kept, 0 and 2 are dropped
    keep_indices = np.array([1, 3])
    adj_reduced = np.array([[0, 1], [0, 0]])  # edge 1->3 in original space

    adj_full = _expand_adjacency(adj_reduced, keep_indices, n_full)

    assert adj_full.shape == (4, 4)
    assert adj_full[1, 3] == 1
    assert adj_full.sum() == 1  # only that one edge


def test_lges_rank_deficiency_fallback() -> None:
    """When remaining columns are collinear, _build_score falls back to 'raw'."""
    import io
    import sys

    # Column c is exactly 2*a, so the data is rank-deficient after drop
    data = pd.DataFrame(
        {
            "a": [1.0, 2.0, 3.0, 4.0],
            "b": [4.0, 3.0, 2.0, 1.0],
            "c": [2.0, 4.0, 6.0, 8.0],  # perfectly collinear with a
        }
    )
    baseline = LGESBaseline()
    X, _, _ = baseline._prepare_lges_data(data)

    # Capture stdout to verify fallback message
    captured = io.StringIO()
    sys.stdout = captured
    score = baseline._build_score(X)
    sys.stdout = sys.__stdout__

    assert "falling back to method='raw'" in captured.getvalue()
    assert score.method == "raw"


def test_lges_no_fallback_full_rank() -> None:
    """Full-rank data stays with scatter method."""
    data = pd.DataFrame(
        {
            "a": [1.0, 2.0, 3.0, 4.0],
            "b": [4.0, 3.0, 2.0, 1.0],
            "c": [1.0, 0.0, 1.0, 0.0],
        }
    )
    baseline = LGESBaseline()
    X, _, _ = baseline._prepare_lges_data(data)
    score = baseline._build_score(X)
    assert score.method == "scatter"


if __name__ == "__main__":
    test_lges_drops_constant_columns()
    test_lges_keeps_all_when_no_constant()
    test_lges_adjacency_expanded_correctly()
    test_lges_rank_deficiency_fallback()
    test_lges_no_fallback_full_rank()
    print("LGES constant-column drop tests passed.")
