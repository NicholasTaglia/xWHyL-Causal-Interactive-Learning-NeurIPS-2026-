import numpy as np


def ground_truth_to_adjacency(
    ground_truth: dict,
    columns: list,
) -> np.ndarray:
    """Convert a ground-truth dict to a binary adjacency matrix.

    Parameters
    ----------
    ground_truth : dict
        Dict with key ``"edges"`` containing ``[[src, dst], ...]``.
    columns : list of str
        Ordered node names that define the row/column mapping.

    Returns
    -------
    np.ndarray
        Binary :math:`(d, d)` adjacency matrix.
    """
    idx = {name: i for i, name in enumerate(columns)}
    d = len(columns)
    A = np.zeros((d, d), dtype=int)
    for src, dst in ground_truth.get("edges", []):
        if src in idx and dst in idx:
            A[idx[src], idx[dst]] = 1
    return A