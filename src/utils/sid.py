"""Structural Intervention Distance (SID) between two DAG adjacency matrices.

Reference
---------
Peters, J. and Bühlmann, P. "Structural Intervention Distance (SID) for
Evaluating Causal Graphs." Neural Computation 27(3): 771-799, 2015.
https://arxiv.org/abs/1306.1043

Backends
--------
1. **gadjid** (preferred): pure-Rust implementation exposed to Python via
   ``pip install gadjid``. Henckel, Würtzen, Weichwald (UAI 2024)
   prove that ``parent_aid`` coincides with the SID on DAG inputs, and
   the package's own test suite cross-validates against the R reference
   implementation. Orders of magnitude faster than the R package
   (256-node sparse graph in tens of ms vs. ~60s).

2. **cdt** (fallback): wraps the original R ``SID`` package via subprocess.
   Slow on graphs with more than a few hundred nodes; requires R + the
   ``SID`` R package to be installed alongside ``causal-discovery-toolbox``.

The primary entry point ``sid(true_graph, learned_graph)`` tries gadjid
first, falls back to cdt with a warning, and raises a clear error if
neither is available.

Adjacency convention
--------------------
Both inputs must be ``numpy.ndarray`` with ``adj[i, j] == 1`` denoting the
directed edge ``i -> j`` (the convention used throughout this repo for
ground-truth and learned adjacencies). Both must be DAGs; SID is undefined
for graphs containing cycles or undirected edges. If the input contains
non-zero off-diagonal values that aren't 1, they are binarized.
"""

from __future__ import annotations

import warnings
from typing import Literal

import numpy as np


SIDBackend = Literal["gadjid", "cdt", "auto"]


def _validate_inputs(true_graph: np.ndarray, learned_graph: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Coerce inputs to int8 binary matrices and check basic shape invariants."""
    if not isinstance(true_graph, np.ndarray) or not isinstance(learned_graph, np.ndarray):
        raise TypeError("Both inputs to sid() must be numpy.ndarray.")
    if true_graph.shape != learned_graph.shape:
        raise ValueError(
            f"sid() requires same-shape inputs, got {true_graph.shape} and {learned_graph.shape}."
        )
    if true_graph.ndim != 2 or true_graph.shape[0] != true_graph.shape[1]:
        raise ValueError(
            f"sid() requires square 2D adjacency matrices, got shape {true_graph.shape}."
        )

    g_true = (np.asarray(true_graph) != 0).astype(np.int8)
    g_learned = (np.asarray(learned_graph) != 0).astype(np.int8)

    # Zero out the diagonal defensively; self-loops are meaningless for SID.
    np.fill_diagonal(g_true, 0)
    np.fill_diagonal(g_learned, 0)

    return g_true, g_learned


def _is_dag(adj: np.ndarray) -> bool:
    """Check that ``adj`` (binary, with no self-loops) encodes a DAG.

    Uses Kahn-style topological elimination: repeatedly remove nodes with
    no incoming edges. If we ever run out of removable nodes before all
    nodes have been removed, there's a cycle.
    """
    a = adj.copy()
    n = a.shape[0]
    indeg = a.sum(axis=0)
    removed = np.zeros(n, dtype=bool)
    while True:
        roots = np.where((indeg == 0) & ~removed)[0]
        if roots.size == 0:
            return bool(removed.all())
        for r in roots:
            indeg = indeg - a[r, :]
            removed[r] = True
            a[r, :] = 0


def _break_cycles(adj: np.ndarray) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Return a DAG obtained by removing edges from a cyclic adjacency.

    Strategy
    --------
    Kahn-style topological peel: nodes with zero in-degree are emitted in
    discovery order. When the queue empties but nodes remain, those nodes
    form one or more cycles. We resolve them deterministically: pick the
    remaining node with the highest in-degree (a tie broken by the lowest
    index) and drop one of its incoming edges — specifically, the one
    coming from the remaining node with the highest out-degree (ties
    broken by lowest index). Repeat until everything peels off.

    The procedure is deterministic, depends only on the integer adjacency
    matrix, and is independent of any edge labelling or traversal order
    beyond NumPy's stable argmax. Each iteration removes exactly one edge,
    so it terminates in at most ``adj.sum()`` steps.

    Returns
    -------
    dag : np.ndarray
        Acyclic binary adjacency, same shape and dtype as the input.
    removed : list of (int, int)
        Edges ``(i, j)`` that were dropped, in removal order.
    """
    a = adj.copy()
    n = a.shape[0]
    removed_edges: list[tuple[int, int]] = []
    alive = np.ones(n, dtype=bool)

    while True:
        survivors = np.where(alive)[0]
        if survivors.size == 0:
            break

        sub = a[survivors][:, survivors]
        indeg = sub.sum(axis=0)
        roots_local = np.where(indeg == 0)[0]

        if roots_local.size == 0:
            # Cyclic remainder: pick the highest-in-degree node among the
            # surviving nodes and drop its strongest incoming edge.
            in_deg = sub.sum(axis=0)
            # numpy.argmax returns the first occurrence on ties, giving us
            # "lowest index" tie-breaking deterministically.
            tgt_local = int(np.argmax(in_deg))
            tgt = int(survivors[tgt_local])

            # Among parents of `tgt` in the survivor sub-graph, pick the
            # one with the highest out-degree (ties: lowest index).
            parent_locals = np.where(sub[:, tgt_local] != 0)[0]
            out_deg = sub.sum(axis=1)
            parent_out = out_deg[parent_locals]
            best = int(np.argmax(parent_out))
            src = int(survivors[parent_locals[best]])

            a[src, tgt] = 0
            removed_edges.append((src, tgt))
            continue

        # Peel all current roots out of the alive set. The `alive` mask
        # alone excludes them from future `sub` computations; we must NOT
        # zero their rows in `a`, since `a` is what we return.
        for local_idx in roots_local:
            alive[int(survivors[local_idx])] = False

    return a, removed_edges


def _sid_via_gadjid(g_true: np.ndarray, g_learned: np.ndarray) -> int:
    """Backend: gadjid.sid. Returns the integer mistake count.

    gadjid.sid returns a tuple ``(normalised_distance, mistake_count)``;
    we return the mistake_count, matching what the R SID package returns.
    """
    import gadjid

    # gadjid requires int8 explicitly (per its README).
    g_true_i8 = g_true.astype(np.int8, copy=False)
    g_learned_i8 = g_learned.astype(np.int8, copy=False)
    _, mistake_count = gadjid.sid(
        g_true_i8, g_learned_i8, edge_direction="from row to column"
    )
    return int(mistake_count)


def _sid_via_cdt(g_true: np.ndarray, g_learned: np.ndarray) -> int:
    """Backend: cdt.metrics.SID (R wrapper). Returns the integer SID."""
    from cdt.metrics import SID as _cdt_sid

    result = _cdt_sid(g_true, g_learned)
    # cdt returns either an int (older versions) or a (lower, upper) tuple
    # for CPDAG inputs. Coerce defensively.
    if isinstance(result, tuple):
        # For DAG inputs, the lower and upper bounds coincide.
        return int(result[0])
    return int(result)


def sid(
    true_graph: np.ndarray,
    learned_graph: np.ndarray,
    *,
    backend: SIDBackend = "auto",
    repair_cycles: bool = False,
) -> int:
    """Compute the Structural Intervention Distance between two DAGs.

    Parameters
    ----------
    true_graph : np.ndarray
        Binary adjacency matrix of the ground-truth DAG; ``true_graph[i, j] == 1``
        denotes the directed edge ``i -> j``.
    learned_graph : np.ndarray
        Binary adjacency matrix of the learned/estimated DAG, same convention.
    backend : {"auto", "gadjid", "cdt"}
        Which backend to use. ``"auto"`` (default) tries ``gadjid`` first
        and falls back to ``cdt`` if it isn't installed. ``"gadjid"`` and
        ``"cdt"`` force a specific backend and raise ``ImportError`` if it's
        unavailable.
    repair_cycles : bool, default False
        If True and ``learned_graph`` contains a cycle, edges are removed
        deterministically until the graph is acyclic, then SID is computed
        on the repaired DAG. A warning naming the dropped edges is emitted
        so the repair surfaces in logs. The ground-truth graph is never
        repaired: a cyclic ``true_graph`` always raises, since that
        indicates a problem with the data pipeline rather than a learner
        mistake. Default ``False`` preserves the strict behavior, which is
        the right setting for unit tests and sanity checks.

    Returns
    -------
    int
        The structural intervention distance: the number of intervention
        statements that the learned DAG gets wrong relative to the ground
        truth. Lower is better; zero means the two DAGs imply the same
        do-calculus interventions for every variable pair.

    Raises
    ------
    ValueError
        If either input is not a square 2D adjacency matrix, the two
        shapes don't match, ``true_graph`` contains a cycle, or
        ``learned_graph`` contains a cycle and ``repair_cycles`` is False.
    ImportError
        If a specific backend is requested but not installed, or if
        ``backend="auto"`` and neither backend is available.

    Notes
    -----
    SID is **not symmetric** in its arguments: it asks how many causal
    statements derived from ``learned_graph`` would be incorrect when
    evaluated against ``true_graph``. Always pass ground truth first.
    """
    g_true, g_learned = _validate_inputs(true_graph.copy(), learned_graph.copy())

    if not _is_dag(g_true):
        raise ValueError("sid(): true_graph contains a cycle; SID is defined only for DAGs.")
    if not _is_dag(g_learned):
        if not repair_cycles:
            raise ValueError(
                "sid(): learned_graph contains a cycle; SID is defined only for "
                "DAGs. Pass repair_cycles=True to drop edges deterministically "
                "and compute SID on the repaired DAG."
            )
        g_learned, dropped = _break_cycles(g_learned)
        warnings.warn(
            f"sid(): learned_graph was cyclic; dropped {len(dropped)} edge(s) to "
            f"obtain a DAG: {dropped}. SID computed on the repaired graph.",
            stacklevel=2,
        )

    if backend == "gadjid":
        return _sid_via_gadjid(g_true, g_learned)
    if backend == "cdt":
        return _sid_via_cdt(g_true, g_learned)
    if backend != "auto":
        raise ValueError(f"Unknown SID backend {backend!r}; expected 'auto', 'gadjid', or 'cdt'.")

    # backend == "auto": prefer gadjid, fall back to cdt.
    try:
        return _sid_via_gadjid(g_true, g_learned)
    except ImportError:
        pass

    try:
        warnings.warn(
            "gadjid is not installed; falling back to the cdt SID backend "
            "(R-based, slower). Install gadjid via `pip install gadjid` for "
            "a faster, pure-Python computation.",
            stacklevel=2,
        )
        return _sid_via_cdt(g_true, g_learned)
    except ImportError as exc:
        raise ImportError(
            "No SID backend is available. Install one of:\n"
            "  pip install gadjid          (preferred; pure Rust/Python)\n"
            "  pip install cdt             (requires R + the SID R package)"
        ) from exc