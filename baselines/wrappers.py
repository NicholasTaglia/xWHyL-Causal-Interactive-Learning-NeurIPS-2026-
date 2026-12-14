"""Built-in baseline wrappers around third-party causal-discovery packages.

Each wrapper imports its dependency *inside* ``fit`` so that listing
the registry, importing this module, and running an unrelated baseline
do not require every package to be installed.

APIs assumed (verified against current upstream READMEs at the time of
writing; if something breaks after a dependency update, the wrapper bodies
are the only code that needs to change):

* ``causal-learn``: ``causallearn.search.ConstraintBased.PC.pc`` returns a
  ``CausalGraph`` with ``cg.G.graph`` an ``n x n`` array using the encoding
  ``graph[j, i] == 1, graph[i, j] == -1`` for ``i -> j``.
  ``BackgroundKnowledge`` is built from ``GraphNode`` objects and supports
  ``add_required_by_node`` / ``add_forbidden_by_node``.

* ``dagma``: ``dagma.linear.DagmaLinear(loss_type=...).fit(X, lambda1=...)``
  returns a real-valued weighted adjacency.

* ``dagma`` nonlinear: ``dagma.nonlinear.DagmaMLP`` plus
    ``dagma.nonlinear.DagmaNonlinear(...).fit(X)`` returns a real-valued
    weighted adjacency.  The baseline wrapper intentionally uses the pip
    package defaults only.

* ``xges``: ``xges.XGES().fit(data)`` returns a PDAG with
  ``.to_adjacency_matrix()`` and ``.get_dag_extension().to_adjacency_matrix()``.

* ``gcastle``: ``castle.algorithms.Notears(...).learn(X)`` populates
  ``n.causal_matrix`` (binary, thresholded) and ``n.weight_causal_matrix``
  (weighted). The constructor accepts ``lambda1``, ``loss_type``,
  ``max_iter``, ``h_tol``, ``rho_max``, and ``w_threshold``.

* ``gcastle`` nonlinear NOTEARS: ``castle.algorithms.NotearsNonlinear()``
    follows the same ``learn(X)`` / ``causal_matrix`` convention when available.

* ``lges``: vendored as ``ges/`` under the repo root (cloned from
  https://github.com/ejazadiba/lges). The user-facing API is
  ``ges.ges.fit(score, score_based=..., prune=..., A0=..., required=...)``,
  returning ``(adjacency, metrics)`` where ``adjacency`` is a CPDAG-style
  matrix with ``A[i, j] != 0`` for ``i -> j`` and
  ``A[i, j] == A[j, i] != 0`` for the undirected edge ``i -- j``. Prior
  knowledge enters through ``required=`` (a 0/1 matrix); LGES does not
  expose a ``forbidden=`` argument.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from base import BaselineLearner, BaselineRegistry, PriorEdges


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _adjacency_from_causal_learn(cg: Any, n_nodes: int) -> np.ndarray:
    """Convert a causal-learn CausalGraph to a binary directed adjacency.

    Encoding (per causal-learn docs):
      * ``graph[j, i] == 1`` and ``graph[i, j] == -1`` indicates ``i -> j``
      * ``graph[i, j] == graph[j, i] == -1`` indicates the undirected edge
        ``i -- j``; dropped here (treated as absent for SHD purposes).
      * ``graph[i, j] == graph[j, i] == 1`` indicates the bidirected edge
        ``i <-> j``; also dropped.
    """
    raw = np.asarray(cg.G.graph if hasattr(cg, "G") else cg.graph)
    adj = np.zeros((n_nodes, n_nodes), dtype=np.int8)
    for i in range(n_nodes):
        for j in range(n_nodes):
            if i == j:
                continue
            if raw[j, i] == 1 and raw[i, j] == -1:
                adj[i, j] = 1
    return adj


def _binary_adjacency_from_weight_matrix(matrix: Any) -> np.ndarray:
    """Convert a weighted adjacency-like matrix to a binary directed adjacency."""
    adj = (np.abs(np.asarray(matrix)) > 0).astype(np.int8)
    np.fill_diagonal(adj, 0)
    return adj


# ---------------------------------------------------------------------------
# PC (no constraints)
# ---------------------------------------------------------------------------
@BaselineRegistry.register("pc")
class PCBaseline(BaselineLearner):
    """PC algorithm from causal-learn. Ignores prior edges."""

    accepts_constraints = False

    def __init__(
        self,
        alpha: float = 0.05,
        indep_test: str = "fisherz",
        stable: bool = False,
        uc_rule: int = 0,
        uc_priority: int = 2,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            alpha=alpha,
            indep_test=indep_test,
            stable=stable,
            uc_rule=uc_rule,
            uc_priority=uc_priority,
            **kwargs,
        )
        self.alpha = alpha
        self.indep_test = indep_test
        self.stable = stable
        self.uc_rule = uc_rule
        self.uc_priority = uc_priority

    def fit(self, data: pd.DataFrame, prior: PriorEdges | None = None) -> np.ndarray:
        from causallearn.search.ConstraintBased.PC import pc

        X = data.values.astype(np.float64)
        n_nodes = X.shape[1]
        cg = pc(
            X,
            alpha=self.alpha,
            indep_test=self.indep_test,
            stable=self.stable,
            uc_rule=self.uc_rule,
            uc_priority=self.uc_priority,
            show_progress=False,
        )
        return _adjacency_from_causal_learn(cg, n_nodes=n_nodes)


# ---------------------------------------------------------------------------
# PC with edge-level background knowledge
# ---------------------------------------------------------------------------
@BaselineRegistry.register("pc_with_constraints")
class PCWithConstraintsBaseline(BaselineLearner):
    """PC with required / forbidden edges via causal-learn's BackgroundKnowledge."""

    accepts_constraints = True

    def __init__(
        self,
        alpha: float = 0.05,
        indep_test: str = "fisherz",
        stable: bool = False,
        uc_rule: int = 0,
        uc_priority: int = 2,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            alpha=alpha,
            indep_test=indep_test,
            stable=stable,
            uc_rule=uc_rule,
            uc_priority=uc_priority,
            **kwargs,
        )
        self.alpha = alpha
        self.indep_test = indep_test
        self.stable = stable
        self.uc_rule = uc_rule
        self.uc_priority = uc_priority

    def fit(self, data: pd.DataFrame, prior: PriorEdges | None = None) -> np.ndarray:
        from causallearn.graph.GraphNode import GraphNode
        from causallearn.search.ConstraintBased.PC import pc
        from causallearn.utils.PCUtils.BackgroundKnowledge import BackgroundKnowledge

        X = data.values.astype(np.float64)
        n_nodes = X.shape[1]

        node_names = [f"X{i}" for i in range(n_nodes)]
        nodes = [GraphNode(name) for name in node_names]

        bk: BackgroundKnowledge | None = None
        if prior is not None and prior.n_total > 0:
            bk = BackgroundKnowledge()
            for src, tgt in prior.required:
                bk.add_required_by_node(nodes[src], nodes[tgt])
            for src, tgt in prior.forbidden:
                bk.add_forbidden_by_node(nodes[src], nodes[tgt])

        cg = pc(
            X,
            alpha=self.alpha,
            indep_test=self.indep_test,
            stable=self.stable,
            uc_rule=self.uc_rule,
            uc_priority=self.uc_priority,
            background_knowledge=bk,
            node_names=node_names,
            show_progress=False,
        )
        return _adjacency_from_causal_learn(cg, n_nodes=n_nodes)


# ---------------------------------------------------------------------------
# DAGMA (no constraints, dagma pip package)
# ---------------------------------------------------------------------------
@BaselineRegistry.register("dagma")
class DAGMABaseline(BaselineLearner):
    """DAGMA-Linear from the official ``dagma`` pip package. Ignores prior edges."""

    accepts_constraints = False

    def __init__(
        self,
        loss_type: str = "l2",
        lambda1: float = 0.02,
        w_threshold: float = 0.3,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            loss_type=loss_type,
            lambda1=lambda1,
            w_threshold=w_threshold,
            **kwargs,
        )
        self.loss_type = loss_type
        self.lambda1 = lambda1
        self.w_threshold = w_threshold

    def fit(self, data: pd.DataFrame, prior: PriorEdges | None = None) -> np.ndarray:
        from dagma.linear import DagmaLinear

        X = data.values.astype(np.float64)
        model = DagmaLinear(loss_type=self.loss_type)
        W_est = model.fit(X, lambda1=self.lambda1, w_threshold=self.w_threshold)
        return (np.abs(W_est) > 0).astype(np.int8)


@BaselineRegistry.register("dagma_nonlinear")
class DAGMANonlinearBaseline(BaselineLearner):
    """DAGMA-Nonlinear from the official ``dagma`` pip package.

    This wrapper intentionally uses pip DAGMA defaults only and does not call
    any project-local DAGMA implementation.
    """

    accepts_constraints = False

    def __init__(self, **kwargs: Any) -> None:
        if kwargs:
            raise ValueError(
                "dagma_nonlinear uses the official pip DAGMA defaults only; "
                f"remove baseline_kwargs {sorted(kwargs)}."
            )
        super().__init__()

    def fit(self, data: pd.DataFrame, prior: PriorEdges | None = None) -> np.ndarray:
        from dagma.nonlinear import DagmaMLP, DagmaNonlinear

        X = data.values.astype(np.float64)
        d = X.shape[1]
        eq_model = DagmaMLP(dims=[d, 10, 1])
        model = DagmaNonlinear(eq_model)
        W_est = model.fit(X)
        return _binary_adjacency_from_weight_matrix(W_est)


# ---------------------------------------------------------------------------
# XGES (no constraints, xges pip package)
# ---------------------------------------------------------------------------
@BaselineRegistry.register("xges")
class XGESBaseline(BaselineLearner):
    """XGES from the ``xges`` pip package. Ignores prior edges.

    The ``XGES().fit(...)`` call returns a PDAG; we extract a directed
    adjacency by taking ``get_dag_extension()``, which selects an arbitrary
    DAG within the recovered Markov equivalence class. This matches how
    NOTEARS / DAGMA outputs are reported (single DAG, not a CPDAG) and keeps
    the SHD comparison apples-to-apples across baselines.
    """

    accepts_constraints = False

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        # XGES has its own internal hyperparameters (e.g. score-function
        # alpha); pass through whatever the user supplied.
        self.xges_kwargs = dict(kwargs)

    def fit(self, data: pd.DataFrame, prior: PriorEdges | None = None) -> np.ndarray:
        from xges import XGES

        X = data.values.astype(np.float64)
        n_nodes = X.shape[1]

        model = XGES(**self.xges_kwargs)
        pdag = model.fit(X)
        dag = pdag.get_dag_extension()
        adj = np.asarray(dag.to_adjacency_matrix())
        adj = adj.astype(np.int8)
        np.fill_diagonal(adj, 0)
        adj = (adj != 0).astype(np.int8)
        return adj[:n_nodes, :n_nodes]


# ---------------------------------------------------------------------------
# NOTEARS (no constraints, gcastle pip package)
# ---------------------------------------------------------------------------
@BaselineRegistry.register("notears")
class NotearsBaseline(BaselineLearner):
    """NOTEARS-Linear from the ``gcastle`` pip package. Ignores prior edges.

    Note that gCastle exposes ``learn`` (not ``fit``) and stores the binary
    adjacency on ``causal_matrix`` after ``learn`` completes. The package
    name on PyPI is ``gcastle`` but the import path is ``castle``.
    """

    accepts_constraints = False

    def __init__(
        self,
        lambda1: float = 0.1,
        loss_type: str = "l2",
        max_iter: int = 100,
        h_tol: float = 1e-8,
        rho_max: float = 1e16,
        w_threshold: float = 0.3,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            lambda1=lambda1,
            loss_type=loss_type,
            max_iter=max_iter,
            h_tol=h_tol,
            rho_max=rho_max,
            w_threshold=w_threshold,
            **kwargs,
        )
        self.lambda1 = lambda1
        self.loss_type = loss_type
        self.max_iter = max_iter
        self.h_tol = h_tol
        self.rho_max = rho_max
        self.w_threshold = w_threshold
        self.extra_kwargs = {
            k: v
            for k, v in kwargs.items()
            if k not in {"lambda1", "loss_type", "max_iter", "h_tol", "rho_max", "w_threshold"}
        }

    def fit(self, data: pd.DataFrame, prior: PriorEdges | None = None) -> np.ndarray:
        from castle.algorithms import Notears

        X = data.values.astype(np.float64)
        model = Notears(
            lambda1=self.lambda1,
            loss_type=self.loss_type,
            max_iter=self.max_iter,
            h_tol=self.h_tol,
            rho_max=self.rho_max,
            w_threshold=self.w_threshold,
            **self.extra_kwargs,
        )
        model.learn(X)
        adj = np.asarray(model.causal_matrix).astype(np.int8)
        np.fill_diagonal(adj, 0)
        return (adj != 0).astype(np.int8)


@BaselineRegistry.register("notears_nonlinear")
class NotearsNonlinearBaseline(BaselineLearner):
    """NOTEARS-Nonlinear from the ``gcastle`` pip package. Ignores prior edges."""

    accepts_constraints = False

    def __init__(self, **kwargs: Any) -> None:
        if kwargs:
            raise ValueError(
                "notears_nonlinear uses the gCastle defaults only; "
                f"remove baseline_kwargs {sorted(kwargs)}."
            )
        super().__init__()

    def fit(self, data: pd.DataFrame, prior: PriorEdges | None = None) -> np.ndarray:
        from castle.algorithms import NotearsNonlinear

        X = data.values.astype(np.float64)
        model = NotearsNonlinear()
        model.learn(X)

        causal_matrix = getattr(model, "causal_matrix", None)
        if causal_matrix is not None:
            adj = np.asarray(causal_matrix).astype(np.int8)
            np.fill_diagonal(adj, 0)
            return (adj != 0).astype(np.int8)

        weight_matrix = getattr(model, "weight_causal_matrix", None)
        if weight_matrix is None:
            raise AttributeError(
                "gCastle NotearsNonlinear did not expose causal_matrix or "
                "weight_causal_matrix after learn()."
            )
        return _binary_adjacency_from_weight_matrix(weight_matrix)


# ---------------------------------------------------------------------------
# Helper for LGES adjacency post-processing
# ---------------------------------------------------------------------------
def _adjacency_from_lges(raw: np.ndarray) -> np.ndarray:
    """Convert an LGES CPDAG-style adjacency to a binary directed adjacency.

    LGES encodes its output as: ``A[i, j] != 0`` means ``i -> j``, and
    ``A[i, j] != 0 and A[j, i] != 0`` means the undirected edge ``i -- j``.
    Following the convention used elsewhere in this module, we drop
    undirected edges (treat as absent) so that SHD comparisons are
    apples-to-apples with the other baselines.
    """
    raw = np.asarray(raw)
    n = raw.shape[0]
    adj = np.zeros((n, n), dtype=np.int8)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if raw[i, j] != 0 and raw[j, i] == 0:
                adj[i, j] = 1
    return adj


def _drop_constant_columns(
    X: np.ndarray,
    *,
    threshold: float = 1e-12,
    column_names: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove columns with near-zero variance.

    Constant columns carry no causal information and make LGES's internal
    covariance solves singular. Dropping them is both numerically safe and
    semantically correct (no edge involving a constant node is discoverable).

    Returns
    -------
    X_reduced : np.ndarray
        Data matrix with constant columns removed.
    keep_indices : np.ndarray
        Integer indices of the retained columns in the original matrix.
    """
    if threshold < 0:
        raise ValueError("constant_column_threshold must be non-negative.")

    X = np.asarray(X, dtype=np.float64)
    stds = np.nanstd(X, axis=0)
    keep_mask = np.isfinite(stds) & (stds > threshold)
    keep_indices = np.flatnonzero(keep_mask)
    n_dropped = X.shape[1] - len(keep_indices)

    if n_dropped > 0:
        if column_names is None:
            dropped_labels = [str(idx) for idx in np.flatnonzero(~keep_mask)]
        else:
            dropped_labels = [column_names[idx] for idx in np.flatnonzero(~keep_mask)]
        shown = dropped_labels[:10]
        suffix = "" if len(dropped_labels) <= 10 else f", ... (+{len(dropped_labels) - 10} more)"
        print(
            f"LGES: dropped {n_dropped} constant column(s) "
            f"(std <= {threshold:g}): {', '.join(shown)}{suffix}"
        )

    return X[:, keep_indices], keep_indices


def _expand_adjacency(
    adj_reduced: np.ndarray,
    keep_indices: np.ndarray,
    n_full: int,
) -> np.ndarray:
    """Expand a reduced adjacency matrix back to the full node set.

    Rows/columns corresponding to dropped nodes are filled with zeros.
    """
    adj_full = np.zeros((n_full, n_full), dtype=adj_reduced.dtype)
    idx = np.ix_(keep_indices, keep_indices)
    adj_full[idx] = adj_reduced
    return adj_full


# ---------------------------------------------------------------------------
# LGES (no constraints, vendored from src.experiments.utils path)
# ---------------------------------------------------------------------------
@BaselineRegistry.register("lges")
class LGESBaseline(BaselineLearner):
    """LGES (Less Greedy Equivalence Search) without prior knowledge.

    The package is vendored under the repo (typical layout: ``lges/`` at the
    repo root, with the ``ges`` subpackage on the import path). This wrapper
    runs the ConservativeInsert variant by default
    (``score_based=True, prune=True``), which is the strongest LGES setting
    reported in the paper.
    """

    accepts_constraints = False

    def __init__(
        self,
        score_based: bool = True,
        prune: bool = True,
        score_type: str = "linear-gaussian",
        score_method: str = "scatter",
        drop_constant_columns: bool = True,
        constant_column_threshold: float = 1e-12,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            score_based=score_based,
            prune=prune,
            score_type=score_type,
            score_method=score_method,
            drop_constant_columns=drop_constant_columns,
            constant_column_threshold=constant_column_threshold,
            **kwargs,
        )
        self.score_based = score_based
        self.prune = prune
        self.score_type = score_type
        self.score_method = score_method
        self.drop_constant_columns = drop_constant_columns
        self.constant_column_threshold = float(constant_column_threshold)
        self.extra_kwargs = {
            k: v
            for k, v in kwargs.items()
            if k
            not in {
                "score_based",
                "prune",
                "score_type",
                "score_method",
                "drop_constant_columns",
                "constant_column_threshold",
            }
        }

    def _prepare_lges_data(
        self, data: pd.DataFrame,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """Convert DataFrame to numpy, optionally dropping constant columns.

        Returns
        -------
        X : reduced data matrix
        keep_indices : indices of retained columns (into original)
        n_full : original number of columns
        """
        X = data.to_numpy(dtype=np.float64, copy=True)
        n_full = X.shape[1]
        if self.score_type == "linear-gaussian" and self.drop_constant_columns:
            X, keep_indices = _drop_constant_columns(
                X,
                threshold=self.constant_column_threshold,
                column_names=list(data.columns),
            )
        else:
            keep_indices = np.arange(n_full)
        return X, keep_indices, n_full

    def _build_score(self, X: np.ndarray) -> Any:
        import lges.ges.ges as ges

        if self.score_type == "linear-gaussian":
            method = self.score_method
            if method == "scatter":
                rank = np.linalg.matrix_rank(X)
                if rank < X.shape[1]:
                    print(
                        f"LGES: data rank ({rank}) < columns ({X.shape[1]}), "
                        f"falling back to method='raw' to avoid singular matrices."
                    )
                    method = "raw"
            return ges.scores.GaussObsL0Pen(X, method=method)
        if self.score_type == "multinomial":
            return ges.scores.DiscreteObsL0Pen(X)
        raise ValueError(
            f"Unknown LGES score_type {self.score_type!r}; "
            "expected 'linear-gaussian' or 'multinomial'."
        )

    def fit(self, data: pd.DataFrame, prior: PriorEdges | None = None) -> np.ndarray:
        import lges.ges.ges as ges

        X, keep_indices, n_full = self._prepare_lges_data(data)
        score = self._build_score(X)
        estimate, _ = ges.fit(
            score,
            score_based=self.score_based,
            prune=self.prune,
            **self.extra_kwargs,
        )
        adj_reduced = _adjacency_from_lges(estimate)
        if len(keep_indices) < n_full:
            return _expand_adjacency(adj_reduced, keep_indices, n_full)
        return adj_reduced


# ---------------------------------------------------------------------------
# LGES with required-edge prior knowledge
# ---------------------------------------------------------------------------
@BaselineRegistry.register("lges_with_constraints")
class LGESWithConstraintsBaseline(LGESBaseline):
    """LGES with prior knowledge passed via the ``required=`` kwarg.

    Important caveat: as exposed by ``ges.fit``, LGES's prior-knowledge
    interface accepts only *required* edges (and undirected required pairs);
    it does not take a ``forbidden=`` argument. This wrapper therefore
    consumes ``prior.required`` and silently ignores ``prior.forbidden``.
    The satisfaction summary in the runner still scores both, so the metrics
    log will tell you how many forbidden constraints LGES happened to
    satisfy by chance vs. how many required constraints it was actually
    asked to enforce.
    """

    accepts_constraints = True

    def fit(self, data: pd.DataFrame, prior: PriorEdges | None = None) -> np.ndarray:
        import lges.ges.ges as ges

        X, keep_indices, n_full = self._prepare_lges_data(data)
        n_nodes = X.shape[1]
        score = self._build_score(X)

        # Map prior required edges into the reduced index space
        required: np.ndarray | None = None
        if prior is not None and prior.n_required > 0:
            keep_set = set(int(idx) for idx in keep_indices)
            # Build reverse mapping: original index -> reduced index
            orig_to_reduced = {int(orig): red for red, orig in enumerate(keep_indices)}
            required = np.zeros((n_nodes, n_nodes), dtype=int)
            for src, tgt in prior.required:
                src_int, tgt_int = int(src), int(tgt)
                if src_int in keep_set and tgt_int in keep_set:
                    required[orig_to_reduced[src_int], orig_to_reduced[tgt_int]] = 1

        estimate, _ = ges.fit(
            score,
            score_based=self.score_based,
            prune=self.prune,
            required=required,
            **self.extra_kwargs,
        )
        adj_reduced = _adjacency_from_lges(estimate)
        if len(keep_indices) < n_full:
            return _expand_adjacency(adj_reduced, keep_indices, n_full)
        return adj_reduced
