"""Evaluation metrics for causal structure discovery.

Compares an estimated causal graph against a ground-truth graph and
computes standard metrics: SHD, SHD between Markov equivalence classes,
normalised SHD, precision, recall, and F1 score.

Graphs are represented as binary adjacency matrices (``np.ndarray``)
where ``A[i, j] = 1`` indicates a directed edge from node *i* to node *j*.

SHD follows the Tsamardinos et al. (2006) convention:
    SHD = (skeleton edges in est but not true)         # extra
        + (skeleton edges in true but not est)         # missing
        + (skeleton edges in both, wrong orientation)  # reversed/mis-oriented
where the skeleton of a directed graph is the set of unordered pairs
{i, j} for which at least one of (i->j) or (j->i) is present.
"""

from __future__ import annotations

import csv
import json
import warnings
from dataclasses import dataclass, asdict, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from utils import sid


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------
@dataclass
class CausalMetrics:
    """Container for causal discovery evaluation metrics."""

    shd: int
    """Structural Hamming Distance — Tsamardinos et al. (2006).
    Counts skeleton-level extra and missing edges plus mis-oriented edges
    where the skeleton is shared.  A reversed edge contributes 1, not 2."""

    sid: int
    """Structural Intervention Distance — number of node pairs for which the
    estimated graph provides incorrect adjustment sets for causal effect estimation."""

    normalized_shd: float
    """SHD divided by the maximum number of *undirected* edges :math:`d(d-1)/2`,
    so that nSHD = 1 corresponds to disagreeing about every possible edge."""

    precision: float
    """Fraction of predicted directed edges that are correct."""

    recall: float
    """Fraction of true directed edges that are recovered."""

    f1: float
    """Harmonic mean of precision and recall."""

    mec_shd: int | None = None
    """Structural Hamming Distance between the CPDAGs of the estimated and
    ground-truth DAGs, i.e. between their Markov equivalence classes."""

    # -- Extra counts (useful for debugging) --------------------------------
    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    reversed_edges: int = 0

    # -- Skeleton-level counts (used by SHD) --------------------------------
    skeleton_extra: int = 0
    skeleton_missing: int = 0
    skeleton_misoriented: int = 0

    def __repr__(self) -> str:
        return (
            f"CausalMetrics(SHD={self.shd}, MEC-SHD={self.mec_shd}, "
            f"nSHD={self.normalized_shd:.4f}, "
            f"F1={self.f1:.4f}, Precision={self.precision:.4f}, "
            f"Recall={self.recall:.4f})"
        )

    def to_dict(self) -> dict:
        """Return a plain dict of all metric values (JSON-serialisable)."""
        return asdict(self)


IMPROVEMENT_METRIC_DIRECTIONS: Dict[str, str] = {
    "shd": "lower",
    "mec_shd": "lower",
    "normalized_shd": "lower",
    "sid": "lower",
    "f1": "higher",
    "precision": "higher",
    "recall": "higher",
}


def improvement_fieldnames() -> List[str]:
    """Return per-round improvement column names in a stable order."""
    fields: List[str] = []
    for metric_name in IMPROVEMENT_METRIC_DIRECTIONS:
        fields.append(f"pct_improvement_vs_prev_{metric_name}")
        fields.append(f"pct_improvement_vs_data_only_{metric_name}")
    return fields


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------
def _binarize(A: np.ndarray) -> np.ndarray:
    """Return a binary (0/1) copy of an adjacency matrix."""
    return (A != 0).astype(int)


def _validate_adjacency(A: np.ndarray, name: str) -> None:
    """Check that A is a valid directed-graph adjacency matrix.

    Raises ValueError on malformed input; warns (but tolerates) self-loops
    and bidirected edges since downstream code may legitimately produce them
    as artifacts of thresholding.
    """
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"{name} must be a square 2D array, got shape {A.shape}.")

    n_self_loops = int(np.diag(A).sum())
    if n_self_loops > 0:
        warnings.warn(
            f"{name} has {n_self_loops} self-loop(s); they will be ignored.",
            stacklevel=3,
        )

    # Bidirected = both A[i,j] and A[j,i] are 1 for some i != j.
    off_diag = A.copy()
    np.fill_diagonal(off_diag, 0)
    bidirected_mask = (off_diag == 1) & (off_diag.T == 1)
    n_bidirected = int(bidirected_mask.sum()) // 2
    if n_bidirected > 0:
        warnings.warn(
            f"{name} has {n_bidirected} bidirected edge pair(s); SHD will treat "
            "them as undirected skeleton edges.",
            stacklevel=3,
        )


def _skeleton(A: np.ndarray) -> np.ndarray:
    """Return the undirected skeleton of A as a symmetric 0/1 matrix.

    Self-loops are removed.  An entry skel[i, j] = 1 iff i != j and at least
    one of A[i, j], A[j, i] is non-zero.
    """
    A = _binarize(A)
    np.fill_diagonal(A, 0)
    skel = ((A + A.T) > 0).astype(int)
    return skel


def _shd_from_skeletons(
    A_est: np.ndarray, A_true: np.ndarray
) -> Tuple[int, int, int, int]:
    """Compute SHD from two directed adjacency matrices.

    Returns (shd, extra, missing, misoriented), where:
      - extra: skeleton edges in est but not in true
      - missing: skeleton edges in true but not in est
      - misoriented: skeleton edges shared by both, but est has wrong orientation
        (counts 1 per skeleton edge, independent of how many directions disagree).
    """
    A_est = _binarize(A_est).copy()
    A_true = _binarize(A_true).copy()
    np.fill_diagonal(A_est, 0)
    np.fill_diagonal(A_true, 0)

    skel_est = _skeleton(A_est)
    skel_true = _skeleton(A_true)

    # Skeleton differences (count each unordered pair once)
    extra_mask = (skel_est == 1) & (skel_true == 0)
    missing_mask = (skel_est == 0) & (skel_true == 1)
    extra = int(np.triu(extra_mask, k=1).sum())
    missing = int(np.triu(missing_mask, k=1).sum())

    # Mis-oriented: skeleton edges shared by both graphs whose directed
    # representations disagree.  We count one mis-orientation per unordered
    # pair, regardless of whether the disagreement is reverse-vs-forward,
    # directed-vs-undirected, etc.  For DAG inputs this collapses to the
    # standard "reversed" count.
    shared_mask = (skel_est == 1) & (skel_true == 1)
    shared_pairs_iu = np.triu(shared_mask, k=1)
    misoriented = 0
    for i, j in zip(*np.where(shared_pairs_iu)):
        if A_est[i, j] != A_true[i, j] or A_est[j, i] != A_true[j, i]:
            misoriented += 1

    shd = extra + missing + misoriented
    return shd, extra, missing, misoriented


def _cpdag_from_dag_adjacency(
    adjacency: np.ndarray,
    *,
    graph_name: str,
    repair_cycles: bool,
) -> np.ndarray:
    """Return a binary CPDAG adjacency from a binary DAG adjacency.

    Directed CPDAG edges: cpdag[i, j] = 1, cpdag[j, i] = 0.
    Undirected CPDAG edges: cpdag[i, j] = cpdag[j, i] = 1.
    """
    from causallearn.graph.Dag import Dag  # type: ignore[import-untyped]
    from causallearn.graph.GraphNode import GraphNode  # type: ignore[import-untyped]
    from causallearn.utils.DAG2CPDAG import dag2cpdag  # type: ignore[import-untyped]

    dag_adj = _binarize(np.asarray(adjacency))
    np.fill_diagonal(dag_adj, 0)

    if not sid._is_dag(dag_adj):
        if not repair_cycles:
            raise ValueError(
                f"{graph_name} contains a cycle; MEC SHD is defined only for DAG inputs."
            )
        dag_adj, dropped = sid._break_cycles(dag_adj)
        warnings.warn(
            f"{graph_name} was cyclic; dropped {len(dropped)} edge(s) to obtain a DAG "
            f"for MEC SHD: {dropped}.",
            stacklevel=3,
        )

    nodes = [GraphNode(f"X{i}") for i in range(dag_adj.shape[0])]
    graph = Dag(nodes)
    for src, tgt in np.argwhere(dag_adj != 0):
        graph.add_directed_edge(nodes[int(src)], nodes[int(tgt)])

    cpdag = dag2cpdag(graph)
    raw = np.asarray(cpdag.graph)
    cpdag_adj = np.zeros_like(raw, dtype=np.int8)
    n_nodes = raw.shape[0]
    for i in range(n_nodes):
        for j in range(n_nodes):
            if i == j:
                continue
            if raw[i, j] == -1 and raw[j, i] == 1:
                cpdag_adj[i, j] = 1
            elif raw[i, j] == -1 and raw[j, i] == -1:
                cpdag_adj[i, j] = 1
                cpdag_adj[j, i] = 1
    return cpdag_adj


def _compute_mec_shd(
    estimated: np.ndarray,
    ground_truth: np.ndarray,
) -> int:
    """SHD between the CPDAGs of two DAG adjacencies.

    Uses the same skeleton + mis-orientation decomposition as the directed SHD,
    but applied to the CPDAGs.  This is the canonical "SHD between MECs" used
    in causal discovery papers.
    """
    estimate_cpdag = _cpdag_from_dag_adjacency(
        estimated,
        graph_name="estimated graph",
        repair_cycles=True,
    )
    target_cpdag = _cpdag_from_dag_adjacency(
        ground_truth,
        graph_name="ground-truth graph",
        repair_cycles=False,
    )

    shd, _, _, _ = _shd_from_skeletons(estimate_cpdag, target_cpdag)
    return int(shd)


# ---------------------------------------------------------------------------
# Core metric computation
# ---------------------------------------------------------------------------
def compute_metrics(
    estimated: np.ndarray,
    ground_truth: np.ndarray,
) -> CausalMetrics:
    """Compute causal discovery evaluation metrics.

    Parameters
    ----------
    estimated : np.ndarray
        Binary :math:`(d, d)` adjacency matrix of the estimated graph.
        Non-zero entries are treated as edges.
    ground_truth : np.ndarray
        Binary :math:`(d, d)` adjacency matrix of the true graph.
        Non-zero entries are treated as edges.

    Returns
    -------
    CausalMetrics
        Dataclass with SHD, normalised SHD, precision, recall, F1,
        and auxiliary counts.
    """
    A_est = _binarize(estimated)
    A_true = _binarize(ground_truth)

    if A_est.shape != A_true.shape:
        raise ValueError(
            f"Shape mismatch: estimated {A_est.shape} vs "
            f"ground truth {A_true.shape}."
        )

    _validate_adjacency(A_est, "estimated graph")
    _validate_adjacency(A_true, "ground-truth graph")

    # Strip self-loops (warned about above) for all downstream computations.
    A_est = A_est.copy()
    A_true = A_true.copy()
    np.fill_diagonal(A_est, 0)
    np.fill_diagonal(A_true, 0)

    d = A_est.shape[0]

    # --- True / false positives & negatives (directed) --------------------
    tp = int(((A_est == 1) & (A_true == 1)).sum())
    fp = int(((A_est == 1) & (A_true == 0)).sum())
    fn = int(((A_est == 0) & (A_true == 1)).sum())

    # --- Reversed edges ---------------------------------------------------
    # An edge (i->j) in the estimate that appears as (j->i) in the truth.
    # This is purely diagnostic; it is NOT used to compute SHD.
    reversed_edges = int(
        ((A_est == 1) & (A_true == 0) & (A_true.T == 1)).sum()
    )

    # --- SHD (Tsamardinos et al., 2006) -----------------------------------
    # Computed from the skeleton + orientation decomposition, which is robust
    # to bidirected edges and self-loops in the estimate.
    shd, skel_extra, skel_missing, skel_misoriented = _shd_from_skeletons(
        A_est, A_true
    )

    # --- Normalised SHD ---------------------------------------------------
    # Normalise by the number of *unordered* node pairs, so nSHD = 1 means
    # the two graphs disagree about every possible edge.
    max_undirected_edges = d * (d - 1) // 2
    normalized_shd = shd / max_undirected_edges if max_undirected_edges > 0 else 0.0

    # --- Precision, Recall, F1 (directed) ---------------------------------
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    mec_shd = _compute_mec_shd(A_est, A_true)
    sid_score = sid.sid(A_true.copy(), A_est.copy(), repair_cycles=True)

    return CausalMetrics(
        shd=shd,
        mec_shd=mec_shd,
        normalized_shd=normalized_shd,
        precision=precision,
        recall=recall,
        f1=f1,
        sid=sid_score,
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        reversed_edges=reversed_edges,
        skeleton_extra=skel_extra,
        skeleton_missing=skel_missing,
        skeleton_misoriented=skel_misoriented,
    )


# ---------------------------------------------------------------------------
# Convenience
# ---------------------------------------------------------------------------
def print_metrics(
    estimated: np.ndarray,
    ground_truth: np.ndarray,
) -> CausalMetrics:
    """Compute and pretty-print causal discovery metrics."""
    m = compute_metrics(estimated, ground_truth)
    print("=" * 50)
    print("  Causal Discovery Metrics")
    print("=" * 50)
    print(f"  SHD              : {m.shd}")
    print(f"    extra          : {m.skeleton_extra}")
    print(f"    missing        : {m.skeleton_missing}")
    print(f"    misoriented    : {m.skeleton_misoriented}")
    print(f"  MEC SHD          : {m.mec_shd}")
    print(f"  Normalised SHD   : {m.normalized_shd:.4f}")
    print(f"  SID              : {m.sid}")
    print(f"  Precision        : {m.precision:.4f}")
    print(f"  Recall           : {m.recall:.4f}")
    print(f"  F1               : {m.f1:.4f}")
    print("-" * 50)
    print(f"  True positives   : {m.true_positives}")
    print(f"  False positives  : {m.false_positives}")
    print(f"  False negatives  : {m.false_negatives}")
    print(f"  Reversed edges   : {m.reversed_edges}")
    print("=" * 50)
    return m


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------
@dataclass
class RoundResult:
    """Metrics and metadata for a single training phase or expert round."""

    round: int
    """Round number.  ``0`` = data-only phase, ``1..n`` = expert rounds."""

    metrics: CausalMetrics
    """Evaluation metrics after this round."""

    n_explanations: int = 0
    """Number of explanation objects fed to the learner in this round."""

    n_penalties: int = 0
    """Number of penalty objects fed to the learner in this round."""

    active_penalties: int = 0
    """Number of penalty objects actively optimized in this round."""

    cumulative_penalties: int = 0
    """Total number of unique penalties accumulated up to this round."""

    new_penalties_satisfied: int = 0
    """How many of this round's *new* penalties are satisfied by the learned graph."""

    cumulative_penalties_satisfied: int = 0
    """How many of *all* accumulated penalties are satisfied by the learned graph."""

    graph: Optional[np.ndarray] = field(default=None, repr=False)
    """Estimated adjacency matrix after this round (not serialised)."""

    feedback_descriptions: List[str] = field(default_factory=list)
    """Human-readable descriptions of cumulative expert feedback up to this round."""

    thresholded_nll: Optional[float] = None
    """Post-fit NOTEARS NLL on the thresholded weighted solution, if available."""

    raw_nll: Optional[float] = None
    """Post-fit NOTEARS NLL on the raw weighted solution, if available."""

    feedback_diagnostics: Dict[str, Any] = field(default_factory=dict)
    """Per-round good/bad accepted/rejected penalty diagnostics."""

    def to_dict(self) -> dict:
        return {
            "round": self.round,
            "n_explanations": self.n_explanations,
            "n_penalties": self.n_penalties,
            "active_penalties": self.active_penalties,
            "cumulative_penalties": self.cumulative_penalties,
            "new_penalties_satisfied": self.new_penalties_satisfied,
            "cumulative_penalties_satisfied": self.cumulative_penalties_satisfied,
            "feedback_descriptions": self.feedback_descriptions,
            "thresholded_nll": self.thresholded_nll,
            "raw_nll": self.raw_nll,
            "feedback_diagnostics": self.feedback_diagnostics,
            **self.metrics.to_dict(),
        }


@dataclass
class ExperimentResult:
    """Full result of an explanatory causal discovery experiment."""

    dataset: str
    """Name of the dataset used."""

    learner_class: str
    """Class name of the structure learner."""

    expert_class: str
    """Class name of the expert."""

    n_rounds: int
    """Number of expert-interaction rounds configured."""

    k: int
    """Number of expert queries per round."""

    rounds: List[RoundResult] = field(default_factory=list)
    """Per-round results (index 0 = data-only phase)."""

    ground_truth_adj: Optional[np.ndarray] = field(default=None, repr=False)
    """Ground-truth adjacency matrix (not serialised to JSON)."""

    final_graph: Optional[np.ndarray] = field(default=None, repr=False)
    """Final estimated adjacency matrix (not serialised to JSON)."""

    feedback_acceptance_summary: Dict[str, Any] = field(default_factory=dict)
    """Final good/bad feedback acceptance statistics (serialised to JSON)."""

    learner_config: Dict[str, Any] = field(default_factory=dict)
    """Learner hyper-parameters."""

    extra_kwargs: Dict[str, Any] = field(default_factory=dict)
    """Extra kwargs forwarded to fit_with_explanations."""

    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    """ISO timestamp of when the experiment started."""

    # -- Convenience -------------------------------------------------------
    @property
    def data_only_metrics(self) -> CausalMetrics:
        return self.rounds[0].metrics

    @property
    def final_metrics(self) -> CausalMetrics:
        return self.rounds[-1].metrics

    @staticmethod
    def _safe_float(value: Any) -> Optional[float]:
        if value is None:
            return None
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return None
        if not np.isfinite(numeric):
            return None
        return numeric

    @classmethod
    def _pct_improvement(
        cls,
        *,
        reference: Any,
        current: Any,
        direction: str,
    ) -> Optional[float]:
        reference_value = cls._safe_float(reference)
        current_value = cls._safe_float(current)
        if reference_value is None or current_value is None:
            return None
        if reference_value == 0.0:
            return None
        if direction == "lower":
            delta = reference_value - current_value
        elif direction == "higher":
            delta = current_value - reference_value
        else:
            raise ValueError(f"Unknown improvement direction: {direction!r}")
        return float(100.0 * delta / abs(reference_value))

    @staticmethod
    def _metric_value(round_result: RoundResult, metric_name: str) -> Any:
        return getattr(round_result.metrics, metric_name, None)

    def _round_improvement_rows(self) -> List[Dict[str, Optional[float]]]:
        if not self.rounds:
            return []

        data_only_round = self.rounds[0]
        improvement_rows: List[Dict[str, Optional[float]]] = []

        for index, round_result in enumerate(self.rounds):
            previous_round = self.rounds[index - 1] if index > 0 else None
            fields: Dict[str, Optional[float]] = {}
            for metric_name, direction in IMPROVEMENT_METRIC_DIRECTIONS.items():
                current_value = self._metric_value(round_result, metric_name)
                previous_value = (
                    self._metric_value(previous_round, metric_name)
                    if previous_round is not None
                    else None
                )
                data_only_value = self._metric_value(data_only_round, metric_name)
                fields[f"pct_improvement_vs_prev_{metric_name}"] = (
                    None
                    if previous_round is None
                    else self._pct_improvement(
                        reference=previous_value,
                        current=current_value,
                        direction=direction,
                    )
                )
                fields[f"pct_improvement_vs_data_only_{metric_name}"] = (
                    None
                    if index == 0
                    else self._pct_improvement(
                        reference=data_only_value,
                        current=current_value,
                        direction=direction,
                    )
                )
            improvement_rows.append(fields)
        return improvement_rows

    def round_improvement_summary(self) -> Dict[int, Dict[str, Optional[float]]]:
        """Return per-round percentage improvements over previous/data-only rounds."""
        return {
            round_result.round: improvement_fields
            for round_result, improvement_fields in zip(self.rounds, self._round_improvement_rows())
        }

    def _round_dicts_with_improvements(self) -> List[dict]:
        return [
            {**round_result.to_dict(), **improvement_fields}
            for round_result, improvement_fields in zip(self.rounds, self._round_improvement_rows())
        ]

    def to_dict(self) -> dict:
        """Return a JSON-serialisable dict (adjacency matrices excluded)."""
        return {
            "timestamp": self.timestamp,
            "dataset": self.dataset,
            "learner_class": self.learner_class,
            "expert_class": self.expert_class,
            "learner_config": self.learner_config,
            "extra_kwargs": self.extra_kwargs,
            "feedback_acceptance_summary": self.feedback_acceptance_summary,
            "n_rounds": self.n_rounds,
            "k": self.k,
            "rounds": self._round_dicts_with_improvements(),
        }

    def print_summary_table(self) -> None:
        """Print a formatted summary table of per-round metrics to the terminal."""
        cols = [
            ("Round",  lambda r: "data-only" if r.round == 0 else str(r.round)),
            ("SHD",    lambda r: str(r.metrics.shd)),
            ("MEC",    lambda r: "n/a" if r.metrics.mec_shd is None else str(r.metrics.mec_shd)),
            ("nSHD",   lambda r: f"{r.metrics.normalized_shd:.4f}"),
            ("SID",    lambda r: str(r.metrics.sid)),
            ("F1",     lambda r: f"{r.metrics.f1:.4f}"),
            ("Prec",   lambda r: f"{r.metrics.precision:.4f}"),
            ("Recall", lambda r: f"{r.metrics.recall:.4f}"),
            ("TP",     lambda r: str(r.metrics.true_positives)),
            ("FP",     lambda r: str(r.metrics.false_positives)),
            ("FN",     lambda r: str(r.metrics.false_negatives)),
            ("Rev",    lambda r: str(r.metrics.reversed_edges)),
            ("#Expl",  lambda r: str(r.n_explanations)),
            ("#NewPen", lambda r: str(r.n_penalties)),
            ("#ActPen", lambda r: str(r.active_penalties)),
            ("#CumPen", lambda r: str(r.cumulative_penalties)),
            ("#NewSat", lambda r: str(r.new_penalties_satisfied)),
            ("#CumSat", lambda r: str(r.cumulative_penalties_satisfied)),
        ]

        headers = [c[0] for c in cols]
        rows = [[fmt(r) for _, fmt in cols] for r in self.rounds]

        widths = [max(len(h), *(len(row[i]) for row in rows))
                  for i, h in enumerate(headers)]

        sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
        hdr = "| " + " | ".join(h.center(w) for h, w in zip(headers, widths)) + " |"

        print("\n" + sep)
        print(hdr)
        print(sep)
        for row in rows:
            line = "| " + " | ".join(v.rjust(w) for v, w in zip(row, widths)) + " |"
            print(line)
        print(sep)

        if len(self.rounds) >= 2:
            d0 = self.data_only_metrics
            df = self.final_metrics
            print(f"  Delta (final - data-only):  "
                  f"dSHD={d0.shd - df.shd:+d}  "
                  f"dMEC={((d0.mec_shd or 0) - (df.mec_shd or 0)):+d}  "
                  f"dF1={df.f1 - d0.f1:+.4f}")
        print()

    def save_csv(self, path: str | Path) -> Path:
        """Save per-round results to a CSV file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        fieldnames = [
            "round", "n_explanations", "n_penalties",
            "active_penalties", "cumulative_penalties",
            "new_penalties_satisfied", "cumulative_penalties_satisfied",
            "thresholded_nll", "raw_nll", "feedback_diagnostics",
            "shd", "mec_shd", "normalized_shd", "sid", "f1", "precision", "recall",
            "true_positives", "false_positives", "false_negatives",
            "reversed_edges",
            "skeleton_extra", "skeleton_missing", "skeleton_misoriented",
            *improvement_fieldnames(),
        ]

        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            for row in self._round_dicts_with_improvements():
                row.pop("feedback_descriptions", None)
                diagnostics = row.get("feedback_diagnostics")
                if isinstance(diagnostics, (dict, list)):
                    row["feedback_diagnostics"] = json.dumps(diagnostics)
                writer.writerow(row)

        print(f"Results CSV saved to {path}")
        return path

    def save_graph_plots(
        self,
        output_dir: str | Path,
        column_names: Optional[List[str]] = None,
    ) -> None:
        """Save a PNG visualisation of the causal graph at each round."""
        from plotting import plot_causal_graph, plot_causal_graph_with_feedback

        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        if self.ground_truth_adj is not None:
            plot_causal_graph(
                estimated=self.ground_truth_adj,
                column_names=column_names,
                title="Ground Truth",
                save_path=str(out / "graph_ground_truth.png"),
            )

        for r in self.rounds:
            if r.graph is None:
                continue
            label = "data_only" if r.round == 0 else f"round_{r.round}"
            title = (f"Round {r.round}  "
                     f"(SHD={r.metrics.shd}, F1={r.metrics.f1:.3f})")
            if r.round == 0:
                title = f"Data-only  (SHD={r.metrics.shd}, F1={r.metrics.f1:.3f})"
            path = out / f"graph_{label}.png"
            plot_causal_graph(
                estimated=r.graph,
                ground_truth=self.ground_truth_adj,
                column_names=column_names,
                title=title,
                save_path=str(path),
            )

            if r.feedback_descriptions:
                annotated_path = out / f"graph_{label}_annotated.png"
                plot_causal_graph_with_feedback(
                    estimated=r.graph,
                    ground_truth=self.ground_truth_adj,
                    feedback_descriptions=r.feedback_descriptions,
                    column_names=column_names,
                    title=title,
                    save_path=str(annotated_path),
                )
        print(f"Graph plots saved to {out}")

    def save(self, output_dir: str | Path) -> Path:
        """Persist experiment results to disk."""
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        exp_dir = Path(output_dir) / f"{self.dataset}_{ts}"
        exp_dir.mkdir(parents=True, exist_ok=True)

        with open(exp_dir / "results.json", "w") as f:
            json.dump(self.to_dict(), f, indent=2)

        if self.ground_truth_adj is not None:
            np.save(exp_dir / "ground_truth.npy", self.ground_truth_adj)
        if self.final_graph is not None:
            np.save(exp_dir / "final_graph.npy", self.final_graph)

        print(f"Results saved to {exp_dir}")
        return exp_dir
