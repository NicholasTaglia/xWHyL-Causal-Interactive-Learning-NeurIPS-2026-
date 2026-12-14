"""
Expert interfaces for Causal Explanatory Learning.

The abstract :class:`BaseExpert` receives the current estimated causal
graph and returns feedback as :class:`Explanation` objects and/or
:class:`Penalty` objects that guide the next structure-learning round.

Concrete implementations:

* :class:`Expert` – a simulated expert with access to the ground-truth
    causal graph. ``error_rate=0`` behaves like an oracle; larger values
    make a corresponding fraction of the expert's emitted feedback
    deliberately contradict the ground truth.
* :class:`ConfigurableExpert` – replays user-provided feedback items.
* :class:`OracleExpert` / :class:`ImperfectExpert` – compatibility
    wrappers around :class:`Expert`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, List

import numpy as np

from explainer import Explanation
from penalties import (
    HasCausalEffectPenalty, NoCausalEffectPenalty,
    IntegratedGradientsPenalty, Penalty,
    NoClusterCausalEffectPenalty, HasClusterCausalEffectPenalty,
    PathThroughMediatorPenalty,
)
from structure_learners.notears_penalties import EdgeAbsencePenalty, EdgeExistencePenalty
from utils.cluster import (
    discover_clusters,
    cluster_effect_discrepancies,
    cluster_pair_key,
)


# ---------------------------------------------------------------------------
# Return type
# ---------------------------------------------------------------------------
@dataclass
class ExpertFeedback:
    """Container for the two kinds of feedback an expert can provide."""

    explanations: List[Explanation] = field(default_factory=list)
    penalties: List[Penalty] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Abstract base class
# ---------------------------------------------------------------------------
class BaseExpert(ABC):
    """Abstract base class for expert interaction.

    A *BaseExpert* inspects the current estimated graph and returns
    :class:`ExpertFeedback` containing explanations and/or penalties.
    """

    @abstractmethod
    def review(
        self,
        graph: np.ndarray,
        excluded_pairs: set[tuple] | None = None,
        excluded_cluster_pairs: set[tuple] | None = None,
        excluded_path_chains: set[tuple[int, tuple[int, ...], int]] | None = None,
        **kwargs: Any,
    ) -> ExpertFeedback:
        """Review the current estimated graph and return a single piece of feedback."""
        ...


class ConfigurableExpert(BaseExpert):
    """Expert that emits user-provided feedback items in sequence."""

    _PENALTY_REGISTRY = {
        "no_causal_effect": NoCausalEffectPenalty,
        "has_causal_effect": HasCausalEffectPenalty,
        "integrated_gradients": IntegratedGradientsPenalty,
        "no_cluster_causal_effect": NoClusterCausalEffectPenalty,
        "has_cluster_causal_effect": HasClusterCausalEffectPenalty,
        "path_through_mediator": PathThroughMediatorPenalty,
    }

    def __init__(
        self,
        feedback_plan: List[dict],
        loop: bool = False,
        debug: bool = False,
        column_names: List[str] | None = None,
        penalty_coeff: float = 1.0,
    ) -> None:
        self.loop = loop
        self.debug = debug
        self.column_names = column_names
        self.penalty_coeff = penalty_coeff
        self._cursor = 0
        self._plan = [self._compile_item(item) for item in feedback_plan]

    def _compile_item(self, item: dict) -> ExpertFeedback:
        explanations = [
            self._coerce_explanation(e)
            for e in item.get("explanations", [])
        ]
        penalties = [
            self._coerce_penalty(p)
            for p in item.get("penalties", [])
        ]
        return ExpertFeedback(explanations=explanations, penalties=penalties)

    def _coerce_explanation(self, explanation: Any) -> Explanation:
        if isinstance(explanation, Explanation):
            return explanation
        if isinstance(explanation, dict):
            if "target_var" not in explanation or "attributes" not in explanation:
                raise ValueError(
                    "Explanation dict must contain 'target_var' and 'attributes'."
                )
            return Explanation(
                target_var=explanation["target_var"],
                attributes=np.asarray(explanation["attributes"]),
            )
        raise TypeError(
            "Explanation entry must be an Explanation instance or a dict."
        )

    def _coerce_penalty(self, penalty: Any) -> Penalty:
        def _index_of(value: Any, field_name: str) -> int:
            if isinstance(value, int):
                return value
            if isinstance(value, np.integer):
                return int(value)
            if isinstance(value, str):
                if self.column_names is None:
                    raise ValueError(
                        f"Penalty field '{field_name}' contains label '{value}', "
                        "but ConfigurableExpert has no column_names for mapping."
                    )
                try:
                    return self.column_names.index(value)
                except ValueError as exc:
                    raise ValueError(
                        f"Unknown variable label '{value}' in penalty field "
                        f"'{field_name}'."
                    ) from exc
            raise TypeError(
                f"Penalty field '{field_name}' expects int index or str label, "
                f"got {type(value).__name__}."
            )

        def _coerce_index_list(values: Any, field_name: str) -> list[int]:
            if values is None:
                return []
            return [_index_of(v, field_name) for v in values]

        if isinstance(penalty, Penalty):
            if hasattr(penalty, "coeff"):
                penalty.coeff = self.penalty_coeff
            return penalty
        if isinstance(penalty, dict):
            penalty_type = penalty.get("type")
            if penalty_type is None:
                raise ValueError("Penalty dict must contain key 'type'.")
            if penalty_type not in self._PENALTY_REGISTRY:
                available = ", ".join(sorted(self._PENALTY_REGISTRY.keys()))
                raise ValueError(
                    f"Unknown penalty type '{penalty_type}'. "
                    f"Available types: {available}"
                )
            kwargs = {k: v for k, v in penalty.items() if k != "type"}

            if "coeff" in kwargs:
                raise ValueError(
                    "ConfigurableExpert does not accept 'coeff' in feedback plan. "
                    "Penalty coefficients are controlled by the expert configuration."
                )

            if "pairs" in kwargs and kwargs["pairs"] is not None:
                kwargs["pairs"] = [
                    (
                        _index_of(pair[0], "pairs"),
                        _index_of(pair[1], "pairs"),
                    )
                    for pair in kwargs["pairs"]
                ]

            if "source_cluster" in kwargs and kwargs["source_cluster"] is not None:
                kwargs["source_cluster"] = _coerce_index_list(
                    kwargs["source_cluster"],
                    "source_cluster",
                )

            if "target_cluster" in kwargs and kwargs["target_cluster"] is not None:
                kwargs["target_cluster"] = _coerce_index_list(
                    kwargs["target_cluster"],
                    "target_cluster",
                )

            if penalty_type == "path_through_mediator":
                if "source" in kwargs:
                    kwargs["source"] = _index_of(kwargs["source"], "source")
                if "target" in kwargs:
                    kwargs["target"] = _index_of(kwargs["target"], "target")
                if "mediators" in kwargs and kwargs["mediators"] is not None:
                    kwargs["mediators"] = _coerce_index_list(
                        kwargs["mediators"],
                        "mediators",
                    )

            if "target_effects" in kwargs and kwargs["target_effects"] is not None:
                kwargs["target_effects"] = {
                    (
                        _index_of(pair[0], "target_effects"),
                        _index_of(pair[1], "target_effects"),
                    ): value
                    for pair, value in kwargs["target_effects"].items()
                }

            if (
                penalty_type == "integrated_gradients"
                and "target_effects" not in kwargs
                and "target_effects_list" in kwargs
            ):
                target_effects = {}
                for item in kwargs.pop("target_effects_list"):
                    i = _index_of(item["i"], "target_effects_list")
                    j = _index_of(item["j"], "target_effects_list")
                    target_effects[(i, j)] = item["value"]
                kwargs["target_effects"] = target_effects

            obj = self._PENALTY_REGISTRY[penalty_type](**kwargs)
            if hasattr(obj, "coeff"):
                obj.coeff = self.penalty_coeff
            return obj
        raise TypeError(
            "Penalty entry must be a Penalty instance or a dict with key 'type'."
        )

    def _is_excluded(
        self,
        penalty: Penalty,
        excluded_pairs: set[tuple] | None,
        excluded_cluster_pairs: set[tuple] | None,
        excluded_path_chains: set[tuple[int, tuple[int, ...], int]] | None,
    ) -> bool:
        if excluded_pairs is not None:
            pairs = getattr(penalty, "pairs", None)
            if pairs and any(tuple(pair) in excluded_pairs for pair in pairs):
                return True

        if excluded_cluster_pairs is not None:
            source_cluster = getattr(penalty, "source_cluster", None)
            target_cluster = getattr(penalty, "target_cluster", None)
            if source_cluster is not None and target_cluster is not None:
                key = (
                    tuple(sorted(source_cluster)),
                    tuple(sorted(target_cluster)),
                )
                if key in excluded_cluster_pairs:
                    return True

        if excluded_path_chains is not None:
            mediators = getattr(penalty, "mediators", None)
            source = getattr(penalty, "source", None)
            target = getattr(penalty, "target", None)
            if mediators is not None and source is not None and target is not None:
                path_key = (
                    int(source),
                    tuple(int(v) for v in mediators),
                    int(target),
                )
                if path_key in excluded_path_chains:
                    return True

        return False

    def _debug_feedback(self, feedback: ExpertFeedback) -> None:
        if not self.debug:
            return
        if not feedback.penalties and not feedback.explanations:
            print("    [ConfigurableExpert] No feedback available.")
            return
        for p in feedback.penalties:
            print(f"    [ConfigurableExpert] {p.describe(self.column_names)}")
        for e in feedback.explanations:
            print(f"    [ConfigurableExpert] Explanation: {e}")

    def review(
        self,
        graph: np.ndarray,
        excluded_pairs: set[tuple] | None = None,
        excluded_cluster_pairs: set[tuple] | None = None,
        excluded_path_chains: set[tuple[int, tuple[int, ...], int]] | None = None,
        **kwargs: Any,
    ) -> ExpertFeedback:
        del graph, kwargs
        if not self._plan:
            fb = ExpertFeedback()
            self._debug_feedback(fb)
            return fb

        attempts = 0
        max_attempts = len(self._plan) if not self.loop else max(1, len(self._plan) * 2)
        while attempts < max_attempts:
            if self._cursor >= len(self._plan):
                if not self.loop:
                    fb = ExpertFeedback()
                    self._debug_feedback(fb)
                    return fb
                self._cursor = 0

            base = self._plan[self._cursor]
            self._cursor += 1
            attempts += 1

            penalties = [
                deepcopy(p)
                for p in base.penalties
                if not self._is_excluded(
                    p, excluded_pairs=excluded_pairs,
                    excluded_cluster_pairs=excluded_cluster_pairs,
                    excluded_path_chains=excluded_path_chains,
                )
            ]
            explanations = [deepcopy(e) for e in base.explanations]

            if penalties or explanations:
                fb = ExpertFeedback(explanations=explanations, penalties=penalties)
                self._debug_feedback(fb)
                return fb

        fb = ExpertFeedback()
        self._debug_feedback(fb)
        return fb


# ---------------------------------------------------------------------------
# Shared base for experts with ground-truth access
# ---------------------------------------------------------------------------
class GroundTruthExpert(BaseExpert):
    """Base class for simulated experts that have access to the ground truth.

    Parameters
    ----------
    ground_truth : np.ndarray
        Binary :math:`(d, d)` adjacency matrix of the true causal graph.
    error_rate : float
        Probability in ``[0, 1]`` that emitted feedback is drawn from the
        pool of feedback that contradicts the ground truth (disagreements
        between the expert's internal believed_graph and GT). 
    belief_error_rate : float
        Probability in ``[0, 1]`` controlling how deeply the expert's
        internal believed_graph structurally deviates from the GT. The 
        generation swaps an equal amount of absent vs present edges to
        preserve sparsity. Default is 0.1.
    """

    _VALID_FEEDBACK_MODES = {
        "binary", "binary_edge", "ig", "both", "cluster", "cluster+binary",
        "path", "path+binary",
    }

    def __init__(
        self,
        ground_truth: np.ndarray,
        error_rate: float = 0.0,
        belief_error_rate: float = 0.1,
        penalty_coeff: float = 1.0,
        max_path_length: int | None = None,
        min_path_length: int | None = None,
        allow_no_causal_effect: bool = True,
        feedback_mode: str = "binary",
        ground_truth_weights: np.ndarray | None = None,
        debug: bool = False,
        column_names: List[str] | None = None,
        cluster_method: str = "ancestor",
        min_cluster_size: int = 2,
        max_cluster_size: int | None = None,
        max_mediators: int | None = 2,
        positive_tau: float = 0.5,
        positive_alpha: float = 10.0,
        no_effect_tau: float = 0.2,
        no_effect_alpha: float = 20.0,
        path_tau: float = 0.1,
        path_min_segment_length: int = 1,
        path_max_segment_length: int | None = None,
        path_forbid_direct_edge: bool | None = None,
        path_direct_edge_beta: float = 1.0,
    ) -> None:
        if feedback_mode not in self._VALID_FEEDBACK_MODES:
            raise ValueError(
                f"feedback_mode must be one of {self._VALID_FEEDBACK_MODES}, "
                f"got {feedback_mode!r}"
            )
        if feedback_mode in ("ig", "both") and ground_truth_weights is None:
            raise ValueError(
                "ground_truth_weights is required when feedback_mode is "
                f"{feedback_mode!r}"
            )
        self.ground_truth = (np.asarray(ground_truth) != 0).astype(int)
        if self.ground_truth.ndim != 2 or self.ground_truth.shape[0] != self.ground_truth.shape[1]:
            raise ValueError("ground_truth must be a square adjacency matrix")
        if not 0.0 <= error_rate <= 1.0:
            raise ValueError(f"error_rate must be in [0, 1], got {error_rate}")
        if not 0.0 <= belief_error_rate <= 1.0:
            raise ValueError(f"belief_error_rate must be in [0, 1], got {belief_error_rate}")
            
        self.error_rate = error_rate
        self.belief_error_rate = belief_error_rate
        self.penalty_coeff = penalty_coeff
        self.max_path_length = max_path_length
        self.min_path_length = min_path_length
        self.allow_no_causal_effect = allow_no_causal_effect
        self.feedback_mode = feedback_mode
        self.debug = debug
        self.column_names = column_names
        self.cluster_method = cluster_method
        self.min_cluster_size = min_cluster_size
        self.max_cluster_size = max_cluster_size
        self.max_mediators = max_mediators
        self.positive_tau = positive_tau
        self.positive_alpha = positive_alpha
        self.no_effect_tau = no_effect_tau
        self.no_effect_alpha = no_effect_alpha
        self.path_tau = path_tau
        self.path_min_segment_length = path_min_segment_length
        self.path_max_segment_length = path_max_segment_length
        self.path_forbid_direct_edge = path_forbid_direct_edge
        self.path_direct_edge_beta = path_direct_edge_beta

        self._rng = np.random.default_rng(np.random.randint(0, 2**31))

        # -------------------------------------------------------------------
        # NEW: Construct a genuine believed graph enforcing sparsity constraints
        # -------------------------------------------------------------------
        self.believed_graph = self.ground_truth.copy()
        total_edges = int(np.sum(self.ground_truth))
        num_flips = int(self.belief_error_rate * total_edges)

        if num_flips > 0:
            true_edges = np.argwhere(self.ground_truth != 0)
            false_edges = np.argwhere((self.ground_truth == 0) & (~np.eye(self.ground_truth.shape[0], dtype=bool)))
            
            true_edges_list = [(int(r), int(c)) for r, c in true_edges]
            false_edges_list = [(int(r), int(c)) for r, c in false_edges]
            
            num_flips = min(num_flips, len(true_edges_list), len(false_edges_list))

            if num_flips > 0:
                drop_idx = self._rng.choice(len(true_edges_list), num_flips, replace=False)
                add_idx = self._rng.choice(len(false_edges_list), num_flips, replace=False)

                for idx in drop_idx:
                    r, c = true_edges_list[idx]
                    self.believed_graph[r, c] = 0
                for idx in add_idx:
                    r, c = false_edges_list[idx]
                    self.believed_graph[r, c] = 1

        self.actual_error_rate = float(error_rate)

        self._truth_weights: np.ndarray | None = None
        self._total_effect: np.ndarray | None = None
        if ground_truth_weights is not None:
            W_true = np.asarray(ground_truth_weights, dtype=np.float64)
            d = W_true.shape[0]
            self._truth_weights = W_true.copy()
            self._total_effect = np.linalg.inv(np.eye(d) - W_true)

        self._clusters: List[List[int]] = []
        if feedback_mode in ("cluster", "cluster+binary"):
            self._clusters = discover_clusters(
                self.believed_graph,  # Discovered over expert's belief!
                method=self.cluster_method,
                min_cluster_size=self.min_cluster_size,
                max_cluster_size=self.max_cluster_size,
            )

    def _debug_feedback(self, feedback: ExpertFeedback) -> None:
        """Print a natural-language summary of the feedback when debug mode is on."""
        if not self.debug:
            return
        if not feedback.penalties and not feedback.explanations:
            print("    [Expert] No feedback to give -- graph looks correct to expert.")
            return
        for p in feedback.penalties:
            print(f"    [Expert] {p.describe(self.column_names)}")
        for e in feedback.explanations:
            print(f"    [Expert] Explanation: {e}")

    @staticmethod
    def _reachable_pairs(
        adj: np.ndarray,
        max_depth: int | None = None,
        min_depth: int | None = None,
    ) -> set:
        d = adj.shape[0]
        min_allowed = 1 if min_depth is None else min_depth
        max_allowed = (d - 1) if max_depth is None else max_depth
        if max_allowed < min_allowed:
            return set()

        pairs: set[tuple[int, int]] = set()
        for source in range(d):
            stack: list[tuple[int, tuple[int, ...]]] = [(source, (source,))]
            while stack:
                node, path = stack.pop()
                depth = len(path) - 1
                if depth >= max_allowed:
                    continue

                for child in np.flatnonzero(adj[node]):
                    child = int(child)
                    if child in path:
                        continue

                    next_depth = depth + 1
                    if next_depth >= min_allowed:
                        pairs.add((source, child))

                    if next_depth < max_allowed:
                        stack.append((child, path + (child,)))
        return pairs

    def _spurious_effects(self, graph: np.ndarray, reference: np.ndarray | None = None) -> List[tuple]:
        ref = self.ground_truth if reference is None else reference
        ref_reachable = self._reachable_pairs(ref, self.max_path_length, self.min_path_length)
        est_reachable = self._reachable_pairs(graph, self.max_path_length, self.min_path_length)
        return sorted(est_reachable - ref_reachable)

    def _correct_effects(self, graph: np.ndarray, reference: np.ndarray | None = None) -> List[tuple]:
        ref = self.ground_truth if reference is None else reference
        ref_reachable = self._reachable_pairs(ref, self.max_path_length, self.min_path_length)
        est_reachable = self._reachable_pairs(graph, self.max_path_length, self.min_path_length)
        return sorted(est_reachable & ref_reachable)

    def _missing_effects(self, graph: np.ndarray, reference: np.ndarray | None = None) -> List[tuple]:
        ref = self.ground_truth if reference is None else reference
        ref_reachable = self._reachable_pairs(ref, self.max_path_length, self.min_path_length)
        est_reachable = self._reachable_pairs(graph, self.max_path_length, self.min_path_length)
        return sorted(ref_reachable - est_reachable)

    def _spurious_direct_edges(self, graph: np.ndarray, reference: np.ndarray | None = None) -> List[tuple[int, int]]:
        ref = self.ground_truth if reference is None else reference
        est_direct = {
            (int(source), int(target))
            for source, target in np.argwhere(np.asarray(graph) != 0)
        }
        ref_direct = {
            (int(source), int(target))
            for source, target in np.argwhere(ref != 0)
        }
        return sorted(est_direct - ref_direct)

    def _missing_direct_edges(self, graph: np.ndarray, reference: np.ndarray | None = None) -> List[tuple[int, int]]:
        ref = self.ground_truth if reference is None else reference
        est_direct = {
            (int(source), int(target))
            for source, target in np.argwhere(np.asarray(graph) != 0)
        }
        ref_direct = {
            (int(source), int(target))
            for source, target in np.argwhere(ref != 0)
        }
        return sorted(ref_direct - est_direct)

    @staticmethod
    def _bounded_path_exists(
        adj: np.ndarray,
        source: int,
        target: int,
        min_depth: int | None = None,
        max_depth: int | None = None,
    ) -> bool:
        min_allowed = 1 if min_depth is None else min_depth
        max_allowed = (adj.shape[0] - 1) if max_depth is None else max_depth
        if max_allowed < min_allowed:
            return False

        stack: list[tuple[int, tuple[int, ...]]] = [(source, (source,))]
        while stack:
            node, path = stack.pop()
            depth = len(path) - 1
            if depth >= max_allowed:
                continue
            for child in np.flatnonzero(adj[node]):
                child = int(child)
                if child in path:
                    continue
                new_depth = depth + 1
                if child == target:
                    if min_allowed <= new_depth <= max_allowed:
                        return True
                    continue
                if new_depth < max_allowed:
                    stack.append((child, path + (child,)))
        return False

    def _path_chain_is_satisfied(
        self,
        graph: np.ndarray,
        chain: tuple[int, tuple[int, ...], int],
    ) -> bool:
        source, mediators, target = chain
        nodes = (source, *mediators, target)
        for start, end in zip(nodes[:-1], nodes[1:]):
            if not self._bounded_path_exists(
                graph,
                start,
                end,
                min_depth=self.path_min_segment_length,
                max_depth=self.path_max_segment_length,
            ):
                return False
        return True

    def _enumerate_path_chains(
        self,
        reference: np.ndarray | None = None,
    ) -> List[tuple[int, tuple[int, ...], int]]:
        ref = self.ground_truth if reference is None else reference
        d = ref.shape[0]
        min_total_length = max(2, 1 if self.min_path_length is None else self.min_path_length)
        max_total_length = (d - 1) if self.max_path_length is None else self.max_path_length
        if max_total_length < min_total_length:
            return []

        chains: set[tuple[int, tuple[int, ...], int]] = set()
        for source in range(d):
            stack: list[tuple[int, tuple[int, ...]]] = [(source, (source,))]
            while stack:
                node, path = stack.pop()
                depth = len(path) - 1
                if depth >= max_total_length:
                    continue
                for child in np.flatnonzero(ref[node]):
                    child = int(child)
                    if child in path:
                        continue
                    new_path = path + (child,)
                    new_depth = len(new_path) - 1
                    mediator_count = len(new_path) - 2
                    if (
                        mediator_count > 0
                        and new_depth >= min_total_length
                        and (self.max_mediators is None or mediator_count <= self.max_mediators)
                    ):
                        chains.add((new_path[0], new_path[1:-1], new_path[-1]))
                    if new_depth < max_total_length:
                        stack.append((child, new_path))

        return sorted(chains)

    def _missing_path_chains(
        self,
        graph: np.ndarray,
        reference: np.ndarray | None = None,
    ) -> List[tuple[int, tuple[int, ...], int]]:
        ref = self.ground_truth if reference is None else reference
        return [
            chain
            for chain in self._enumerate_path_chains(reference=ref)
            if not self._path_chain_is_satisfied(graph, chain)
        ]

    def _path_penalty(
        self,
        chain: tuple[int, tuple[int, ...], int],
    ) -> PathThroughMediatorPenalty:
        source, mediators, target = chain
        if self.path_forbid_direct_edge is None:
            # We look at believed graph (what expert thinks is true)
            forbid_direct_edge = bool(self.believed_graph[source, target] == 0)
        else:
            forbid_direct_edge = self.path_forbid_direct_edge

        return PathThroughMediatorPenalty(
            source=source,
            target=target,
            mediators=list(mediators),
            coeff=self.penalty_coeff,
            tau=self.path_tau,
            min_segment_length=self.path_min_segment_length,
            max_segment_length=self.path_max_segment_length,
            forbid_direct_edge=forbid_direct_edge,
            direct_edge_beta=self.path_direct_edge_beta,
        )

    def _ig_penalty(self, pair: tuple) -> IntegratedGradientsPenalty:
        i, j = pair
        target = float(self._total_effect[i, j])  # type: ignore[index]
        return IntegratedGradientsPenalty(
            pairs=[pair],
            target_effects={pair: target},
            coeff=self.penalty_coeff,
        )

    def _cluster_penalty(
        self,
        kind: str,
        source_cluster: List[int],
        target_cluster: List[int],
    ) -> Penalty:
        if kind == "spurious":
            return NoClusterCausalEffectPenalty(
                source_cluster=source_cluster,
                target_cluster=target_cluster,
                coeff=self.penalty_coeff,
            )
        return HasClusterCausalEffectPenalty(
            source_cluster=source_cluster,
            target_cluster=target_cluster,
            coeff=self.penalty_coeff,
        )

    def _sample_binary_pair_feedback(
        self,
        pair: tuple,
        kind: str,
    ) -> tuple[Penalty | None, bool]:
        if kind == "spurious":
            return NoCausalEffectPenalty(
                pairs=[pair],
                coeff=self.penalty_coeff,
                tau=self.no_effect_tau,
                alpha=self.no_effect_alpha,
            ), True

        if kind == "missing":
            return HasCausalEffectPenalty(
                pairs=[pair],
                coeff=self.penalty_coeff,
                tau=self.positive_tau,
                alpha=self.positive_alpha,
            ), True

        return None, False

    def _sample_binary_edge_pair_feedback(
        self,
        pair: tuple[int, int],
        kind: str,
    ) -> Penalty | None:
        if kind == "spurious":
            return EdgeAbsencePenalty(
                edges=[pair],
                coeff=self.penalty_coeff,
            )

        if kind == "missing":
            return EdgeExistencePenalty(
                edges=[pair],
                coeff=self.penalty_coeff,
                tau=self.positive_tau,
            )

        return None

    def _binary_penalty_matches_truth(
        self,
        pair: tuple,
        kind: str,
        reference: np.ndarray | None = None,
    ) -> bool:
        if reference is None:
            reference = self.ground_truth
        penalty, _ = self._sample_binary_pair_feedback(pair, kind)
        if penalty is None:
            return False
        belief_reference = self._truth_weights if reference is self.ground_truth and self._truth_weights is not None else reference
        return bool(penalty.is_satisfied(belief_reference))

    def _binary_edge_penalty_matches_truth(
        self,
        pair: tuple[int, int],
        kind: str,
        reference: np.ndarray | None = None,
    ) -> bool:
        if reference is None:
            reference = self.ground_truth
        penalty = self._sample_binary_edge_pair_feedback(pair, kind)
        if penalty is None:
            return False
        return bool(penalty.is_satisfied(reference))

    def _wrong_ig_penalty(
        self,
        pair: tuple[int, int],
        kind: str,
    ) -> IntegratedGradientsPenalty:
        if self._total_effect is not None:
            d = self._total_effect.shape[0]
            mask = ~np.isclose(self._total_effect, 0.0) & ~np.eye(d, dtype=bool)
            if kind == "missing":
                nonzero = self._total_effect[mask]
                if nonzero.size > 0:
                    target = float(nonzero[int(self._rng.integers(nonzero.size))])
                else:
                    target = 1.0
            else:
                target = 0.0
        else:
            target = 1.0 if kind == "missing" else 0.0

        return IntegratedGradientsPenalty(
            pairs=[pair],
            target_effects={pair: target},
            coeff=self.penalty_coeff,
        )

    def review(
        self,
        graph: np.ndarray,
        excluded_pairs: set[tuple] | None = None,
        excluded_cluster_pairs: set[tuple] | None = None,
        excluded_path_chains: set[tuple[int, tuple[int, ...], int]] | None = None,
        **kwargs: Any,
    ) -> ExpertFeedback:
        """Return one feedback item based on the internal believed graph."""
        del kwargs

        choose_disagree = (self.error_rate > 0.0 and self._rng.random() < self.error_rate)

        penalties: List[Penalty] = []

        path_mode = self.feedback_mode in ("path", "path+binary")
        if path_mode:
            path_candidates = self._missing_path_chains(graph, reference=self.believed_graph)
            if excluded_path_chains:
                path_candidates = [
                    chain for chain in path_candidates
                    if chain not in excluded_path_chains
                ]
            
            agree_pool = []
            disagree_pool = []
            for chain in path_candidates:
                # Does the GT support what the expert thinks is true?
                if self._path_chain_is_satisfied(self.ground_truth, chain):
                    agree_pool.append(chain)
                else:
                    disagree_pool.append(chain)

            chosen_pool = disagree_pool if choose_disagree else agree_pool
            
            if chosen_pool:
                chain = chosen_pool[self._rng.integers(len(chosen_pool))]
                penalties.append(self._path_penalty(chain))
            elif self.feedback_mode == "path":
                fb = ExpertFeedback()
                self._debug_feedback(fb)
                return fb

        if self.feedback_mode == "path":
            fb = ExpertFeedback(penalties=penalties)
            self._debug_feedback(fb)
            return fb

        cluster_mode = self.feedback_mode in ("cluster", "cluster+binary")
        if cluster_mode:
            cluster_candidates = cluster_effect_discrepancies(
                estimated_adj=graph,
                true_adj=self.believed_graph,
                clusters=self._clusters,
                allow_no_causal_effect=self.allow_no_causal_effect,
            )
            if excluded_cluster_pairs:
                cluster_candidates = [
                    (k, s, t)
                    for k, s, t in cluster_candidates
                    if cluster_pair_key(s, t) not in excluded_cluster_pairs
                ]
            
            agree_pool = []
            disagree_pool = []
            for candidate in cluster_candidates:
                cluster_kind, source_cluster, target_cluster = candidate
                pen = self._cluster_penalty(cluster_kind, source_cluster, target_cluster)
                if pen.is_satisfied(self.ground_truth):
                    agree_pool.append(candidate)
                else:
                    disagree_pool.append(candidate)

            chosen_pool = disagree_pool if choose_disagree else agree_pool

            if chosen_pool:
                cluster_kind, source_cluster, target_cluster = chosen_pool[
                    self._rng.integers(len(chosen_pool))
                ]
                penalties.append(
                    self._cluster_penalty(cluster_kind, source_cluster, target_cluster)
                )
            elif self.feedback_mode == "cluster":
                fb = ExpertFeedback()
                self._debug_feedback(fb)
                return fb

        if self.feedback_mode == "cluster":
            fb = ExpertFeedback(penalties=penalties)
            self._debug_feedback(fb)
            return fb

        if self.feedback_mode == "binary_edge":
            spurious = self._spurious_direct_edges(graph, reference=self.believed_graph) if self.allow_no_causal_effect else []
            missing = self._missing_direct_edges(graph, reference=self.believed_graph)
        else:
            spurious = self._spurious_effects(graph, reference=self.believed_graph) if self.allow_no_causal_effect else []
            missing = self._missing_effects(graph, reference=self.believed_graph)
        
        candidates = [
            ("spurious", pair) for pair in spurious
        ] + [
            ("missing", pair) for pair in missing
        ]

        if excluded_pairs:
            candidates = [
                (kind, pair) for kind, pair in candidates
                if pair not in excluded_pairs
            ]

        agree_pool = []
        disagree_pool = []

        for kind, pair in candidates:
            if self.feedback_mode == "binary_edge":
                agrees = self._binary_edge_penalty_matches_truth(pair, kind, reference=self.ground_truth)
            else:
                agrees = self._binary_penalty_matches_truth(pair, kind, reference=self.ground_truth)
            
            if agrees:
                agree_pool.append((kind, pair))
            else:
                disagree_pool.append((kind, pair))

        chosen_pool = disagree_pool if choose_disagree else agree_pool

        binary_feedback_mode = self.feedback_mode in (
            "binary", "binary_edge", "both", "cluster+binary", "path+binary",
        )

        if chosen_pool:
            kind, pair = chosen_pool[self._rng.integers(len(chosen_pool))]
            # We enforce exactly what the coin flip chose
            agrees_with_gt = not choose_disagree

            if self.feedback_mode == "binary_edge":
                binary_penalty = self._sample_binary_edge_pair_feedback(pair, kind)
                emit_ig = False
            else:
                binary_penalty, emit_ig = self._sample_binary_pair_feedback(pair, kind)
            
            if binary_penalty is not None and binary_feedback_mode:
                penalties.append(binary_penalty)
            
            if emit_ig and self.feedback_mode in ("ig", "both"):
                if agrees_with_gt:
                    penalties.append(self._ig_penalty(pair))
                else:
                    penalties.append(self._wrong_ig_penalty(pair, kind))

        if not penalties:
            fb = ExpertFeedback()
            self._debug_feedback(fb)
            return fb

        fb = ExpertFeedback(penalties=penalties)
        self._debug_feedback(fb)
        return fb


# ---------------------------------------------------------------------------
# Unified simulated expert
# ---------------------------------------------------------------------------
class Expert(GroundTruthExpert):
    """Simulated expert with an optional output-noise filter."""


# ---------------------------------------------------------------------------
# Compatibility wrappers
# ---------------------------------------------------------------------------
class OracleExpert(Expert):
    """Compatibility wrapper for a noiseless :class:`Expert`."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        if "error_rate" in kwargs and kwargs["error_rate"] not in (0, 0.0):
            raise ValueError("OracleExpert requires error_rate=0.0")
        kwargs["error_rate"] = 0.0
        kwargs["belief_error_rate"] = 0.0
        super().__init__(*args, **kwargs)


class ImperfectExpert(Expert):
    """Compatibility wrapper for a structurally imperfect :class:`Expert`."""

    def __init__(self, *args: Any, error_rate: float = 0.2, belief_error_rate: float = 0.2, **kwargs: Any) -> None:
        if "error_rate" in kwargs:
            error_rate = kwargs.pop("error_rate")
        if "belief_error_rate" in kwargs:
            belief_error_rate = kwargs.pop("belief_error_rate")
        kwargs["error_rate"] = error_rate
        kwargs["belief_error_rate"] = error_rate # belief_error_rate  if error_rate > 0.0 else 0.0
        super().__init__(*args, **kwargs)