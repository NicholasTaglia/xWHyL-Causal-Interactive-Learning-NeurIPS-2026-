"""Baseline interface and prior-edge utilities for non-explanatory causal discovery.

This module defines:

* ``BaselineLearner`` — the ABC every baseline implements. The contract is
  intentionally narrow: ``fit(data, prior=None)`` returns a binary adjacency
  matrix. Baselines that ignore prior knowledge set
  ``accepts_constraints = False``; those that consume it set it to ``True`` and
  use the ``PriorEdges`` they receive during search.

* ``PriorEdges`` — a frozen dataclass holding ``required`` and ``forbidden``
  edge sets, plus helpers to score how many of each are satisfied by a
  learned adjacency.

* ``BaselineRegistry`` — a ``@register`` decorator and ``create(name, **kwargs)``
  factory that mirrors the LearnerFactory pattern used elsewhere in the repo.

* ``sample_prior_edges_from_expert`` — queries the same ``Expert`` object the
  main interactive loop uses, against an empty graph, and converts the
  HasCausalEffect / NoCausalEffect penalties it produces into edge-level
  required / forbidden constraints. Cluster and path penalties are skipped
  because the baseline interface here is edge-level only.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import Any, Callable, ClassVar

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Edge-level prior knowledge
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PriorEdges:
    """Edge-level prior knowledge: required and forbidden directed edges.

    Indices reference columns of the data DataFrame in their natural order.
    """

    required: frozenset[tuple[int, int]] = frozenset()
    forbidden: frozenset[tuple[int, int]] = frozenset()

    @property
    def n_required(self) -> int:
        return len(self.required)

    @property
    def n_forbidden(self) -> int:
        return len(self.forbidden)

    @property
    def n_total(self) -> int:
        return self.n_required + self.n_forbidden

    def required_satisfied(self, adj: np.ndarray) -> int:
        return sum(1 for (i, j) in self.required if adj[i, j] != 0)

    def forbidden_satisfied(self, adj: np.ndarray) -> int:
        return sum(1 for (i, j) in self.forbidden if adj[i, j] == 0)

    def satisfaction_summary(self, adj: np.ndarray) -> dict[str, Any]:
        n_req, n_for = self.n_required, self.n_forbidden
        req_sat = self.required_satisfied(adj)
        for_sat = self.forbidden_satisfied(adj)
        total = n_req + n_for
        total_sat = req_sat + for_sat
        return {
            "n_required": n_req,
            "n_forbidden": n_for,
            "n_total": total,
            "required_satisfied": req_sat,
            "forbidden_satisfied": for_sat,
            "total_satisfied": total_sat,
            "required_satisfaction_rate": (req_sat / n_req) if n_req else None,
            "forbidden_satisfaction_rate": (for_sat / n_for) if n_for else None,
            "total_satisfaction_rate": (total_sat / total) if total else None,
        }

    def to_dict(self) -> dict[str, list[list[int]]]:
        return {
            "required": sorted([list(e) for e in self.required]),
            "forbidden": sorted([list(e) for e in self.forbidden]),
        }


# ---------------------------------------------------------------------------
# Sampling priors from the Expert used in the main loop
# ---------------------------------------------------------------------------
def sample_prior_edges_from_expert(
    expert: Any,
    n_edges: int,
    n_nodes: int,
    max_attempts_factor: int = 20,
    only_positive: bool = False,
) -> PriorEdges:
    """Query ``expert.review`` against an empty graph to harvest prior edges.
 
    Each call to ``expert.review`` returns a Feedback object whose
    ``.penalties`` list contains penalty objects with a ``.pairs`` attribute
    of ``(source, target)`` indices. We map ``HasCausalEffect``-family
    penalties (and ``PathThroughMediator``) to required edges, and
    ``NoCausalEffect``-family penalties to forbidden edges. The candidate
    graph passed in is identically zero so the expert's response reflects its
    belief about which edges should / shouldn't exist regardless of any
    learned candidate.
 
    The same expert object is shared with the main interactive loop, so
    ``error_rate``, ``feedback_mode``, etc. control accuracy in exactly the
    same way as the rest of the experiments.
 
    Parameters
    ----------
    only_positive : bool, default False
        If True, skip ``NoCausalEffect``-family penalties entirely so that
        the returned ``PriorEdges`` contains only required edges (no
        forbidden ones). This is intended for baselines like LGES whose
        prior-knowledge interface accepts only required edges; using this
        flag ensures those baselines get exactly ``n_edges`` *usable*
        constraints rather than ``n_edges`` constraints with the forbidden
        half silently dropped at fit time. Negative penalties contribute
        to neither ``required`` nor ``forbidden`` and are also not added
        to the internal "reviewed" set, so the expert continues offering
        new edge-level feedback until it produces ``n_edges`` positive
        ones (or genuinely runs out).
    """
    if n_edges <= 0:
        return PriorEdges()
 
    empty_graph = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    required: set[tuple[int, int]] = set()
    forbidden: set[tuple[int, int]] = set()
    reviewed_pairs: set[tuple[int, int]] = set()
 
    max_attempts = max(n_edges * max_attempts_factor, 50)
    attempts = 0
    while (len(required) + len(forbidden)) < n_edges and attempts < max_attempts:
        attempts += 1
        try:
            feedback = expert.review(
                empty_graph,
                excluded_pairs=set(reviewed_pairs),
                excluded_cluster_pairs=set(),
                excluded_path_chains=set(),
            )
        except TypeError:
            # Older Expert signatures without exclusion sets
            feedback = expert.review(empty_graph)
 
        penalties = list(getattr(feedback, "penalties", []) or [])
        if not penalties:
            break
 
        progressed = False
        for penalty in penalties:
            pairs = getattr(penalty, "pairs", None)
            if not pairs:
                continue
            family = type(penalty).__name__
            for src, tgt in pairs:
                pair = (int(src), int(tgt))
                if pair in reviewed_pairs:
                    continue
                reviewed_pairs.add(pair)
                if "Has" in family or "Path" in family:
                    required.add(pair)
                    progressed = True
                elif "No" in family:
                    forbidden.add(pair)
                    progressed = True
                if (len(required) + len(forbidden)) >= n_edges:
                    break
            if (len(required) + len(forbidden)) >= n_edges:
                break
 
        if not progressed:
            # Expert ran out of edge-level feedback (possibly only cluster
            # / path penalties remain).
            break
 
    return PriorEdges(required=frozenset(required), forbidden=frozenset(forbidden))


# ---------------------------------------------------------------------------
# Baseline interface
# ---------------------------------------------------------------------------
class BaselineLearner(abc.ABC):
    """Abstract baseline. Returns a binary {0, 1} adjacency from ``fit``.

    Subclasses must:
      * set the class variable ``accepts_constraints`` (True iff they
        consume the ``PriorEdges`` argument during search);
      * implement ``fit(data, prior=None) -> np.ndarray``.

    The class attribute ``name`` is set automatically by
    ``BaselineRegistry.register`` and must match the registry key.
    """

    name: ClassVar[str] = ""
    accepts_constraints: ClassVar[bool] = False

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = dict(kwargs)

    @abc.abstractmethod
    def fit(
        self,
        data: pd.DataFrame,
        prior: PriorEdges | None = None,
    ) -> np.ndarray:
        """Fit and return a binary (n_nodes, n_nodes) adjacency.

        ``adj[i, j] == 1`` denotes a directed edge ``i -> j``.
        Undirected / bidirected edges are dropped (treated as absent).
        Baselines with ``accepts_constraints == False`` must ignore ``prior``.
        """


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
class BaselineRegistry:
    """Registry of baseline classes keyed by short name."""

    _registry: ClassVar[dict[str, type[BaselineLearner]]] = {}

    @classmethod
    def register(
        cls, name: str
    ) -> Callable[[type[BaselineLearner]], type[BaselineLearner]]:
        def decorator(klass: type[BaselineLearner]) -> type[BaselineLearner]:
            if not issubclass(klass, BaselineLearner):
                raise TypeError(f"{klass.__name__} must subclass BaselineLearner")
            klass.name = name
            cls._registry[name] = klass
            return klass

        return decorator

    @classmethod
    def create(cls, name: str, **kwargs: Any) -> BaselineLearner:
        if name not in cls._registry:
            raise KeyError(
                f"Unknown baseline {name!r}. Available: {sorted(cls._registry)}"
            )
        return cls._registry[name](**kwargs)

    @classmethod
    def list_baselines(cls) -> list[str]:
        return sorted(cls._registry)

    @classmethod
    def accepts_constraints(cls, name: str) -> bool:
        return cls._registry[name].accepts_constraints
