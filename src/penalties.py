"""
Generic penalty interface for causal structure learning.

Provides an algorithm-agnostic :class:`Penalty` base class that any
structure-learning backend can accept.  Algorithm-specific subclasses
(e.g. :class:`~structure_learners.dagma_penalties.DagmaPenalty`) extend
this with the concrete NumPy / Torch interfaces required by their
optimisation loops.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Optional, Tuple

import numpy as np


__all__ = [
    "Penalty",
    "NoCausalEffectPenalty",
    "HasCausalEffectPenalty",
    "IntegratedGradientsPenalty",
    "NoClusterCausalEffectPenalty",
    "HasClusterCausalEffectPenalty",
    "PathThroughMediatorPenalty",
]


class Penalty(ABC):
    r"""Algorithm-agnostic base class for structure-learning penalties.

    Every penalty carries a scalar ``coeff`` that multiplies the raw
    penalty value, and optionally receives the dataset via
    :meth:`set_data`.

    Subclasses must implement :meth:`value` which returns a scalar
    penalty given the current adjacency matrix (as a numpy array).

    Parameters
    ----------
    coeff : float
        Scalar coefficient :math:`\lambda` that multiplies the raw
        penalty value.
    """

    def __init__(self, coeff: float = 1.0) -> None:
        self.coeff = coeff

    @abstractmethod
    def value(self, W: np.ndarray) -> float:
        """Return the *unweighted* penalty value given adjacency matrix *W*.

        Parameters
        ----------
        W : np.ndarray
            :math:`(d,d)` (weighted) adjacency matrix.

        Returns
        -------
        float
        """
        ...

    def weighted_value(self, W: np.ndarray) -> float:
        """Return ``coeff * value(W)``."""
        return self.coeff * self.value(W)

    def describe(self, column_names: Optional[List[str]] = None) -> str:
        """Return a human-readable description of this penalty.

        Parameters
        ----------
        column_names : list of str, optional
            Variable names corresponding to matrix indices.  When
            provided, descriptions use names instead of integer indices.

        Returns
        -------
        str
        """
        return f"{type(self).__name__}(coeff={self.coeff})"

    def is_satisfied(self, W: np.ndarray, threshold: float = 1e-4) -> bool:
        """Check whether this penalty's constraint is satisfied.

        A penalty is "satisfied" when the learned graph *W* already
        respects the structural constraint that the penalty encodes,
        so that further optimisation pressure is unnecessary.

        The base implementation considers the penalty satisfied when
        its unweighted value is below *threshold*.  Subclasses should
        override this with semantically appropriate checks.

        Parameters
        ----------
        W : np.ndarray
            :math:`(d,d)` (weighted) adjacency matrix.
        threshold : float
            Tolerance for declaring the constraint met (default ``1e-4``).

        Returns
        -------
        bool
        """
        return self.value(W) < threshold

    def set_data(self, X: np.ndarray) -> None:
        """Optionally receive the dataset for data-dependent penalties.

        Parameters
        ----------
        X : np.ndarray
            :math:`(n,d)` data matrix.
        """
        self._X = X


class NoCausalEffectPenalty(Penalty):
    r"""Penalise the total causal effect between specified variable pairs.

    In a linear SCM :math:`X = W^\top X + \varepsilon`, the total causal
    effect of variable *i* on variable *j* is the :math:`(i,j)` entry of
    :math:`(I - W)^{-1}`.  This penalty drives selected entries towards
    zero, encoding the constraint *"X should not be the reason for Y"*.

    By default this uses a softplus hinge on the total-effect magnitude:

    .. math::
        \sum_{(i,j) \in \mathcal{C}} \frac{1}{\alpha}
        \log\bigl(1 + e^{\,\alpha\,(|T_{ij}| - \tau)}\bigr)

    where :math:`T = (I - W)^{-1}`.

    This penalises only effects whose magnitude exceeds the tolerance
    :math:`\tau`, making it the natural complement of
    :class:`HasCausalEffectPenalty`.

    For backward compatibility, ``mode="squared"`` retains the old
    penalty:

    .. math::
        \sum_{(i,j) \in \mathcal{C}} T_{ij}^{2}

    This is an algorithm-agnostic penalty that only requires a numpy
    adjacency matrix.  Algorithm-specific subclasses (e.g.
    :class:`~structure_learners.dagma_penalties.TotalCausalEffectPenalty`)
    may extend it with gradient or autograd support.

    Parameters
    ----------
    pairs : list of (int, int)
        Variable pairs ``(i, j)`` whose total causal effect
        :math:`i \to j` should be driven to zero.
    coeff : float
        Penalty coefficient :math:`\lambda`.
    tau : float
        Maximum allowed magnitude of the total effect in hinge mode
        (default ``0.2``).
    alpha : float
        Sharpness of the softplus transition in hinge mode (default
        ``20.0``).
    mode : {"hinge", "squared"}
        Penalty shape. ``"hinge"`` is the default and ``"squared"``
        preserves the previous behaviour.
    eps : float
        Small constant added to the diagonal before inversion for
        numerical stability (default ``1e-8``).
    """

    def __init__(
        self,
        pairs: List[Tuple[int, int]],
        coeff: float = 1.0,
        tau: float = 0.2,
        alpha: float = 20.0,
        mode: str = "hinge",
        eps: float = 1e-8,
    ) -> None:
        super().__init__(coeff)
        if mode not in {"hinge", "squared"}:
            raise ValueError("mode must be 'hinge' or 'squared'.")
        self.pairs = pairs
        self.tau = tau
        self.alpha = alpha
        self.mode = mode
        self.eps = eps
        self._rows: Optional[np.ndarray] = None
        self._cols: Optional[np.ndarray] = None

    def _indices(self) -> Tuple[np.ndarray, np.ndarray]:
        if self._rows is None:
            rows, cols = zip(*self.pairs)
            self._rows = np.array(rows)
            self._cols = np.array(cols)
        return self._rows, self._cols

    @staticmethod
    def _total_effect(W: np.ndarray, eps: float) -> np.ndarray:
        """Compute :math:`(I - W)^{-1}`."""
        d = W.shape[0]
        return np.linalg.inv(np.eye(d) - W + eps * np.eye(d))

    @staticmethod
    def _softplus(x: np.ndarray) -> np.ndarray:
        """Numerically stable softplus: log(1 + exp(x))."""
        return np.where(x > 20.0, x, np.log1p(np.exp(np.clip(x, -50, 20))))

    def value(self, W: np.ndarray) -> float:
        T = self._total_effect(W, self.eps)
        r, c = self._indices()
        vals = T[r, c]
        if self.mode == "squared":
            return float((vals ** 2).sum())
        z = self.alpha * (np.abs(vals) - self.tau)
        return float((self._softplus(z) / self.alpha).sum())

    def is_satisfied(self, W: np.ndarray, threshold: float = 0.05) -> bool:
        """Satisfied when all total causal effects are below the tolerance."""
        T = self._total_effect(W, self.eps)
        r, c = self._indices()
        eff_threshold = self.tau if self.mode == "hinge" else threshold
        return bool(np.all(np.abs(T[r, c]) < eff_threshold))

    def describe(self, column_names: Optional[List[str]] = None) -> str:
        def _name(idx: int) -> str:
            if column_names is not None and idx < len(column_names):
                return column_names[idx]
            return str(idx)

        pair_strs = [
            f"{_name(i)} -> {_name(j)}" for i, j in self.pairs
        ]
        pairs_desc = ", ".join(pair_strs)
        if self.mode == "squared":
            detail = "squared total effect"
        else:
            detail = f"softplus hinge above tau={self.tau}"
        return (
            f"No causal effect: penalise total effect for [{pairs_desc}] "
            f"(coeff={self.coeff}, mode={self.mode}, {detail})"
        )


class HasCausalEffectPenalty(Penalty):
    r"""Penalise the *absence* of a total causal effect between variable pairs.

    Encourages :math:`|(I-W)^{-1}_{ij}|` to be at least :math:`\tau` using
    a **softplus hinge**:

    .. math::
        \sum_{(i,j) \in \mathcal{C}} \frac{1}{\alpha}
        \log\bigl(1 + e^{\,\alpha\,(\tau - |T_{ij}|)}\bigr)

    where :math:`T = (I - W)^{-1}`.

    This is a smooth, always-positive relaxation of the hard hinge
    :math:`\max(0, \tau - |T_{ij}|)`.  Unlike the hard hinge it has
    a non-zero gradient everywhere (no dead zone), and unlike an
    inverse-squared or log-barrier formulation it stays bounded and
    cannot go negative.

    * When :math:`|T_{ij}| \ll \tau` the penalty is
      :math:`\approx \tau - |T_{ij}|` (linear push).
    * When :math:`|T_{ij}| \gg \tau` the penalty decays
      exponentially towards zero but never reaches it.
    * The sharpness parameter :math:`\alpha` controls the width
      of the smooth transition region around :math:`\tau`.

    Parameters
    ----------
    pairs : list of (int, int)
        Variable pairs ``(i, j)`` whose total causal effect
        :math:`i \to j` should be encouraged.
    coeff : float
        Penalty coefficient :math:`\lambda`.
    tau : float
        Target minimum magnitude of the total effect (default ``0.1``).
    alpha : float
        Sharpness of the softplus transition (default ``10.0``).
        Larger values make it closer to a hard hinge.
    eps : float
        Small constant added to the diagonal before inversion for
        numerical stability (default ``1e-8``).
    """

    def __init__(
        self,
        pairs: List[Tuple[int, int]],
        coeff: float = 1.0,
        tau: float = 0.1,
        alpha: float = 10.0,
        eps: float = 1e-8,
    ) -> None:
        super().__init__(coeff)
        self.pairs = pairs
        self.tau = tau
        self.alpha = alpha
        self.eps = eps
        self._rows: Optional[np.ndarray] = None
        self._cols: Optional[np.ndarray] = None

    def _indices(self) -> Tuple[np.ndarray, np.ndarray]:
        if self._rows is None:
            rows, cols = zip(*self.pairs)
            self._rows = np.array(rows)
            self._cols = np.array(cols)
        return self._rows, self._cols

    @staticmethod
    def _total_effect(W: np.ndarray, eps: float) -> np.ndarray:
        """Compute :math:`(I - W)^{-1}`."""
        d = W.shape[0]
        return np.linalg.inv(np.eye(d) - W + eps * np.eye(d))

    @staticmethod
    def _softplus(x: np.ndarray) -> np.ndarray:
        """Numerically stable softplus: log(1 + exp(x))."""
        return np.where(x > 20.0, x, np.log1p(np.exp(np.clip(x, -50, 20))))

    def value(self, W: np.ndarray) -> float:
        T = self._total_effect(W, self.eps)
        r, c = self._indices()
        t_vals = T[r, c]
        # softplus(alpha * (tau - |T|)) / alpha
        z = self.alpha * (self.tau - np.abs(t_vals))
        return float((self._softplus(z) / self.alpha).sum())

    def is_satisfied(self, W: np.ndarray, threshold: float = 0.05) -> bool:
        """Satisfied when all total causal effects reach at least *tau*."""
        T = self._total_effect(W, self.eps)
        r, c = self._indices()
        return bool(np.all(np.abs(T[r, c]) >= self.tau))

    def describe(self, column_names: Optional[List[str]] = None) -> str:
        def _name(idx: int) -> str:
            if column_names is not None and idx < len(column_names):
                return column_names[idx]
            return str(idx)

        pair_strs = [
            f"{_name(i)} -> {_name(j)}" for i, j in self.pairs
        ]
        pairs_desc = ", ".join(pair_strs)
        return (
            f"Has causal effect: encourage total effect for [{pairs_desc}] "
            f"(coeff={self.coeff}, tau={self.tau})"
        )


class IntegratedGradientsPenalty(Penalty):
    r"""Match the learner's total causal effects to expert-provided targets.

    For a linear SCM the integrated gradient of output *j* w.r.t.
    input *i* along a straight-line path from the zero baseline equals
    the total causal effect :math:`T_{ij} = [(I-W)^{-1}]_{ij}`.
    This penalty drives selected entries towards expert-specified
    target values:

    .. math::
        \sum_{(i,j) \in \mathcal{S}} \bigl(T_{ij} - T_{ij}^{\text{true}}\bigr)^2

    Parameters
    ----------
    pairs : list of (int, int)
        Variable pairs ``(i, j)`` whose total causal effect should be
        matched to the target values.
    target_effects : dict mapping (int, int) -> float
        Expert-provided ground-truth total causal effects for each pair.
    coeff : float
        Penalty coefficient.
    eps : float
        Small constant added to the diagonal before inversion for
        numerical stability.
    """

    def __init__(
        self,
        pairs: List[Tuple[int, int]],
        target_effects: dict,
        coeff: float = 1.0,
        eps: float = 1e-8,
    ) -> None:
        super().__init__(coeff)
        self.pairs = pairs
        self.target_effects = target_effects
        self.eps = eps
        self._rows: Optional[np.ndarray] = None
        self._cols: Optional[np.ndarray] = None
        self._targets: Optional[np.ndarray] = None

    def _indices(self) -> Tuple[np.ndarray, np.ndarray]:
        if self._rows is None:
            rows, cols = zip(*self.pairs)
            self._rows = np.array(rows)
            self._cols = np.array(cols)
        return self._rows, self._cols

    def _target_array(self) -> np.ndarray:
        if self._targets is None:
            self._targets = np.array([self.target_effects[p] for p in self.pairs])
        return self._targets

    @staticmethod
    def _total_effect(W: np.ndarray, eps: float) -> np.ndarray:
        d = W.shape[0]
        return np.linalg.inv(np.eye(d) - W + eps * np.eye(d))

    def value(self, W: np.ndarray) -> float:
        T = self._total_effect(W, self.eps)
        r, c = self._indices()
        targets = self._target_array()
        residuals = T[r, c] - targets
        return float((residuals ** 2).sum())

    def is_satisfied(self, W: np.ndarray, threshold: float = 0.05) -> bool:
        """Satisfied when all total effects are within *threshold* of targets."""
        T = self._total_effect(W, self.eps)
        r, c = self._indices()
        targets = self._target_array()
        return bool(np.all(np.abs(T[r, c] - targets) < threshold))

    def describe(self, column_names: Optional[List[str]] = None) -> str:
        def _name(idx: int) -> str:
            if column_names is not None and idx < len(column_names):
                return column_names[idx]
            return str(idx)

        parts = []
        for (i, j) in self.pairs:
            t = self.target_effects[(i, j)]
            parts.append(f"{_name(i)}->{_name(j)} target={t:.3f}")
        pairs_desc = ", ".join(parts)
        return (
            f"Integrated gradients: match total effect for [{pairs_desc}] "
            f"(coeff={self.coeff})"
        )


class NoClusterCausalEffectPenalty(Penalty):
    r"""Penalise total causal influence from one cluster to another.

    For source cluster :math:`\mathcal{A}` and target cluster
    :math:`\mathcal{B}`, penalise the sum of squared total effects:

    .. math::
        \sum_{i \in \mathcal{A}} \sum_{j \in \mathcal{B}} T_{ij}^2,
        \qquad T = (I-W)^{-1}
    """

    def __init__(
        self,
        source_cluster: List[int],
        target_cluster: List[int],
        coeff: float = 1.0,
        eps: float = 1e-8,
    ) -> None:
        super().__init__(coeff)
        self.source_cluster = source_cluster
        self.target_cluster = target_cluster
        self.eps = eps
        self._rows: Optional[np.ndarray] = None
        self._cols: Optional[np.ndarray] = None

    def _indices(self) -> Tuple[np.ndarray, np.ndarray]:
        if self._rows is None:
            rows = []
            cols = []
            for i in self.source_cluster:
                for j in self.target_cluster:
                    rows.append(i)
                    cols.append(j)
            self._rows = np.array(rows)
            self._cols = np.array(cols)
        return self._rows, self._cols

    @staticmethod
    def _total_effect(W: np.ndarray, eps: float) -> np.ndarray:
        d = W.shape[0]
        return np.linalg.inv(np.eye(d) - W + eps * np.eye(d))

    def value(self, W: np.ndarray) -> float:
        T = self._total_effect(W, self.eps)
        r, c = self._indices()
        return float((T[r, c] ** 2).sum())

    def is_satisfied(self, W: np.ndarray, threshold: float = 0.05) -> bool:
        """Satisfied when all cross-cluster total effects are near zero."""
        T = self._total_effect(W, self.eps)
        r, c = self._indices()
        return bool(np.all(np.abs(T[r, c]) < threshold))

    def describe(self, column_names: Optional[List[str]] = None) -> str:
        def _name(idx: int) -> str:
            if column_names is not None and idx < len(column_names):
                return column_names[idx]
            return str(idx)

        source_names = ", ".join(_name(i) for i in self.source_cluster)
        target_names = ", ".join(_name(j) for j in self.target_cluster)
        return (
            "No cluster causal effect: penalise total effect from "
            f"[{source_names}] to [{target_names}] (coeff={self.coeff})"
        )


class HasClusterCausalEffectPenalty(Penalty):
    r"""Penalise the absence of causal influence between two clusters.

    Uses a softplus-hinge on a smooth witness statistic over the
    cross-cluster total effect block. Let

    .. math::
        v_{ij} = |T_{ij}|,
        \qquad (i, j) \in \mathcal{A} \times \mathcal{B}

    and define the smooth-max witness statistic

    .. math::
        S = v_{\max} + \frac{1}{\alpha}
        \log\left(\frac{1}{|\mathcal{A}||\mathcal{B}|}
        \sum_{i \in \mathcal{A}}\sum_{j \in \mathcal{B}}
        e^{\alpha (v_{ij} - v_{\max})}\right)

    .. math::
        \frac{1}{\alpha}\log\bigl(1 + e^{\alpha(\tau - S)}\bigr)

    This matches the existential semantics of cluster feedback:
    some node in the source cluster should influence some node in the
    target cluster, rather than encouraging the whole cross-cluster
    block simultaneously.
    """

    def __init__(
        self,
        source_cluster: List[int],
        target_cluster: List[int],
        coeff: float = 1.0,
        tau: float = 0.1,
        alpha: float = 10.0,
        eps: float = 1e-8,
    ) -> None:
        super().__init__(coeff)
        self.source_cluster = source_cluster
        self.target_cluster = target_cluster
        self.tau = tau
        self.alpha = alpha
        self.eps = eps
        self._rows: Optional[np.ndarray] = None
        self._cols: Optional[np.ndarray] = None

    def _indices(self) -> Tuple[np.ndarray, np.ndarray]:
        if self._rows is None:
            rows = []
            cols = []
            for i in self.source_cluster:
                for j in self.target_cluster:
                    rows.append(i)
                    cols.append(j)
            self._rows = np.array(rows)
            self._cols = np.array(cols)
        return self._rows, self._cols

    @staticmethod
    def _total_effect(W: np.ndarray, eps: float) -> np.ndarray:
        d = W.shape[0]
        return np.linalg.inv(np.eye(d) - W + eps * np.eye(d))

    @staticmethod
    def _softplus(x: np.ndarray) -> np.ndarray:
        return np.where(x > 20.0, x, np.log1p(np.exp(np.clip(x, -50, 20))))

    def _smooth_witness(self, vals: np.ndarray) -> float:
        abs_vals = np.abs(vals)
        vmax = float(np.max(abs_vals))
        shifted = self.alpha * (abs_vals - vmax)
        return float(vmax + np.log(np.mean(np.exp(shifted))) / self.alpha)

    def value(self, W: np.ndarray) -> float:
        T = self._total_effect(W, self.eps)
        r, c = self._indices()
        vals = T[r, c]
        witness = self._smooth_witness(vals)
        z = self.alpha * (self.tau - witness)
        return float(self._softplus(np.array([z]))[0] / self.alpha)

    def is_satisfied(self, W: np.ndarray, threshold: float = 0.05) -> bool:
        """Satisfied when the smooth-max witness statistic reaches *tau*."""
        T = self._total_effect(W, self.eps)
        r, c = self._indices()
        vals = T[r, c]
        witness = self._smooth_witness(vals)
        return witness >= self.tau

    def describe(self, column_names: Optional[List[str]] = None) -> str:
        def _name(idx: int) -> str:
            if column_names is not None and idx < len(column_names):
                return column_names[idx]
            return str(idx)

        source_names = ", ".join(_name(i) for i in self.source_cluster)
        target_names = ", ".join(_name(j) for j in self.target_cluster)
        return (
            "Has cluster causal effect: encourage at least one total effect from "
            f"[{source_names}] to [{target_names}] "
            f"(coeff={self.coeff}, tau={self.tau})"
        )


class PathThroughMediatorPenalty(Penalty):
    r"""Encourage a directed path from *source* to *target* through mediator(s).

    Encodes the constraint "there exists a directed path from *source* to
    *target* that passes through all nodes in *mediators* (in order)".

    The chain is decomposed into segments:

    .. math::
        \text{source} \rightsquigarrow v_1 \rightsquigarrow v_2
        \rightsquigarrow \cdots \rightsquigarrow v_K \rightsquigarrow \text{target}

    For each segment, define the soft reachability:

    .. math::
        R^{(m,L)}_{a,b} = \sum_{\ell=m}^{L} (|W|^\ell)_{a,b}

    The joint chain reachability is the product of segment reachabilities:

    .. math::
        S = R_{x,v_1} \cdot \prod_{k=1}^{K-1} R_{v_k,v_{k+1}} \cdot R_{v_K,y}

    and the penalty uses a squared hinge on :math:`S`:

    .. math::
        \mathcal{P} = [\tau - S]_+^2

    Optionally, the direct edge :math:`W_{x,y}` can be suppressed:

    .. math::
        \mathcal{P}_{\text{full}} = [\tau - S]_+^2
        + \beta \, W_{x,y}^2

    Parameters
    ----------
    source : int
        Index of the source node.
    target : int
        Index of the target node.
    mediators : list of int
        Ordered list of mediator node indices.  The path is enforced as
        ``source -> mediators[0] -> ... -> mediators[-1] -> target``.
    coeff : float
        Penalty coefficient.
    tau : float
        Minimum chain reachability threshold (default ``0.1``).
    min_segment_length : int
        Minimum path length per segment (default ``1``).
        Set to ``2`` to forbid direct edges within each segment.
    max_segment_length : int or None
        Maximum path length per segment.  ``None`` (default) means
        ``d - 1`` (the graph diameter).
    forbid_direct_edge : bool
        If ``True``, add a quadratic penalty on :math:`W_{x,y}` to
        suppress the direct edge from source to target (default ``False``).
    direct_edge_beta : float
        Coefficient for the direct-edge suppression term (default ``1.0``).
    """

    def __init__(
        self,
        source: int,
        target: int,
        mediators: List[int],
        coeff: float = 1.0,
        tau: float = 0.1,
        min_segment_length: int = 1,
        max_segment_length: Optional[int] = None,
        forbid_direct_edge: bool = False,
        direct_edge_beta: float = 1.0,
    ) -> None:
        super().__init__(coeff)
        if not mediators:
            raise ValueError("mediators must contain at least one node index.")
        self.source = source
        self.target = target
        self.mediators = list(mediators)
        self.tau = tau
        self.min_segment_length = min_segment_length
        self.max_segment_length = max_segment_length
        self.forbid_direct_edge = forbid_direct_edge
        self.direct_edge_beta = direct_edge_beta

    def _segment_nodes(self) -> List[Tuple[int, int]]:
        """Return the ordered list of (start, end) pairs for each segment."""
        chain = [self.source] + self.mediators + [self.target]
        return [(chain[k], chain[k + 1]) for k in range(len(chain) - 1)]

    @staticmethod
    def _soft_adj(W: np.ndarray) -> np.ndarray:
        """Compute the non-negative soft adjacency ``|W|`` with zero diagonal."""
        A = np.abs(W)
        np.fill_diagonal(A, 0.0)
        return A

    @staticmethod
    def _segment_reachability(
        A: np.ndarray, a: int, b: int,
        m: int, L: int,
    ) -> float:
        r"""Compute :math:`R^{(m,L)}_{a,b} = \sum_{\ell=m}^{L} (A^\ell)_{a,b}`."""
        d = A.shape[0]
        R_ab = 0.0
        A_power = np.eye(d, dtype=A.dtype)  # A^0 = I
        for ell in range(1, L + 1):
            A_power = A_power @ A
            if ell >= m:
                R_ab += A_power[a, b]
        return float(R_ab)

    def _chain_reachability(self, W: np.ndarray) -> float:
        """Compute the product of segment reachabilities."""
        A = self._soft_adj(W)
        d = A.shape[0]
        L = self.max_segment_length if self.max_segment_length is not None else d - 1
        m = self.min_segment_length

        product = 1.0
        for a, b in self._segment_nodes():
            product *= self._segment_reachability(A, a, b, m, L)
        return product

    def value(self, W: np.ndarray) -> float:
        S = self._chain_reachability(W)
        penalty = max(0.0, self.tau - S) ** 2
        if self.forbid_direct_edge:
            penalty += self.direct_edge_beta * W[self.source, self.target] ** 2
        return penalty

    def is_satisfied(self, W: np.ndarray, threshold: float = 0.05) -> bool:
        """Satisfied when chain reachability meets *tau* (and direct edge suppressed if required)."""
        S = self._chain_reachability(W)
        if S < self.tau:
            return False
        if self.forbid_direct_edge and abs(W[self.source, self.target]) >= threshold:
            return False
        return True

    def describe(self, column_names: Optional[List[str]] = None) -> str:
        def _name(idx: int) -> str:
            if column_names is not None and idx < len(column_names):
                return column_names[idx]
            return str(idx)

        chain_str = " -> ".join(
            _name(n)
            for n in [self.source] + self.mediators + [self.target]
        )
        parts = [
            f"Path through mediator: encourage path [{chain_str}]",
            f"(coeff={self.coeff}, tau={self.tau}",
        ]
        if self.forbid_direct_edge:
            parts[-1] += f", forbid_direct_edge=True, beta={self.direct_edge_beta}"
        parts[-1] += ")"
        return " ".join(parts)
