"""
Penalty interface for DAGMA structure learning.

Provides an abstract base class ``DagmaPenalty`` and several concrete
penalty implementations that can be injected into both the linear
(numpy-based) and nonlinear (torch-based) DAGMA optimisation loops.

Usage example
-------------
>>> from structure_learners.dagma_penalties import EdgeExistencePenalty, TotalCausalEffectPenalty
>>> penalties = [
...     EdgeExistencePenalty(edges=[(0, 2), (1, 3)], coeff=1.0, tau=0.5),
...     TotalCausalEffectPenalty(pairs=[(2, 5)], coeff=0.5),
... ]
>>> learner.fit_with_explanations(data, model_expls, expert_expls, penalties=penalties)
"""

from __future__ import annotations

from abc import abstractmethod
from typing import List, Optional, Tuple

import numpy as np

from penalties import (
    Penalty, NoCausalEffectPenalty, HasCausalEffectPenalty,
    IntegratedGradientsPenalty,
    NoClusterCausalEffectPenalty, HasClusterCausalEffectPenalty,
    PathThroughMediatorPenalty,
)

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]


__all__ = [
    "DagmaPenalty",
    "EdgeExistencePenalty",
    "EdgeAbsencePenalty",
    "TotalCausalEffectPenalty",
    "HasCausalEffectDagmaPenalty",
    "IntegratedGradientsDagmaPenalty",
    "NoClusterCausalEffectDagmaPenalty",
    "HasClusterCausalEffectDagmaPenalty",
    "PathThroughMediatorDagmaPenalty",
]


# ---------------------------------------------------------------------------
# Abstract base class
# ---------------------------------------------------------------------------
class DagmaPenalty(Penalty):
    r"""
    Abstract base class for custom penalties added to the DAGMA objective.

    Inherits from the generic :class:`~penalties.Penalty` base class and
    adds the DAGMA-specific NumPy and Torch interfaces:

    * **NumPy** (``penalty_np`` / ``gradient_np``) — used by the *linear*
      DAGMA variant which performs manual (sub)gradient descent on the
      weighted adjacency matrix :math:`W \in \mathbb{R}^{d \times d}`.
    * **Torch** (``penalty_torch``) — used by the *nonlinear* DAGMA
      variant.  Only the scalar value is needed because PyTorch autograd
      computes the gradient automatically.

    Parameters
    ----------
    coeff : float
        Scalar coefficient that multiplies the raw penalty value.
    """

    # -- Generic Penalty interface -----------------------------------------
    def value(self, W: np.ndarray) -> float:
        """Implement the generic :class:`Penalty.value` via ``penalty_np``."""
        return self.penalty_np(W)

    # -- NumPy interface (linear DAGMA) ------------------------------------
    @abstractmethod
    def penalty_np(self, W: np.ndarray) -> float:
        """Return the *unweighted* penalty value given adjacency matrix *W*."""
        ...

    @abstractmethod
    def gradient_np(self, W: np.ndarray) -> np.ndarray:
        """Return the *unweighted* gradient of the penalty w.r.t. *W*."""
        ...

    def value_and_grad_np(self, W: np.ndarray) -> Tuple[float, np.ndarray]:
        """Convenience: weighted penalty value **and** gradient."""
        return self.coeff * self.penalty_np(W), self.coeff * self.gradient_np(W)

    def penalty_np_cached(
        self,
        W: np.ndarray,
        get_total_effect=None,
    ) -> float:
        """Cache-aware value hook for optimizers that reuse intermediates."""
        del get_total_effect
        return self.penalty_np(W)

    def value_and_grad_np_cached(
        self,
        W: np.ndarray,
        get_total_effect=None,
    ) -> Tuple[float, np.ndarray]:
        """Cache-aware weighted value/gradient hook for linear DAGMA."""
        del get_total_effect
        return self.value_and_grad_np(W)

    # -- Torch interface (nonlinear DAGMA) ---------------------------------
    @abstractmethod
    def penalty_torch(self, W: "torch.Tensor") -> "torch.Tensor":
        """
        Return the *unweighted* penalty as a differentiable scalar tensor.

        ``W`` is the :math:`(d,d)` induced adjacency matrix (detached from
        the computational graph).  If the penalty needs to be
        differentiable w.r.t. the model parameters, override and work with
        the model's ``fc1.weight`` directly by accepting the model as
        context (see ``set_model``).
        """
        ...

    def value_torch(self, W: "torch.Tensor") -> "torch.Tensor":
        """Convenience: weighted penalty value (scalar tensor)."""
        return self.coeff * self.penalty_torch(W)

    # -- Optional model context (nonlinear) --------------------------------
    def set_model(self, model: "torch.nn.Module") -> None:
        """
        Optionally receive the neural-net model so that the penalty can
        access internal parameters (e.g. ``fc1.weight``) for
        autograd-friendly computation.  Called once before training starts.
        """
        self._model = model

    # set_data() is inherited from Penalty


# ---------------------------------------------------------------------------
# Concrete penalties
# ---------------------------------------------------------------------------
class EdgeExistencePenalty(DagmaPenalty):
    r"""
    Penalise the *absence* of specific edges, encouraging them to be
    present in the learned DAG.

    .. math::
        \lambda \sum_{(i,j) \in \mathcal{E}} \max(0,\; \tau - |W_{ij}|)

    where :math:`\mathcal{E}` is the set of encouraged edges and
    :math:`\tau` is a target minimum weight magnitude.

    Parameters
    ----------
    edges : list of (int, int)
        Edges ``(i, j)`` that should be encouraged.
    coeff : float
        Penalty coefficient.
    tau : float
        Target minimum absolute weight for each encouraged edge.
    """

    def __init__(
        self,
        edges: List[Tuple[int, int]],
        coeff: float = 1.0,
        tau: float = 0.5,
    ) -> None:
        super().__init__(coeff)
        self.edges = edges
        self.tau = tau
        self._rows: Optional[np.ndarray] = None
        self._cols: Optional[np.ndarray] = None

    def _indices(self):
        if self._rows is None:
            rows, cols = zip(*self.edges)
            self._rows = np.array(rows)
            self._cols = np.array(cols)
        return self._rows, self._cols

    def penalty_np(self, W: np.ndarray) -> float:
        r, c = self._indices()
        gaps = np.maximum(0.0, self.tau - np.abs(W[r, c]))
        return float(gaps.sum())

    def gradient_np(self, W: np.ndarray) -> np.ndarray:
        r, c = self._indices()
        G = np.zeros_like(W)
        active = np.abs(W[r, c]) < self.tau
        G[r[active], c[active]] = -np.sign(W[r[active], c[active]] + 1e-16)
        return G

    def penalty_torch(self, W: "torch.Tensor") -> "torch.Tensor":
        r, c = self._indices()
        r_t = torch.tensor(r, dtype=torch.long, device=W.device)
        c_t = torch.tensor(c, dtype=torch.long, device=W.device)
        gaps = torch.clamp(self.tau - torch.abs(W[r_t, c_t]), min=0.0)
        return gaps.sum()


class EdgeAbsencePenalty(DagmaPenalty):
    r"""
    Penalise the *presence* of specific edges, discouraging them from
    appearing in the learned DAG.

    .. math::
        \lambda \sum_{(i,j) \in \mathcal{F}} |W_{ij}|^2

    Parameters
    ----------
    edges : list of (int, int)
        Edges ``(i, j)`` that should be discouraged.
    coeff : float
        Penalty coefficient.
    """

    def __init__(self, edges: List[Tuple[int, int]], coeff: float = 1.0) -> None:
        super().__init__(coeff)
        self.edges = edges
        self._rows: Optional[np.ndarray] = None
        self._cols: Optional[np.ndarray] = None

    def _indices(self):
        if self._rows is None:
            rows, cols = zip(*self.edges)
            self._rows = np.array(rows)
            self._cols = np.array(cols)
        return self._rows, self._cols

    def penalty_np(self, W: np.ndarray) -> float:
        r, c = self._indices()
        return float((W[r, c] ** 2).sum())

    def gradient_np(self, W: np.ndarray) -> np.ndarray:
        r, c = self._indices()
        G = np.zeros_like(W)
        G[r, c] = 2.0 * W[r, c]
        return G

    def penalty_torch(self, W: "torch.Tensor") -> "torch.Tensor":
        r, c = self._indices()
        r_t = torch.tensor(r, dtype=torch.long, device=W.device)
        c_t = torch.tensor(c, dtype=torch.long, device=W.device)
        return torch.sum(W[r_t, c_t] ** 2)


class TotalCausalEffectPenalty(NoCausalEffectPenalty, DagmaPenalty):
    r"""
    DAGMA-specific extension of :class:`~penalties.NoCausalEffectPenalty`.

    Adds the NumPy gradient and Torch interfaces required by the DAGMA
    optimisation loops on top of the generic penalty.

    Parameters
    ----------
    pairs : list of (int, int)
        Variable pairs ``(i, j)`` whose total causal effect
        :math:`i \to j` should be driven to zero.
    coeff : float
        Penalty coefficient :math:`\lambda`.
    eps : float
        Small constant added to the diagonal before inversion for
        numerical stability (default ``1e-8``).
    """

    # __init__, _indices, value, _total_effect are all inherited from
    # NoCausalEffectPenalty.

    # -- NumPy (linear DAGMA) ----------------------------------------------
    def penalty_np(self, W: np.ndarray) -> float:
        # Reuse the generic value()
        return self.value(W)

    def penalty_np_cached(self, W: np.ndarray, get_total_effect=None) -> float:
        if get_total_effect is None:
            return self.penalty_np(W)
        T = get_total_effect(self.eps)
        r, c = self._indices()
        return float((T[r, c] ** 2).sum())

    def gradient_np(self, W: np.ndarray) -> np.ndarray:
        r"""Gradient of :math:`\sum_{(i,j)} T_{ij}^2` w.r.t. :math:`W`.

        Let :math:`A = I - W` and :math:`T = A^{-1}`.  For a single
        entry :math:`T_{ij}^2`:

        .. math::
            \frac{\partial T_{ij}^2}{\partial W_{kl}}
            = 2\,T_{ij}\,T_{ik}\,T_{lj}

        (using :math:`\partial T / \partial W_{kl} = T e_k e_l^\top T`
        since :math:`\partial A^{-1} = -A^{-1} (\partial A) A^{-1}` and
        :math:`\partial A / \partial W_{kl} = -e_k e_l^\top`).
        """
        T = self._total_effect(W, self.eps)
        r, c = self._indices()
        d = W.shape[0]
        G = np.zeros((d, d), dtype=W.dtype)
        for idx in range(len(r)):
            i, j = r[idx], c[idx]
            G += 2.0 * T[i, j] * np.outer(T[i, :], T[:, j])
        return G

    def value_and_grad_np_cached(
        self,
        W: np.ndarray,
        get_total_effect=None,
    ) -> Tuple[float, np.ndarray]:
        if get_total_effect is None:
            return self.value_and_grad_np(W)
        T = get_total_effect(self.eps)
        r, c = self._indices()
        vals = T[r, c]
        value = float((vals ** 2).sum())
        C = np.zeros_like(W)
        C[r, c] = 2.0 * vals
        grad = T.T @ C @ T.T
        return self.coeff * value, self.coeff * grad

    # -- Torch (nonlinear DAGMA) -------------------------------------------
    def penalty_torch(self, W: "torch.Tensor") -> "torch.Tensor":
        d = W.shape[0]
        Id = torch.eye(d, dtype=W.dtype, device=W.device)
        T = torch.linalg.inv(Id - W + self.eps * Id)
        r, c = self._indices()
        r_t = torch.tensor(r, dtype=torch.long, device=W.device)
        c_t = torch.tensor(c, dtype=torch.long, device=W.device)
        return torch.sum(T[r_t, c_t] ** 2)


class HasCausalEffectDagmaPenalty(HasCausalEffectPenalty, DagmaPenalty):
    r"""DAGMA-specific extension of :class:`~penalties.HasCausalEffectPenalty`.

    Adds the NumPy gradient and Torch interfaces required by the DAGMA
    optimisation loops on top of the softplus-hinge penalty.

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
    eps : float
        Small constant for numerical stability (default ``1e-8``).
    """

    # __init__, _indices, value, _total_effect, _softplus are all
    # inherited from HasCausalEffectPenalty.

    # -- NumPy (linear DAGMA) ----------------------------------------------
    def penalty_np(self, W: np.ndarray) -> float:
        return self.value(W)

    def penalty_np_cached(self, W: np.ndarray, get_total_effect=None) -> float:
        if get_total_effect is None:
            return self.penalty_np(W)
        T = get_total_effect(self.eps)
        r, c = self._indices()
        t_vals = T[r, c]
        z = self.alpha * (self.tau - np.abs(t_vals))
        return float((self._softplus(z) / self.alpha).sum())

    def gradient_np(self, W: np.ndarray) -> np.ndarray:
        r"""Gradient of the softplus-hinge penalty w.r.t. :math:`W`.

        Let :math:`z_{ij} = \alpha(\tau - |T_{ij}|)`.  The penalty
        per pair is :math:`\mathrm{softplus}(z) / \alpha`.  Then:

        .. math::
            \frac{\partial}{\partial W_{kl}}
            = -\sigma(z_{ij}) \,\operatorname{sign}(T_{ij})
              \; T_{ik}\,T_{lj}

        where :math:`\sigma` is the sigmoid function.
        """
        T = self._total_effect(W, self.eps)
        r, c = self._indices()
        d = W.shape[0]
        G = np.zeros((d, d), dtype=W.dtype)
        for idx in range(len(r)):
            i, j = r[idx], c[idx]
            t_ij = T[i, j]
            z = self.alpha * (self.tau - np.abs(t_ij))
            # sigmoid(z) = 1 / (1 + exp(-z)), clipped for stability
            sig = 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))
            # gradient of softplus(alpha*(tau-|T|))/alpha w.r.t. T
            # = -sigmoid(z) * sign(T)
            scale = -sig * np.sign(t_ij + 1e-30)
            G += scale * np.outer(T[i, :], T[:, j])
        return G

    def value_and_grad_np_cached(
        self,
        W: np.ndarray,
        get_total_effect=None,
    ) -> Tuple[float, np.ndarray]:
        if get_total_effect is None:
            return self.value_and_grad_np(W)
        T = get_total_effect(self.eps)
        r, c = self._indices()
        t_vals = T[r, c]
        z = self.alpha * (self.tau - np.abs(t_vals))
        value = float((self._softplus(z) / self.alpha).sum())
        sig = 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))
        scales = -sig * np.sign(t_vals + 1e-30)
        C = np.zeros_like(W)
        C[r, c] = scales
        grad = T.T @ C @ T.T
        return self.coeff * value, self.coeff * grad

    # -- Torch (nonlinear DAGMA) -------------------------------------------
    def penalty_torch(self, W: "torch.Tensor") -> "torch.Tensor":
        d = W.shape[0]
        Id = torch.eye(d, dtype=W.dtype, device=W.device)
        T = torch.linalg.inv(Id - W + self.eps * Id)
        r, c = self._indices()
        r_t = torch.tensor(r, dtype=torch.long, device=W.device)
        c_t = torch.tensor(c, dtype=torch.long, device=W.device)
        t_vals = T[r_t, c_t]
        z = self.alpha * (self.tau - torch.abs(t_vals))
        return torch.sum(torch.nn.functional.softplus(z) / self.alpha)


class IntegratedGradientsDagmaPenalty(IntegratedGradientsPenalty, DagmaPenalty):
    r"""DAGMA-specific extension of :class:`~penalties.IntegratedGradientsPenalty`.

    Adds the NumPy gradient and Torch interfaces required by the DAGMA
    optimisation loops to the MSE-on-total-effects penalty.

    For a linear SCM the total causal effect matrix is
    :math:`T = (I - W)^{-1}`.  The penalty per pair is
    :math:`(T_{ij} - T_{ij}^{\text{true}})^2`.

    The gradient w.r.t. :math:`W` uses the matrix-inversion derivative
    identity:

    .. math::
        \frac{\partial T_{ij}^2}{\partial W_{kl}} = 2\,(T_{ij} - t^*_{ij})\,T_{ik}\,T_{lj}

    Parameters
    ----------
    pairs : list of (int, int)
        Variable pairs to match.
    target_effects : dict
        Mapping ``(i, j) -> float`` with expert-provided target values.
    coeff : float
        Penalty coefficient.
    eps : float
        Numerical stability constant.
    """

    # __init__, _indices, _target_array, _total_effect, value, describe
    # are all inherited from IntegratedGradientsPenalty.

    # -- NumPy (linear DAGMA) ----------------------------------------------
    def penalty_np(self, W: np.ndarray) -> float:
        return self.value(W)

    def penalty_np_cached(self, W: np.ndarray, get_total_effect=None) -> float:
        if get_total_effect is None:
            return self.penalty_np(W)
        T = get_total_effect(self.eps)
        r, c = self._indices()
        residuals = T[r, c] - self._target_array()
        return float((residuals ** 2).sum())

    def gradient_np(self, W: np.ndarray) -> np.ndarray:
        r"""Gradient of :math:`\sum (T_{ij} - t^*_{ij})^2` w.r.t. :math:`W`.

        Uses :math:`\partial T / \partial W_{kl} = T e_k e_l^\top T`.
        """
        T = self._total_effect(W, self.eps)
        r, c = self._indices()
        targets = self._target_array()
        d = W.shape[0]
        G = np.zeros((d, d), dtype=W.dtype)
        for idx in range(len(r)):
            i, j = r[idx], c[idx]
            residual = T[i, j] - targets[idx]
            G += 2.0 * residual * np.outer(T[i, :], T[:, j])
        return G

    def value_and_grad_np_cached(
        self,
        W: np.ndarray,
        get_total_effect=None,
    ) -> Tuple[float, np.ndarray]:
        if get_total_effect is None:
            return self.value_and_grad_np(W)
        T = get_total_effect(self.eps)
        r, c = self._indices()
        residuals = T[r, c] - self._target_array()
        value = float((residuals ** 2).sum())
        C = np.zeros_like(W)
        C[r, c] = 2.0 * residuals
        grad = T.T @ C @ T.T
        return self.coeff * value, self.coeff * grad

    # -- Torch (nonlinear DAGMA) -------------------------------------------
    def penalty_torch(self, W: "torch.Tensor") -> "torch.Tensor":
        d = W.shape[0]
        Id = torch.eye(d, dtype=W.dtype, device=W.device)
        T = torch.linalg.inv(Id - W + self.eps * Id)
        r, c = self._indices()
        r_t = torch.tensor(r, dtype=torch.long, device=W.device)
        c_t = torch.tensor(c, dtype=torch.long, device=W.device)
        targets_t = torch.tensor(
            self._target_array(), dtype=W.dtype, device=W.device)
        residuals = T[r_t, c_t] - targets_t
        return torch.sum(residuals ** 2)


class NoClusterCausalEffectDagmaPenalty(
    NoClusterCausalEffectPenalty, DagmaPenalty,
):
    r"""DAGMA-specific extension of NoClusterCausalEffectPenalty."""

    def penalty_np(self, W: np.ndarray) -> float:
        return self.value(W)

    def penalty_np_cached(self, W: np.ndarray, get_total_effect=None) -> float:
        if get_total_effect is None:
            return self.penalty_np(W)
        T = get_total_effect(self.eps)
        block = T[np.ix_(self.source_cluster, self.target_cluster)]
        return float(np.sum(block ** 2))

    def gradient_np(self, W: np.ndarray) -> np.ndarray:
        T = self._total_effect(W, self.eps)
        C = np.zeros_like(W)
        block = T[np.ix_(self.source_cluster, self.target_cluster)]
        C[np.ix_(self.source_cluster, self.target_cluster)] = 2.0 * block
        return T.T @ C @ T.T

    def value_and_grad_np_cached(
        self,
        W: np.ndarray,
        get_total_effect=None,
    ) -> Tuple[float, np.ndarray]:
        if get_total_effect is None:
            return self.value_and_grad_np(W)
        T = get_total_effect(self.eps)
        block = T[np.ix_(self.source_cluster, self.target_cluster)]
        value = float(np.sum(block ** 2))
        C = np.zeros_like(W)
        C[np.ix_(self.source_cluster, self.target_cluster)] = 2.0 * block
        grad = T.T @ C @ T.T
        return self.coeff * value, self.coeff * grad

    def penalty_torch(self, W: "torch.Tensor") -> "torch.Tensor":
        d = W.shape[0]
        Id = torch.eye(d, dtype=W.dtype, device=W.device)
        T = torch.linalg.inv(Id - W + self.eps * Id)
        r, c = self._indices()
        r_t = torch.tensor(r, dtype=torch.long, device=W.device)
        c_t = torch.tensor(c, dtype=torch.long, device=W.device)
        return torch.sum(T[r_t, c_t] ** 2)


class HasClusterCausalEffectDagmaPenalty(
    HasClusterCausalEffectPenalty, DagmaPenalty,
):
    r"""DAGMA-specific extension of HasClusterCausalEffectPenalty."""

    def penalty_np(self, W: np.ndarray) -> float:
        return self.value(W)

    def penalty_np_cached(self, W: np.ndarray, get_total_effect=None) -> float:
        if get_total_effect is None:
            return self.penalty_np(W)
        T = get_total_effect(self.eps)
        block = T[np.ix_(self.source_cluster, self.target_cluster)]
        vals = np.abs(block).reshape(-1)
        vmax = float(np.max(vals))
        shifted = self.alpha * (vals - vmax)
        witness = float(vmax + np.log(np.mean(np.exp(shifted))) / self.alpha)
        z = self.alpha * (self.tau - witness)
        return float(np.log1p(np.exp(np.clip(z, -50, 20))) / self.alpha)

    def gradient_np(self, W: np.ndarray) -> np.ndarray:
        T = self._total_effect(W, self.eps)
        block = T[np.ix_(self.source_cluster, self.target_cluster)]
        vals = block.reshape(-1)
        abs_vals = np.abs(vals)
        vmax = float(np.max(abs_vals))
        shifted = self.alpha * (abs_vals - vmax)
        exp_shifted = np.exp(shifted)
        weights = exp_shifted / np.sum(exp_shifted)
        witness = float(vmax + np.log(np.mean(exp_shifted)) / self.alpha)
        z = self.alpha * (self.tau - witness)
        sig = 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))
        C = np.zeros_like(W)
        C[np.ix_(self.source_cluster, self.target_cluster)] = (
            -sig * weights * np.sign(vals + 1e-30)
        ).reshape(block.shape)
        return T.T @ C @ T.T

    def value_and_grad_np_cached(
        self,
        W: np.ndarray,
        get_total_effect=None,
    ) -> Tuple[float, np.ndarray]:
        if get_total_effect is None:
            return self.value_and_grad_np(W)
        T = get_total_effect(self.eps)
        block = T[np.ix_(self.source_cluster, self.target_cluster)]
        vals = block.reshape(-1)
        abs_vals = np.abs(vals)
        vmax = float(np.max(abs_vals))
        shifted = self.alpha * (abs_vals - vmax)
        exp_shifted = np.exp(shifted)
        witness = float(vmax + np.log(np.mean(exp_shifted)) / self.alpha)
        z = self.alpha * (self.tau - witness)
        value = float(np.log1p(np.exp(np.clip(z, -50, 20))) / self.alpha)
        sig = 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))
        weights = exp_shifted / np.sum(exp_shifted)
        C = np.zeros_like(W)
        C[np.ix_(self.source_cluster, self.target_cluster)] = (
            -sig * weights * np.sign(vals + 1e-30)
        ).reshape(block.shape)
        grad = T.T @ C @ T.T
        return self.coeff * value, self.coeff * grad

    def penalty_torch(self, W: "torch.Tensor") -> "torch.Tensor":
        d = W.shape[0]
        Id = torch.eye(d, dtype=W.dtype, device=W.device)
        T = torch.linalg.inv(Id - W + self.eps * Id)
        r, c = self._indices()
        r_t = torch.tensor(r, dtype=torch.long, device=W.device)
        c_t = torch.tensor(c, dtype=torch.long, device=W.device)
        vals = torch.abs(T[r_t, c_t])
        vmax = torch.max(vals)
        shifted = self.alpha * (vals - vmax)
        witness = vmax + torch.log(torch.mean(torch.exp(shifted))) / self.alpha
        z = self.alpha * (self.tau - witness)
        return torch.nn.functional.softplus(z) / self.alpha


class PathThroughMediatorDagmaPenalty(PathThroughMediatorPenalty, DagmaPenalty):
    r"""DAGMA-specific extension of :class:`~penalties.PathThroughMediatorPenalty`.

    Adds the NumPy gradient and Torch interfaces required by the DAGMA
    optimisation loops for the path-through-mediator penalty.

    The penalty encourages a directed path from *source* to *target*
    through an ordered sequence of mediators.  The chain is:

    .. math::
        x \rightsquigarrow v_1 \rightsquigarrow \cdots
        \rightsquigarrow v_K \rightsquigarrow y

    where each segment's "soft reachability" is
    :math:`R^{(m,L)}_{a,b} = \sum_{\ell=m}^{L} (|W|^\ell)_{a,b}`.
    The joint chain reachability is the product
    :math:`S = \prod_k R_{\text{seg}_k}` and the hinge penalty is
    :math:`[\tau - S]_+^2`.

    An optional direct-edge suppression term adds :math:`\beta W_{x,y}^2`.
    """

    # -- helpers for computing powers and segment reachabilities -----------

    def _compute_powers_np(self, A: np.ndarray) -> List[np.ndarray]:
        """Return list ``[A^1, A^2, ..., A^L]`` as numpy arrays."""
        d = A.shape[0]
        L = self.max_segment_length if self.max_segment_length is not None else d - 1
        powers = []
        A_pow = np.eye(d, dtype=A.dtype)
        for _ in range(L):
            A_pow = A_pow @ A
            powers.append(A_pow.copy())
        return powers

    def _segment_reachabilities_np(
        self, A: np.ndarray, powers: List[np.ndarray],
    ) -> List[float]:
        """Compute R^(m,L)_{a,b} for each segment, using pre-computed powers."""
        m = self.min_segment_length
        reachabilities = []
        for a, b in self._segment_nodes():
            R_ab = 0.0
            for ell_idx, A_pow in enumerate(powers):
                ell = ell_idx + 1  # powers[0] = A^1
                if ell >= m:
                    R_ab += A_pow[a, b]
            reachabilities.append(R_ab)
        return reachabilities

    # -- NumPy (linear DAGMA) ----------------------------------------------

    def penalty_np(self, W: np.ndarray) -> float:
        return self.value(W)

    def gradient_np(self, W: np.ndarray) -> np.ndarray:
        r"""Gradient of the path-through-mediator penalty w.r.t. :math:`W`.

        Let :math:`A = |W|`, :math:`S = \prod_k R_k` where
        :math:`R_k = R^{(m,L)}_{a_k, b_k}`.  Then:

        .. math::
            \frac{\partial \mathcal{P}}{\partial W_{ij}}
            = -2[\tau - S]_+
              \sum_k \frac{S}{R_k}
              \frac{\partial R_k}{\partial W_{ij}}

        where

        .. math::
            \frac{\partial R^{(m,L)}_{a,b}}{\partial W_{ij}}
            = \sum_{\ell=m}^{L}
              \sum_{t=0}^{\ell-1}
              (A^t)_{a,i}\,\operatorname{sign}(W_{ij})\,(A^{\ell-1-t})_{j,b}
        """
        A = self._soft_adj(W)
        d = W.shape[0]
        L = self.max_segment_length if self.max_segment_length is not None else d - 1
        m = self.min_segment_length

        # Pre-compute A powers: powers[k] = A^(k+1)
        powers = self._compute_powers_np(A)
        # Also need A^0 = I for the gradient decomposition
        eye = np.eye(d, dtype=A.dtype)
        # all_powers[k] = A^k for k = 0, ..., L
        all_powers = [eye] + powers

        # Segment reachabilities
        segments = self._segment_nodes()
        reachabilities = self._segment_reachabilities_np(A, powers)

        S = 1.0
        for r in reachabilities:
            S *= r

        hinge = max(0.0, self.tau - S)
        if hinge == 0.0 and not self.forbid_direct_edge:
            return np.zeros_like(W)

        G = np.zeros_like(W)

        if hinge > 0.0:
            # sign(W) for the chain rule |W| -> W
            sign_W = np.sign(W)

            # For each segment k, compute dR_k/dW and weight by S/R_k
            for seg_idx, (a, b) in enumerate(segments):
                R_k = reachabilities[seg_idx]
                if R_k == 0.0:
                    # Product S is already 0, gradient from other terms is 0 too
                    # Still compute dR_k/dW weighted by product of other R's
                    other_product = 1.0
                    for other_idx, r_other in enumerate(reachabilities):
                        if other_idx != seg_idx:
                            other_product *= r_other
                else:
                    other_product = S / R_k

                # dR_k/dW_{ij} = sum_{ell=m}^{L} sum_{t=0}^{ell-1}
                #   A^t[a, i] * sign(W_{ij}) * A^{ell-1-t}[j, b]
                # = sign(W_{ij}) * sum_{ell=m}^{L} sum_{t=0}^{ell-1}
                #   (A^t)_{a,:}^T @ (A^{ell-1-t})_{:,b}
                # This is a rank-1 outer product summed over ell and t.
                # Vectorised: dR_k/dA_{ij} = sum_{ell=m}^{L}
                #   sum_{t=0}^{ell-1} (A^t)[a,i] * (A^{ell-1-t})[j,b]
                dR_dA = np.zeros((d, d), dtype=W.dtype)
                for ell in range(m, L + 1):
                    for t in range(ell):
                        # A^t row a, and A^{ell-1-t} col b
                        left = all_powers[t][a, :]       # shape (d,)
                        right = all_powers[ell - 1 - t][:, b]  # shape (d,)
                        dR_dA += np.outer(left, right)

                # Chain rule: dR_k/dW = dR_k/dA * sign(W)
                G += -2.0 * hinge * other_product * (dR_dA * sign_W)

        if self.forbid_direct_edge:
            G[self.source, self.target] += (
                2.0 * self.direct_edge_beta * W[self.source, self.target]
            )

        return G

    def penalty_np_cached(
        self, W: np.ndarray, get_total_effect=None,
    ) -> float:
        # This penalty does not use the total-effect cache
        return self.penalty_np(W)

    def value_and_grad_np_cached(
        self, W: np.ndarray, get_total_effect=None,
    ) -> Tuple[float, np.ndarray]:
        return self.value_and_grad_np(W)

    # -- Torch (nonlinear DAGMA) -------------------------------------------

    def penalty_torch(self, W: "torch.Tensor") -> "torch.Tensor":
        d = W.shape[0]
        L = self.max_segment_length if self.max_segment_length is not None else d - 1
        m = self.min_segment_length

        A = torch.abs(W)
        A = A - torch.diag(torch.diag(A))  # zero diagonal

        # Compute powers A^1 ... A^L
        powers = []
        A_pow = torch.eye(d, dtype=W.dtype, device=W.device)
        for _ in range(L):
            A_pow = A_pow @ A
            powers.append(A_pow)

        # Segment reachabilities
        segments = self._segment_nodes()
        seg_reach = []
        for a, b in segments:
            R_ab = torch.tensor(0.0, dtype=W.dtype, device=W.device)
            for ell_idx, A_p in enumerate(powers):
                ell = ell_idx + 1
                if ell >= m:
                    R_ab = R_ab + A_p[a, b]
            seg_reach.append(R_ab)

        # Product of segment reachabilities
        S = seg_reach[0]
        for k in range(1, len(seg_reach)):
            S = S * seg_reach[k]

        # Squared hinge
        hinge = torch.clamp(self.tau - S, min=0.0)
        penalty = hinge ** 2

        # Optional direct-edge suppression
        if self.forbid_direct_edge:
            penalty = penalty + self.direct_edge_beta * W[self.source, self.target] ** 2

        return penalty
