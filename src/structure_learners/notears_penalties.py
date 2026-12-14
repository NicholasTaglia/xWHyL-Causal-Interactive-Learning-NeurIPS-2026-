"""
Penalty interface for NOTEARS structure learning.

Provides an abstract base class ``NotearsPenalty`` and several concrete
penalty implementations that can be injected into both the linear
(numpy-based) and nonlinear (torch-based) NOTEARS optimisation loops.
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
    "NotearsPenalty",
    "EdgeExistencePenalty",
    "EdgeAbsencePenalty",
    "TotalCausalEffectPenalty",
    "HasCausalEffectNotearsPenalty",
    "IntegratedGradientsNotearsPenalty",
    "NoClusterCausalEffectNotearsPenalty",
    "HasClusterCausalEffectNotearsPenalty",
    "PathThroughMediatorNotearsPenalty",
]

# ---------------------------------------------------------------------------
# Abstract base class
# ---------------------------------------------------------------------------
class NotearsPenalty(Penalty):
    r"""
    Abstract base class for custom penalties added to the NOTEARS objective.
    """
    def value(self, W: np.ndarray) -> float:
        return self.penalty_np(W)

    @abstractmethod
    def penalty_np(self, W: np.ndarray) -> float:
        ...

    @abstractmethod
    def gradient_np(self, W: np.ndarray) -> np.ndarray:
        ...

    def value_and_grad_np(self, W: np.ndarray) -> Tuple[float, np.ndarray]:
        return self.coeff * self.penalty_np(W), self.coeff * self.gradient_np(W)

    def penalty_np_cached(self, W: np.ndarray, get_total_effect=None) -> float:
        del get_total_effect
        return self.penalty_np(W)

    def value_and_grad_np_cached(self, W: np.ndarray, get_total_effect=None) -> Tuple[float, np.ndarray]:
        del get_total_effect
        return self.value_and_grad_np(W)

    @abstractmethod
    def penalty_torch(self, W: "torch.Tensor") -> "torch.Tensor":
        ...

    def value_torch(self, W: "torch.Tensor") -> "torch.Tensor":
        return self.coeff * self.penalty_torch(W)

    def set_model(self, model: "torch.nn.Module") -> None:
        self._model = model


# ---------------------------------------------------------------------------
# Concrete penalties
# ---------------------------------------------------------------------------
class EdgeExistencePenalty(NotearsPenalty):
    def __init__(self, edges: List[Tuple[int, int]], coeff: float = 1.0, tau: float = 0.5) -> None:
        super().__init__(coeff)
        self.edges = edges
        self.tau = tau
        self._rows, self._cols = None, None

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
        r_t, c_t = torch.tensor(r, dtype=torch.long, device=W.device), torch.tensor(c, dtype=torch.long, device=W.device)
        return torch.clamp(self.tau - torch.abs(W[r_t, c_t]), min=0.0).sum()


class EdgeAbsencePenalty(NotearsPenalty):
    def __init__(self, edges: List[Tuple[int, int]], coeff: float = 1.0) -> None:
        super().__init__(coeff)
        self.edges = edges
        self._rows, self._cols = None, None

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
        r_t, c_t = torch.tensor(r, dtype=torch.long, device=W.device), torch.tensor(c, dtype=torch.long, device=W.device)
        return torch.sum(W[r_t, c_t] ** 2)


class TotalCausalEffectPenalty(NoCausalEffectPenalty, NotearsPenalty):
    def penalty_np(self, W: np.ndarray) -> float:
        return self.value(W)

    def penalty_np_cached(self, W: np.ndarray, get_total_effect=None) -> float:
        if get_total_effect is None: return self.penalty_np(W)
        T = get_total_effect(self.eps)
        r, c = self._indices()
        vals = T[r, c]
        if self.mode == "squared":
            return float((vals ** 2).sum())
        z = self.alpha * (np.abs(vals) - self.tau)
        return float((self._softplus(z) / self.alpha).sum())

    def gradient_np(self, W: np.ndarray) -> np.ndarray:
        T = self._total_effect(W, self.eps)
        r, c = self._indices()
        G = np.zeros_like(W)
        for idx in range(len(r)):
            i, j = r[idx], c[idx]
            if self.mode == "squared":
                scale = 2.0 * T[i, j]
            else:
                z = self.alpha * (np.abs(T[i, j]) - self.tau)
                sig = 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))
                scale = sig * np.sign(T[i, j] + 1e-30)
            G += scale * np.outer(T[i, :], T[:, j])
        return G

    def value_and_grad_np_cached(self, W: np.ndarray, get_total_effect=None) -> Tuple[float, np.ndarray]:
        if get_total_effect is None: return self.value_and_grad_np(W)
        T = get_total_effect(self.eps)
        r, c = self._indices()
        vals = T[r, c]
        C = np.zeros_like(W)
        if self.mode == "squared":
            C[r, c] = 2.0 * vals
            value = float((vals ** 2).sum())
        else:
            z = self.alpha * (np.abs(vals) - self.tau)
            sig = 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))
            C[r, c] = sig * np.sign(vals + 1e-30)
            value = float((self._softplus(z) / self.alpha).sum())
        return self.coeff * value, self.coeff * (T.T @ C @ T.T)

    def penalty_torch(self, W: "torch.Tensor") -> "torch.Tensor":
        d = W.shape[0]
        Id = torch.eye(d, dtype=W.dtype, device=W.device)
        T = torch.linalg.inv(Id - W + self.eps * Id)
        r, c = self._indices()
        r_t, c_t = torch.tensor(r, dtype=torch.long, device=W.device), torch.tensor(c, dtype=torch.long, device=W.device)
        vals = T[r_t, c_t]
        if self.mode == "squared":
            return torch.sum(vals ** 2)
        z = self.alpha * (torch.abs(vals) - self.tau)
        return torch.sum(torch.nn.functional.softplus(z) / self.alpha)


class HasCausalEffectNotearsPenalty(HasCausalEffectPenalty, NotearsPenalty):
    def penalty_np(self, W: np.ndarray) -> float:
        return self.value(W)

    def penalty_np_cached(self, W: np.ndarray, get_total_effect=None) -> float:
        if get_total_effect is None: return self.penalty_np(W)
        T = get_total_effect(self.eps)
        r, c = self._indices()
        z = self.alpha * (self.tau - np.abs(T[r, c]))
        return float((self._softplus(z) / self.alpha).sum())

    def gradient_np(self, W: np.ndarray) -> np.ndarray:
        T = self._total_effect(W, self.eps)
        r, c = self._indices()
        G = np.zeros_like(W)
        for idx in range(len(r)):
            i, j = r[idx], c[idx]
            z = self.alpha * (self.tau - np.abs(T[i, j]))
            sig = 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))
            scale = -sig * np.sign(T[i, j] + 1e-30)
            G += scale * np.outer(T[i, :], T[:, j])
        return G

    def value_and_grad_np_cached(self, W: np.ndarray, get_total_effect=None) -> Tuple[float, np.ndarray]:
        if get_total_effect is None: return self.value_and_grad_np(W)
        T = get_total_effect(self.eps)
        r, c = self._indices()
        t_vals = T[r, c]
        z = self.alpha * (self.tau - np.abs(t_vals))
        value = float((self._softplus(z) / self.alpha).sum())
        sig = 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))
        C = np.zeros_like(W)
        C[r, c] = -sig * np.sign(t_vals + 1e-30)
        return self.coeff * value, self.coeff * (T.T @ C @ T.T)

    def penalty_torch(self, W: "torch.Tensor") -> "torch.Tensor":
        d = W.shape[0]
        Id = torch.eye(d, dtype=W.dtype, device=W.device)
        T = torch.linalg.inv(Id - W + self.eps * Id)
        r, c = self._indices()
        r_t, c_t = torch.tensor(r, dtype=torch.long, device=W.device), torch.tensor(c, dtype=torch.long, device=W.device)
        z = self.alpha * (self.tau - torch.abs(T[r_t, c_t]))
        return torch.sum(torch.nn.functional.softplus(z) / self.alpha)


class IntegratedGradientsNotearsPenalty(IntegratedGradientsPenalty, NotearsPenalty):
    def penalty_np(self, W: np.ndarray) -> float: return self.value(W)
    def gradient_np(self, W: np.ndarray) -> np.ndarray:
        T = self._total_effect(W, self.eps)
        r, c, targets = *self._indices(), self._target_array()
        G = np.zeros_like(W)
        for idx in range(len(r)):
            i, j = r[idx], c[idx]
            G += 2.0 * (T[i, j] - targets[idx]) * np.outer(T[i, :], T[:, j])
        return G
    def penalty_torch(self, W: "torch.Tensor") -> "torch.Tensor":
        d, Id = W.shape[0], torch.eye(W.shape[0], dtype=W.dtype, device=W.device)
        T = torch.linalg.inv(Id - W + self.eps * Id)
        r, c = self._indices()
        r_t, c_t = torch.tensor(r, dtype=torch.long, device=W.device), torch.tensor(c, dtype=torch.long, device=W.device)
        targets_t = torch.tensor(self._target_array(), dtype=W.dtype, device=W.device)
        return torch.sum((T[r_t, c_t] - targets_t) ** 2)


class NoClusterCausalEffectNotearsPenalty(NoClusterCausalEffectPenalty, NotearsPenalty):
    def penalty_np(self, W: np.ndarray) -> float: return self.value(W)
    def gradient_np(self, W: np.ndarray) -> np.ndarray:
        T = self._total_effect(W, self.eps)
        C = np.zeros_like(W)
        block = T[np.ix_(self.source_cluster, self.target_cluster)]
        C[np.ix_(self.source_cluster, self.target_cluster)] = 2.0 * block
        return T.T @ C @ T.T
    def penalty_torch(self, W: "torch.Tensor") -> "torch.Tensor":
        d, Id = W.shape[0], torch.eye(W.shape[0], dtype=W.dtype, device=W.device)
        T = torch.linalg.inv(Id - W + self.eps * Id)
        r, c = self._indices()
        r_t, c_t = torch.tensor(r, dtype=torch.long, device=W.device), torch.tensor(c, dtype=torch.long, device=W.device)
        return torch.sum(T[r_t, c_t] ** 2)


class HasClusterCausalEffectNotearsPenalty(HasClusterCausalEffectPenalty, NotearsPenalty):
    def penalty_np(self, W: np.ndarray) -> float: return self.value(W)
    def gradient_np(self, W: np.ndarray) -> np.ndarray:
        T = self._total_effect(W, self.eps)
        block = T[np.ix_(self.source_cluster, self.target_cluster)]
        vals, abs_vals = block.reshape(-1), np.abs(block.reshape(-1))
        vmax = float(np.max(abs_vals))
        shifted = self.alpha * (abs_vals - vmax)
        exp_shifted = np.exp(shifted)
        weights = exp_shifted / np.sum(exp_shifted)
        witness = float(vmax + np.log(np.mean(exp_shifted)) / self.alpha)
        z = self.alpha * (self.tau - witness)
        sig = 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))
        C = np.zeros_like(W)
        C[np.ix_(self.source_cluster, self.target_cluster)] = (-sig * weights * np.sign(vals + 1e-30)).reshape(block.shape)
        return T.T @ C @ T.T
    def penalty_torch(self, W: "torch.Tensor") -> "torch.Tensor":
        d, Id = W.shape[0], torch.eye(W.shape[0], dtype=W.dtype, device=W.device)
        T = torch.linalg.inv(Id - W + self.eps * Id)
        r, c = self._indices()
        r_t, c_t = torch.tensor(r, dtype=torch.long, device=W.device), torch.tensor(c, dtype=torch.long, device=W.device)
        vals = torch.abs(T[r_t, c_t])
        vmax = torch.max(vals)
        shifted = self.alpha * (vals - vmax)
        witness = vmax + torch.log(torch.mean(torch.exp(shifted))) / self.alpha
        return torch.nn.functional.softplus(self.alpha * (self.tau - witness)) / self.alpha


class PathThroughMediatorNotearsPenalty(PathThroughMediatorPenalty, NotearsPenalty):
    # Same geometric series logic inherited directly from the DAGMA equivalent.
    def _compute_powers_np(self, A: np.ndarray) -> List[np.ndarray]:
        d = A.shape[0]
        L = self.max_segment_length if self.max_segment_length is not None else d - 1
        powers, A_pow = [], np.eye(d, dtype=A.dtype)
        for _ in range(L):
            A_pow = A_pow @ A
            powers.append(A_pow.copy())
        return powers

    def penalty_np(self, W: np.ndarray) -> float: return self.value(W)
    def gradient_np(self, W: np.ndarray) -> np.ndarray:
        A = self._soft_adj(W)
        d = W.shape[0]
        L = self.max_segment_length if self.max_segment_length is not None else d - 1
        m = self.min_segment_length
        powers = self._compute_powers_np(A)
        all_powers = [np.eye(d, dtype=A.dtype)] + powers
        
        segments = self._segment_nodes()
        reachabilities = []
        for a, b in segments:
            R_ab = sum(powers[ell-1][a,b] for ell in range(m, L+1))
            reachabilities.append(R_ab)

        S = np.prod(reachabilities)
        hinge = max(0.0, self.tau - S)
        
        if hinge == 0.0 and not self.forbid_direct_edge: return np.zeros_like(W)
        G = np.zeros_like(W)

        if hinge > 0.0:
            sign_W = np.sign(W)
            for seg_idx, (a, b) in enumerate(segments):
                R_k = reachabilities[seg_idx]
                other_product = (S / R_k) if R_k != 0.0 else np.prod([r for i, r in enumerate(reachabilities) if i != seg_idx])
                dR_dA = np.zeros((d, d), dtype=W.dtype)
                for ell in range(m, L + 1):
                    for t in range(ell):
                        dR_dA += np.outer(all_powers[t][a, :], all_powers[ell - 1 - t][:, b])
                G += -2.0 * hinge * other_product * (dR_dA * sign_W)

        if self.forbid_direct_edge: G[self.source, self.target] += 2.0 * self.direct_edge_beta * W[self.source, self.target]
        return G

    def penalty_torch(self, W: "torch.Tensor") -> "torch.Tensor":
        d = W.shape[0]
        L = self.max_segment_length if self.max_segment_length is not None else d - 1
        m = self.min_segment_length
        A = torch.abs(W)
        A = A - torch.diag(torch.diag(A))
        powers, A_pow = [], torch.eye(d, dtype=W.dtype, device=W.device)
        for _ in range(L):
            A_pow = A_pow @ A
            powers.append(A_pow)
            
        seg_reach = []
        for a, b in self._segment_nodes():
            R_ab = sum(powers[ell-1][a,b] for ell in range(m, L+1))
            seg_reach.append(R_ab)

        S = seg_reach[0]
        for k in range(1, len(seg_reach)): S = S * seg_reach[k]
        penalty = torch.clamp(self.tau - S, min=0.0) ** 2
        if self.forbid_direct_edge: penalty = penalty + self.direct_edge_beta * W[self.source, self.target] ** 2
        return penalty