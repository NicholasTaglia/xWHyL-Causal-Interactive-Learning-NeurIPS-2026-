from __future__ import annotations

from abc import abstractmethod
from typing import List, Tuple

import numpy as np
import torch

from structure_learners.notears_penalties import (
    EdgeAbsencePenalty,
    EdgeExistencePenalty,
    HasCausalEffectNotearsPenalty,
    HasClusterCausalEffectNotearsPenalty,
    IntegratedGradientsNotearsPenalty,
    NoClusterCausalEffectNotearsPenalty,
    PathThroughMediatorNotearsPenalty,
    TotalCausalEffectPenalty,
)


class ALMConstraintMixin:
    direct_edge_threshold: float = 0.05

    def initialize_alm_state(
        self,
        *,
        initial_rho: float,
        dual_init: float = 0.0,
    ) -> None:
        self._alm_dual = float(getattr(self, "_alm_dual", dual_init))
        self._alm_rho = float(getattr(self, "_alm_rho", initial_rho))
        self._alm_last_residual = getattr(self, "_alm_last_residual", None)
        self._alm_stagnation_count = int(getattr(self, "_alm_stagnation_count", 0))
        self._alm_rejected = bool(getattr(self, "_alm_rejected", False))
        self._alm_rejection_reason = getattr(self, "_alm_rejection_reason", None)
        self._alm_last_relative_improvement = getattr(
            self,
            "_alm_last_relative_improvement",
            None,
        )
        self._latest_residual = getattr(self, "_latest_residual", None)
        self._latest_dual = getattr(self, "_latest_dual", self._alm_dual)
        self._latest_feedback_rho = getattr(self, "_latest_feedback_rho", self._alm_rho)

    @abstractmethod
    def residual_torch(self, W: torch.Tensor) -> torch.Tensor:
        ...

    def augmented_term_torch(self, W: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        residual = self.residual_torch(W)
        dual = torch.tensor(float(getattr(self, "_alm_dual", 0.0)), dtype=W.dtype, device=W.device)
        rho = torch.tensor(float(getattr(self, "_alm_rho", 0.8)), dtype=W.dtype, device=W.device)
        coeff = torch.tensor(float(getattr(self, "coeff", 1.0)), dtype=W.dtype, device=W.device)
        augmented = coeff * (dual * residual + 0.5 * rho * residual * residual)
        return augmented, residual

    def decision_from_state(self, satisfied: bool) -> tuple[str, str]:
        if satisfied:
            return "accepted", "satisfied_in_round"
        if bool(getattr(self, "_alm_rejected", False)):
            reason = getattr(self, "_alm_rejection_reason", None) or "persistent_residual_infeasibility"
            return "rejected_by_data", str(reason)
        return "inconclusive", "residual_still_active"


def _total_effect_torch(W: torch.Tensor, eps: float) -> torch.Tensor:
    d = W.shape[0]
    identity = torch.eye(d, dtype=W.dtype, device=W.device)
    return torch.linalg.inv(identity - W + eps * identity)


class ALMEdgeExistenceConstraint(ALMConstraintMixin, EdgeExistencePenalty):
    def residual_torch(self, W: torch.Tensor) -> torch.Tensor:
        r, c = self._indices()
        r_t = torch.tensor(r, dtype=torch.long, device=W.device)
        c_t = torch.tensor(c, dtype=torch.long, device=W.device)
        return torch.clamp(self.tau - torch.abs(W[r_t, c_t]), min=0.0).sum()


class ALMEdgeAbsenceConstraint(ALMConstraintMixin, EdgeAbsencePenalty):
    def residual_torch(self, W: torch.Tensor) -> torch.Tensor:
        r, c = self._indices()
        r_t = torch.tensor(r, dtype=torch.long, device=W.device)
        c_t = torch.tensor(c, dtype=torch.long, device=W.device)
        return torch.abs(W[r_t, c_t]).sum()


class ALMTotalCausalEffectConstraint(ALMConstraintMixin, TotalCausalEffectPenalty):
    def residual_torch(self, W: torch.Tensor) -> torch.Tensor:
        T = _total_effect_torch(W, self.eps)
        r, c = self._indices()
        r_t = torch.tensor(r, dtype=torch.long, device=W.device)
        c_t = torch.tensor(c, dtype=torch.long, device=W.device)
        vals = T[r_t, c_t]
        if self.mode == "squared":
            return torch.linalg.norm(vals, ord=2)
        return torch.clamp(torch.abs(vals) - self.tau, min=0.0).sum()


class ALMHasCausalEffectConstraint(ALMConstraintMixin, HasCausalEffectNotearsPenalty):
    def residual_torch(self, W: torch.Tensor) -> torch.Tensor:
        T = _total_effect_torch(W, self.eps)
        r, c = self._indices()
        r_t = torch.tensor(r, dtype=torch.long, device=W.device)
        c_t = torch.tensor(c, dtype=torch.long, device=W.device)
        return torch.clamp(self.tau - torch.abs(T[r_t, c_t]), min=0.0).sum()


class ALMIntegratedGradientsConstraint(ALMConstraintMixin, IntegratedGradientsNotearsPenalty):
    def residual_torch(self, W: torch.Tensor) -> torch.Tensor:
        T = _total_effect_torch(W, self.eps)
        r, c = self._indices()
        r_t = torch.tensor(r, dtype=torch.long, device=W.device)
        c_t = torch.tensor(c, dtype=torch.long, device=W.device)
        targets_t = torch.tensor(self._target_array(), dtype=W.dtype, device=W.device)
        return torch.linalg.norm(T[r_t, c_t] - targets_t, ord=2)


class ALMNoClusterCausalEffectConstraint(ALMConstraintMixin, NoClusterCausalEffectNotearsPenalty):
    def residual_torch(self, W: torch.Tensor) -> torch.Tensor:
        T = _total_effect_torch(W, self.eps)
        r, c = self._indices()
        r_t = torch.tensor(r, dtype=torch.long, device=W.device)
        c_t = torch.tensor(c, dtype=torch.long, device=W.device)
        return torch.linalg.norm(T[r_t, c_t], ord=2)


class ALMHasClusterCausalEffectConstraint(ALMConstraintMixin, HasClusterCausalEffectNotearsPenalty):
    def residual_torch(self, W: torch.Tensor) -> torch.Tensor:
        T = _total_effect_torch(W, self.eps)
        r, c = self._indices()
        r_t = torch.tensor(r, dtype=torch.long, device=W.device)
        c_t = torch.tensor(c, dtype=torch.long, device=W.device)
        vals = torch.abs(T[r_t, c_t])
        vmax = torch.max(vals)
        shifted = self.alpha * (vals - vmax)
        witness = vmax + torch.log(torch.mean(torch.exp(shifted))) / self.alpha
        return torch.clamp(self.tau - witness, min=0.0)


class ALMPathThroughMediatorConstraint(ALMConstraintMixin, PathThroughMediatorNotearsPenalty):
    def residual_torch(self, W: torch.Tensor) -> torch.Tensor:
        d = W.shape[0]
        L = self.max_segment_length if self.max_segment_length is not None else d - 1
        m = self.min_segment_length
        A = torch.abs(W)
        A = A - torch.diag(torch.diag(A))

        powers: List[torch.Tensor] = []
        A_pow = torch.eye(d, dtype=W.dtype, device=W.device)
        for _ in range(L):
            A_pow = A_pow @ A
            powers.append(A_pow)

        seg_reach: List[torch.Tensor] = []
        for a, b in self._segment_nodes():
            reachability = torch.tensor(0.0, dtype=W.dtype, device=W.device)
            for ell in range(m, L + 1):
                reachability = reachability + powers[ell - 1][a, b]
            seg_reach.append(reachability)

        chain_reachability = seg_reach[0]
        for idx in range(1, len(seg_reach)):
            chain_reachability = chain_reachability * seg_reach[idx]

        residual = torch.clamp(self.tau - chain_reachability, min=0.0)
        if self.forbid_direct_edge:
            direct_excess = torch.clamp(
                torch.abs(W[self.source, self.target]) - self.direct_edge_threshold,
                min=0.0,
            )
            residual = residual + (self.direct_edge_beta ** 0.5) * direct_excess
        return residual
