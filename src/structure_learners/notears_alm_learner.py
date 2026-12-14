from __future__ import annotations

from typing import Any, List, Optional

import numpy as np
import torch
from pandas import DataFrame

from penalties import (
    HasCausalEffectPenalty,
    HasClusterCausalEffectPenalty,
    IntegratedGradientsPenalty,
    NoCausalEffectPenalty,
    NoClusterCausalEffectPenalty,
    PathThroughMediatorPenalty,
    Penalty,
)
from structure_learners.notears_alm_constraints import (
    ALMConstraintMixin,
    ALMEdgeAbsenceConstraint,
    ALMEdgeExistenceConstraint,
    ALMHasCausalEffectConstraint,
    ALMHasClusterCausalEffectConstraint,
    ALMIntegratedGradientsConstraint,
    ALMNoClusterCausalEffectConstraint,
    ALMPathThroughMediatorConstraint,
    ALMTotalCausalEffectConstraint,
)
from structure_learners.notears_learner import NOTEARS
from structure_learners.notears_penalties import EdgeAbsencePenalty, EdgeExistencePenalty


class NOTEARS_ALM(NOTEARS):
    VALID_VARIANTS = ("linear",)

    def __init__(
        self,
        variant: str = "linear",
        feedback_alm_init_rho: float = 0.8,
        feedback_alm_rho_scale: float = 2.0,
        feedback_alm_rho_max: float = 1e6,
        feedback_alm_warmup: int = 2,
        feedback_alm_reject_patience: int = 3,
        feedback_alm_min_improvement: float = 0.05,
        feedback_alm_residual_tol: float = 1e-3,
        feedback_alm_dual_cap: float = 1e4,
        **kwargs,
    ):
        super().__init__(variant=variant, **kwargs)
        self.feedback_alm_init_rho = feedback_alm_init_rho
        self.feedback_alm_rho_scale = feedback_alm_rho_scale
        self.feedback_alm_rho_max = feedback_alm_rho_max
        self.feedback_alm_warmup = feedback_alm_warmup
        self.feedback_alm_reject_patience = feedback_alm_reject_patience
        self.feedback_alm_min_improvement = feedback_alm_min_improvement
        self.feedback_alm_residual_tol = feedback_alm_residual_tol
        self.feedback_alm_dual_cap = feedback_alm_dual_cap

    @staticmethod
    def _copy_penalty_runtime_metadata(source: Penalty, target: Penalty) -> None:
        runtime_attrs = (
            "_penalty_id",
            "_round",
            "_activation_state",
            "_activation_count",
            "_blocked_rounds",
            "_unsupported_rounds",
            "_base_coeff",
            "_latest_cosine",
            "_latest_penalty_value",
            "_latest_effective_coeff",
            "_latest_scale_multiplier",
            "_cosine_ema",
            "_round_mean_cosine",
            "_round_negative_fraction",
            "_round_trace_length",
            "_round_decision",
            "_round_decision_reason",
            "_final_satisfied",
            "_latest_residual",
            "_latest_dual",
            "_latest_feedback_rho",
            "_alm_dual",
            "_alm_rho",
            "_alm_last_residual",
            "_alm_stagnation_count",
            "_alm_rejected",
            "_alm_rejection_reason",
            "_alm_last_relative_improvement",
        )
        for attr in runtime_attrs:
            if hasattr(source, attr):
                setattr(target, attr, getattr(source, attr))

    @classmethod
    def _copy_wrapped_runtime_metadata_back(
        cls,
        wrapped_penalties: list[Penalty],
        original_penalties: list[Penalty],
    ) -> None:
        for wrapped_penalty, original_penalty in zip(wrapped_penalties, original_penalties):
            cls._copy_penalty_runtime_metadata(wrapped_penalty, original_penalty)

    @classmethod
    def _wrap_penalties(cls, penalties: list[Penalty]) -> list[Penalty]:
        wrapped: list[Penalty] = []
        for penalty in penalties:
            if isinstance(penalty, ALMConstraintMixin):
                wrapped_penalty = penalty
            elif isinstance(penalty, EdgeExistencePenalty):
                wrapped_penalty = ALMEdgeExistenceConstraint(
                    edges=penalty.edges,
                    coeff=penalty.coeff,
                    tau=penalty.tau,
                )
            elif isinstance(penalty, EdgeAbsencePenalty):
                wrapped_penalty = ALMEdgeAbsenceConstraint(
                    edges=penalty.edges,
                    coeff=penalty.coeff,
                )
            elif isinstance(penalty, NoCausalEffectPenalty):
                wrapped_penalty = ALMTotalCausalEffectConstraint(
                    pairs=penalty.pairs,
                    coeff=penalty.coeff,
                    tau=penalty.tau,
                    alpha=penalty.alpha,
                    mode=penalty.mode,
                    eps=penalty.eps,
                )
            elif isinstance(penalty, HasCausalEffectPenalty):
                wrapped_penalty = ALMHasCausalEffectConstraint(
                    pairs=penalty.pairs,
                    coeff=penalty.coeff,
                    tau=penalty.tau,
                    alpha=penalty.alpha,
                    eps=penalty.eps,
                )
            elif isinstance(penalty, IntegratedGradientsPenalty):
                wrapped_penalty = ALMIntegratedGradientsConstraint(
                    pairs=penalty.pairs,
                    target_effects=penalty.target_effects,
                    coeff=penalty.coeff,
                    eps=penalty.eps,
                )
            elif isinstance(penalty, NoClusterCausalEffectPenalty):
                wrapped_penalty = ALMNoClusterCausalEffectConstraint(
                    source_cluster=penalty.source_cluster,
                    target_cluster=penalty.target_cluster,
                    coeff=penalty.coeff,
                    eps=penalty.eps,
                )
            elif isinstance(penalty, HasClusterCausalEffectPenalty):
                wrapped_penalty = ALMHasClusterCausalEffectConstraint(
                    source_cluster=penalty.source_cluster,
                    target_cluster=penalty.target_cluster,
                    coeff=penalty.coeff,
                    tau=penalty.tau,
                    alpha=penalty.alpha,
                    eps=penalty.eps,
                )
            elif isinstance(penalty, PathThroughMediatorPenalty):
                wrapped_penalty = ALMPathThroughMediatorConstraint(
                    source=penalty.source,
                    target=penalty.target,
                    mediators=penalty.mediators,
                    coeff=penalty.coeff,
                    tau=penalty.tau,
                    min_segment_length=penalty.min_segment_length,
                    max_segment_length=penalty.max_segment_length,
                    forbid_direct_edge=penalty.forbid_direct_edge,
                    direct_edge_beta=penalty.direct_edge_beta,
                )
            else:
                raise TypeError(f"Cannot use {type(penalty).__name__} with NOTEARS_ALM.")

            cls._copy_penalty_runtime_metadata(penalty, wrapped_penalty)
            wrapped.append(wrapped_penalty)
        return wrapped

    def _maybe_update_constraint_state(
        self,
        constraint: Penalty,
        residual_value: float,
        outer_step: int,
    ) -> tuple[bool, str | None, float | None]:
        previous = getattr(constraint, "_alm_last_residual", None)
        relative_improvement = None
        if isinstance(previous, (int, float)) and np.isfinite(previous):
            denom = max(abs(float(previous)), 1e-8)
            relative_improvement = float((float(previous) - residual_value) / denom)

        if residual_value <= self.feedback_alm_residual_tol:
            constraint._alm_stagnation_count = 0
            constraint._alm_rejected = False
            constraint._alm_rejection_reason = None
            constraint._alm_last_relative_improvement = relative_improvement
            constraint._alm_last_residual = residual_value
            constraint._latest_residual = residual_value
            constraint._latest_dual = float(getattr(constraint, "_alm_dual", 0.0))
            constraint._latest_feedback_rho = float(getattr(constraint, "_alm_rho", 0.8))
            return False, None, relative_improvement

        if relative_improvement is None or relative_improvement < self.feedback_alm_min_improvement:
            constraint._alm_stagnation_count = int(getattr(constraint, "_alm_stagnation_count", 0)) + 1
        else:
            constraint._alm_stagnation_count = 0

        constraint._alm_last_relative_improvement = relative_improvement
        dual_value = float(max(0.0, getattr(constraint, "_alm_dual", 0.0) + getattr(constraint, "_alm_rho", 0.8) * residual_value))
        constraint._alm_dual = dual_value

        if constraint._alm_stagnation_count > 0:
            next_rho = min(
                float(getattr(constraint, "_alm_rho", self.feedback_alm_init_rho)) * self.feedback_alm_rho_scale,
                self.feedback_alm_rho_max,
            )
            constraint._alm_rho = next_rho

        should_reject = bool(
            outer_step >= self.feedback_alm_warmup
            and int(getattr(constraint, "_alm_stagnation_count", 0)) >= self.feedback_alm_reject_patience
            and (
                float(getattr(constraint, "_alm_dual", 0.0)) >= self.feedback_alm_dual_cap
                or float(getattr(constraint, "_alm_rho", 0.0)) >= self.feedback_alm_rho_max
            )
        )
        rejection_reason = None
        if should_reject:
            constraint._alm_rejected = True
            rejection_reason = "persistent_residual_infeasibility"
            constraint._alm_rejection_reason = rejection_reason

        constraint._alm_last_residual = residual_value
        constraint._latest_residual = residual_value
        constraint._latest_dual = float(getattr(constraint, "_alm_dual", 0.0))
        constraint._latest_feedback_rho = float(getattr(constraint, "_alm_rho", 0.8))
        return should_reject, rejection_reason, relative_improvement

    def _fit_linear(
        self,
        X: np.ndarray,
        penalties: Optional[List[Penalty]] = None,
        W_init: Optional[np.ndarray] = None,
        lr: Optional[float] = None,
        max_iter: Optional[int] = None,
    ) -> tuple[np.ndarray, list[dict[str, Any]]]:
        if not penalties:
            return super()._fit_linear(X, penalties=None, W_init=W_init, lr=lr, max_iter=max_iter)

        n, d = X.shape
        del n
        X_centered = X - np.mean(X, axis=0)
        X_t = torch.tensor(X_centered, dtype=self.dtype, device=self.device)

        if W_init is None:
            W_t = torch.zeros((d, d), dtype=self.dtype, device=self.device, requires_grad=True)
        else:
            W_init_safe = np.array(W_init, copy=True)
            np.fill_diagonal(W_init_safe, 0.0)
            W_t = torch.tensor(W_init_safe, dtype=self.dtype, device=self.device, requires_grad=True)

        def _h_torch(W: torch.Tensor) -> torch.Tensor:
            M = W * W
            d_t = torch.tensor(d, dtype=self.dtype, device=self.device)
            E = torch.matrix_power(torch.eye(d, dtype=self.dtype, device=self.device) + M / d_t, d)
            return torch.trace(E) - d

        for penalty in penalties:
            if isinstance(penalty, ALMConstraintMixin):
                penalty.initialize_alm_state(initial_rho=self.feedback_alm_init_rho)

        rho, alpha, h_val = 0.8, 0.0, float("inf")
        opt_lr = lr if lr is not None else (self.lr if self.lr is not None else 0.01)
        inner_iter = 400
        tol = 1e-4
        history: list[dict[str, Any]] = []
        prev_total_loss: float | None = None
        outer_iter = self.main_iter if max_iter is None else max_iter

        for step in range(outer_iter):
            active_penalties = [
                penalty
                for penalty in penalties
                if not bool(getattr(penalty, "_alm_rejected", False))
            ]
            while rho < self.rho_max:
                W_backup = W_t.detach().clone()
                opt = torch.optim.Adam([W_t], lr=opt_lr)
                step_penalty_records: list[dict[str, Any]] = []

                for inner_step in range(inner_iter):
                    opt.zero_grad()
                    diff = X_t - X_t @ W_t
                    mse = torch.mean(diff ** 2, dim=0)
                    identity = torch.eye(d, dtype=self.dtype, device=self.device)
                    _, logabsdet = torch.linalg.slogdet(identity - W_t)
                    loss_nll = 0.5 * torch.sum(torch.log(mse + 1e-16)) - logabsdet

                    abs_w = torch.abs(W_t)
                    cond = abs_w <= self.gamma
                    mcp_val = torch.where(
                        cond,
                        abs_w - (abs_w ** 2) / (2 * self.gamma),
                        torch.tensor(self.gamma / 2, dtype=self.dtype, device=self.device),
                    )
                    reg_mcp = self.lambda1 * torch.sum(mcp_val)

                    h = _h_torch(W_t)
                    penalty_aug = 0.5 * rho * h * h + alpha * h

                    expert_loss = torch.tensor(0.0, dtype=self.dtype, device=self.device)
                    items: list[dict[str, Any]] = []
                    family_totals: dict[str, float] = {}
                    for penalty in active_penalties:
                        augmented_term, residual = penalty.augmented_term_torch(W_t)
                        expert_loss = expert_loss + augmented_term
                        family = self._penalty_family_name(penalty)
                        family_totals[family] = family_totals.get(family, 0.0) + float(residual.detach().item())
                        items.append(
                            {
                                "penalty_id": getattr(penalty, "_penalty_id", None),
                                "family": family,
                                "description": penalty.describe(getattr(self, "columns", None)),
                                "residual": float(residual.detach().item()),
                                "dual": float(getattr(penalty, "_alm_dual", 0.0)),
                                "feedback_rho": float(getattr(penalty, "_alm_rho", self.feedback_alm_init_rho)),
                                "coeff": float(getattr(penalty, "coeff", 1.0)),
                                "status": "active",
                            }
                        )

                    total_loss = loss_nll + reg_mcp + penalty_aug + expert_loss
                    total_loss.backward()
                    opt.step()

                    with torch.no_grad():
                        W_t.fill_diagonal_(0.0)

                    step_penalty_records.append(
                        {
                            "inner_step": inner_step,
                            "items": items,
                            "total_penalty_value": float(expert_loss.detach().item()),
                            "total_residual": float(sum(item["residual"] for item in items)),
                            "families": family_totals,
                        }
                    )

                    if W_t.grad is not None and W_t.grad.norm() < tol:
                        break

                with torch.no_grad():
                    h_new = _h_torch(W_t).item()

                small_h_tol = max(1e-3, 10.0 * self.h_tol)
                if np.isfinite(h_val) and h_val <= small_h_tol:
                    threshold = h_val + max(1e-4, 10.0 * self.h_tol)
                else:
                    threshold = 0.8 * h_val

                if h_new > threshold:
                    rho *= 10
                    with torch.no_grad():
                        W_t.copy_(W_backup)
                else:
                    break

            with torch.no_grad():
                h_val = h_new
                alpha += rho * h_val
                current_total_loss = float(total_loss.item())
                loss_delta = None if prev_total_loss is None else abs(current_total_loss - prev_total_loss)

                constraint_items: list[dict[str, Any]] = []
                family_residuals: dict[str, float] = {}
                total_feedback_residual = 0.0
                for penalty in penalties:
                    residual_value = float(penalty.residual_torch(W_t.detach()).item())
                    satisfied = residual_value <= self.feedback_alm_residual_tol
                    rejected, rejection_reason, relative_improvement = self._maybe_update_constraint_state(
                        penalty,
                        residual_value,
                        step,
                    )
                    decision, decision_reason = penalty.decision_from_state(satisfied)
                    family = self._penalty_family_name(penalty)
                    family_residuals[family] = family_residuals.get(family, 0.0) + residual_value
                    total_feedback_residual += residual_value
                    constraint_items.append(
                        {
                            "penalty_id": getattr(penalty, "_penalty_id", None),
                            "family": family,
                            "description": penalty.describe(getattr(self, "columns", None)),
                            "residual": residual_value,
                            "dual": float(getattr(penalty, "_alm_dual", 0.0)),
                            "feedback_rho": float(getattr(penalty, "_alm_rho", self.feedback_alm_init_rho)),
                            "coeff": float(getattr(penalty, "coeff", 1.0)),
                            "satisfied": satisfied,
                            "decision": decision,
                            "decision_reason": rejection_reason or decision_reason,
                            "relative_improvement": relative_improvement,
                            "status": "rejected" if rejected else ("satisfied" if satisfied else "active"),
                        }
                    )

                history.append(
                    {
                        "loss": current_total_loss,
                        "loss_delta": loss_delta,
                        "h": h_val,
                        "rho": rho,
                        "alpha": alpha,
                        "penalty": float(expert_loss.item()),
                        "feedback_alm": {
                            "total_residual": total_feedback_residual,
                            "families": family_residuals,
                            "items": constraint_items,
                        },
                        "step_feedback_alm": step_penalty_records,
                    }
                )

                if self.verbose:
                    print(
                        f"[Linear-NOTEARS-ALM] Iter {step}: "
                        f"loss={current_total_loss:.6e}, "
                        f"d_loss={loss_delta if loss_delta is not None else float('nan'):.2e}, "
                        f"h={h_val:.2e}, rho={rho:.2e}, total_residual={total_feedback_residual:.2e}"
                    )

                if loss_delta is not None and loss_delta < self.eps_loss:
                    break

                prev_total_loss = current_total_loss
                if h_val <= self.h_tol or rho >= self.rho_max:
                    break

        return W_t.detach().cpu().numpy(), history

    def fit_with_explanations(
        self,
        data: DataFrame,
        explanations: Optional[List[Any]] = None,
        penalties: Optional[List[Penalty]] = None,
        normalize_penalties: bool = True,
        recency_weight: float = 1.0,
        encourage_coeff: float = 1.0,
        discourage_coeff: float = 1.0,
        attr_threshold: float = 0.1,
        tau: float = 0.4,
        lr: Optional[float] = None,
    ) -> None:
        resolved_lr = lr if lr is not None else (self.feedback_lr if self.feedback_lr is not None else self.lr)
        X, columns = data.values.astype(np.float64), list(data.columns)
        max_iter = self.main_iter_feedback

        derived_penalties = self._explanations_to_penalties(
            explanations if explanations is not None else [],
            columns,
            encourage_coeff,
            discourage_coeff,
            attr_threshold,
            tau,
        )
        base_penalties = derived_penalties + (penalties if penalties is not None else [])
        for penalty in base_penalties:
            base_coeff = float(getattr(penalty, "_base_coeff", penalty.coeff))
            penalty._base_coeff = base_coeff
            penalty.coeff = base_coeff
            penalty._latest_effective_coeff = base_coeff
            penalty._latest_scale_multiplier = 1.0
            penalty._cosine_ema = None

        all_penalties = self._wrap_penalties(base_penalties)
        if normalize_penalties and all_penalties:
            raw_weights = [recency_weight ** getattr(penalty, "_round", 0) for penalty in all_penalties]
            total_weight = sum(raw_weights)
            for penalty, raw_weight in zip(all_penalties, raw_weights):
                penalty.coeff = float(getattr(penalty, "_base_coeff", penalty.coeff)) * raw_weight / total_weight

        W_init = getattr(self, "W_est_raw", self.W_est)
        saved_lambda1 = self.lambda1
        if self.lambda1_feedback is not None:
            self.lambda1 = self.lambda1_feedback

        W_est, history = self._fit_linear(
            X,
            penalties=all_penalties,
            W_init=W_init,
            lr=resolved_lr,
            max_iter=max_iter,
        )

        self.lambda1 = saved_lambda1
        self._copy_wrapped_runtime_metadata_back(all_penalties, base_penalties)

        existing_phases = {record.get("phase", "") for record in self.loss_history}
        round_num = sum(1 for phase in existing_phases if phase.startswith("round_")) + 1
        for record in history:
            record["phase"] = f"round_{round_num}"
        self.loss_history.extend(history)

        self.W_est_raw = W_est.copy()
        W_est[np.abs(W_est) < self.w_threshold] = 0
        self.W_est = W_est
        self.graph = (W_est != 0).astype(int)
        self.columns = columns
