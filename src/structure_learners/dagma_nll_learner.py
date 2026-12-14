from __future__ import annotations

from collections.abc import Sequence
from typing import Any, List, Optional

import numpy as np
import torch
from pandas import DataFrame

from explainer import Explanation
from penalties import Penalty
from structure_learners.dagma_learner import DAGMA
from structure_learners.dagma_penalties import DagmaPenalty
from structure_learners.notears_learner import NOTEARS


class DAGMA_NLL(DAGMA):
    """DAGMA variant with NLL score.

    The linear solver keeps the custom likelihood-based score and MCP sparsity
    term, but optimizes them with DAGMA's continuation objective
    ``mu * Q(W) + h(W)`` rather than a NOTEARS-style augmented Lagrangian.
    The nonlinear solver reuses the base DAGMA MLP path with nonlinear NLL.
    """

    VALID_VARIANTS = ("linear", "nonlinear")

    def __init__(
        self,
        variant: str = "linear",
        loss_type: str = "l2",
        lambda1: float = 0.4,
        lambda1_feedback: Optional[float] = None,
        gamma: float = 0.2,
        warmstart_iter: int = 0,
        warmstart_lr: Optional[float] = None,
        warmstart_lambda1: Optional[float] = None,
        logll_continuation_enabled: bool = False,
        logll_continuation_shrink: float = 0.8,
        logll_continuation_max_steps: Optional[int] = None,
        logll_continuation_min_lambda1: Optional[float] = None,
        logll_continuation_min_gamma: Optional[float] = None,
        eps_loss: float = 1e-3,
        lr: Optional[float] = None,
        feedback_lr: Optional[float] = None,
        T: int = 5,
        T_data_only: Optional[int] = None,
        T_feedback: Optional[int] = None,
        lambda2: float = 0.005,
        hidden_dims: Optional[List[int]] = None,
        bias: bool = True,
        dtype: torch.dtype = torch.double,
        w_threshold: float = 0.3,
        s: float | Sequence[float] = (1.0, 0.9, 0.8, 0.7, 0.6),
        s_data_only: Optional[float | Sequence[float]] = None,
        s_feedback: Optional[float | Sequence[float]] = None,
        mu_init: float = 1.0,
        mu_factor: float = 0.1,
        warm_iter: int = int(3e4),
        max_iter: int = int(6e4),
        warm_iter_feedback: Optional[int] = None,
        max_iter_feedback: Optional[int] = None,
        checkpoint: int = 1000,
        beta_1: float = 0.99,
        beta_2: float = 0.999,
        verbose: bool = False,
        **kwargs,
    ):
        resolved_loss_type = loss_type
        if variant == "nonlinear":
            if loss_type not in ("l2", "log_mse", "nl_logll"):
                raise ValueError(
                    "DAGMA_NLL nonlinear variant expects loss_type 'nl_logll' "
                    f"(or a legacy default), got {loss_type!r}."
                )
            resolved_loss_type = "nl_logll"

        legacy_main_iter = kwargs.pop("main_iter", None)
        legacy_main_iter_data_only = kwargs.pop("main_iter_data_only", None)
        legacy_main_iter_feedback = kwargs.pop("main_iter_feedback", None)
        legacy_dagma_s = kwargs.pop("dagma_s", None)

        if legacy_main_iter is not None:
            T = int(legacy_main_iter)
        if legacy_main_iter_data_only is not None:
            T_data_only = int(legacy_main_iter_data_only)
        if legacy_main_iter_feedback is not None:
            T_feedback = int(legacy_main_iter_feedback)
        if legacy_dagma_s is not None:
            s = float(legacy_dagma_s)

        super().__init__(
            variant=variant,
            loss_type=resolved_loss_type,
            lambda1=lambda1,
            lambda1_feedback=lambda1_feedback,
            lambda2=lambda2,
            hidden_dims=hidden_dims,
            bias=bias,
            dtype=dtype,
            w_threshold=w_threshold,
            lr=lr,
            feedback_lr=feedback_lr,
            verbose=verbose,
            **kwargs,
        )
        if variant not in self.VALID_VARIANTS:
            raise ValueError(
                f"DAGMA_NLL currently supports only {self.VALID_VARIANTS}, got {variant!r}."
            )
        if not 0.0 < logll_continuation_shrink < 1.0:
            raise ValueError(
                "logll_continuation_shrink must be in (0, 1), "
                f"got {logll_continuation_shrink}."
            )
        if T <= 0:
            raise ValueError(f"T must be positive, got {T}.")
        if mu_init <= 0.0:
            raise ValueError(f"mu_init must be positive, got {mu_init}.")
        if mu_factor <= 0.0:
            raise ValueError(f"mu_factor must be positive, got {mu_factor}.")
        if warm_iter <= 0:
            raise ValueError(f"warm_iter must be positive, got {warm_iter}.")
        if max_iter <= 0:
            raise ValueError(f"max_iter must be positive, got {max_iter}.")
        if checkpoint <= 0:
            raise ValueError(f"checkpoint must be positive, got {checkpoint}.")

        self.gamma = gamma
        self.lambda1 = float(lambda1)
        self.warmstart_iter = warmstart_iter
        self.warmstart_lr = warmstart_lr
        self.warmstart_lambda1 = lambda1 if warmstart_lambda1 is None else warmstart_lambda1
        self.logll_continuation_enabled = logll_continuation_enabled
        self.logll_continuation_shrink = logll_continuation_shrink
        self.logll_continuation_max_steps = logll_continuation_max_steps
        self.logll_continuation_min_lambda1 = logll_continuation_min_lambda1
        self.logll_continuation_min_gamma = logll_continuation_min_gamma
        self.eps_loss = eps_loss
        self.T = int(T)
        self.T_data_only = self.T if T_data_only is None else int(T_data_only)
        self.T_feedback = self.T if T_feedback is None else int(T_feedback)
        self.s = s
        self.s_data_only = s if s_data_only is None else s_data_only
        self.s_feedback = s if s_feedback is None else s_feedback
        self.mu_init = float(mu_init)
        self.mu_factor = float(mu_factor)
        self.warm_iter = int(warm_iter)
        self.max_iter = int(max_iter)
        self.warm_iter_feedback = self.warm_iter if warm_iter_feedback is None else int(warm_iter_feedback)
        self.max_iter_feedback = self.max_iter if max_iter_feedback is None else int(max_iter_feedback)
        self.checkpoint = int(checkpoint)
        self.beta_1 = float(beta_1)
        self.beta_2 = float(beta_2)
        self.rho_max = 1e16
        self.h_tol = 1e-8
        self.device = torch.device("cpu")
        self._global_iter = 0

    def _dagma_acyclicity_torch(
        self,
        W_t: torch.Tensor,
        s_value: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        d = W_t.shape[0]
        identity = torch.eye(d, dtype=self.dtype, device=self.device)
        M = s_value * identity - W_t * W_t
        sign, logabsdet = torch.linalg.slogdet(M)
        if torch.any(sign <= 0):
            raise RuntimeError(
                "DAGMA_NLL encountered an invalid M-matrix domain: slogdet sign <= 0. "
                "Try a smaller learning rate or a larger s value."
            )
        h = -logabsdet + d * np.log(s_value)
        return h, M

    @staticmethod
    def _expand_s_schedule(
        schedule: float | Sequence[float],
        T: int,
    ) -> list[float]:
        if isinstance(schedule, Sequence) and not isinstance(schedule, (str, bytes)):
            values = [float(item) for item in schedule]
            if not values:
                raise ValueError("s schedule must not be empty.")
            if len(values) < T:
                values = values + [values[-1]] * (T - len(values))
            else:
                values = values[:T]
        else:
            values = [float(schedule)] * T
        if any(value <= 0.0 for value in values):
            raise ValueError(f"All s schedule values must be positive, got {values}.")
        return values

    def _resolve_s_schedule(self, T: int, penalties: Optional[List[DagmaPenalty]]) -> list[float]:
        schedule = self.s_feedback if penalties else self.s_data_only
        return self._expand_s_schedule(schedule, T)

    def _get_nonlinear_fit_kwargs(
        self,
        penalties: Optional[List[DagmaPenalty]] = None,
    ) -> dict[str, Any]:
        outer_iter = self.T_feedback if penalties else self.T_data_only
        return {
            "T": int(outer_iter),
            "mu_init": float(self.mu_init),
            "mu_factor": float(self.mu_factor),
            "s": self._resolve_s_schedule(outer_iter, penalties),
            "warm_iter": int(self.warm_iter_feedback if penalties else self.warm_iter),
            "max_iter": int(self.max_iter_feedback if penalties else self.max_iter),
            "checkpoint": int(self.checkpoint),
        }

    def _build_linear_terms(
        self,
        X_t: torch.Tensor,
        W_t: torch.Tensor,
        penalties: Optional[List[DagmaPenalty]],
        s_value: float,
    ) -> dict[str, torch.Tensor]:
        d = W_t.shape[0]
        diff = X_t - X_t @ W_t
        mse = torch.mean(diff ** 2, dim=0)
        identity = torch.eye(d, dtype=self.dtype, device=self.device)
        _, logabsdet = torch.linalg.slogdet(identity - W_t)
        loss_nll = 0.5 * torch.sum(torch.log(mse + 1e-16)) - logabsdet

        abs_w = torch.abs(W_t)
        cond = abs_w <= self.gamma
        gamma_cap = torch.tensor(self.gamma / 2, dtype=self.dtype, device=self.device)
        mcp_val = torch.where(
            cond,
            abs_w - (abs_w ** 2) / (2 * self.gamma),
            gamma_cap,
        )
        reg_mcp = float(self.lambda1) * torch.sum(mcp_val)

        expert_loss = torch.tensor(0.0, dtype=self.dtype, device=self.device)
        if penalties:
            for penalty in penalties:
                expert_loss = expert_loss + penalty.value_torch(W_t)

        h, _ = self._dagma_acyclicity_torch(W_t, s_value=s_value)
        return {
            "nll_loss": loss_nll,
            "mcp_reg": reg_mcp,
            "penalty": expert_loss,
            "h": h,
        }

    def _minimize_dagma_objective(
        self,
        X_t: torch.Tensor,
        W_start: torch.Tensor,
        penalties: Optional[List[DagmaPenalty]],
        *,
        mu: float,
        s_value: float,
        max_iter: int,
        lr: float,
        beta_1: float,
        beta_2: float,
        checkpoint: int,
        tol: float = 1e-6,
    ) -> tuple[torch.Tensor, list[dict[str, Any]], bool]:
        W_t = W_start.detach().clone().requires_grad_(True)
        optimizer = torch.optim.AdamW([W_t], lr=lr, betas=(beta_1, beta_2))
        obj_prev = 1e16
        stage_history: list[dict[str, Any]] = []
        last_valid = W_start.detach().clone()

        for inner_step in range(1, max_iter + 1):
            optimizer.zero_grad()
            try:
                terms = self._build_linear_terms(X_t, W_t, penalties, s_value)
            except RuntimeError:
                return last_valid, stage_history, False

            objective = mu * (terms["nll_loss"] + terms["mcp_reg"] + terms["penalty"]) + terms["h"]
            objective.backward()
            optimizer.step()

            with torch.no_grad():
                W_t.fill_diagonal_(0.0)

            with torch.no_grad():
                last_valid.copy_(W_t.detach())

            if inner_step % checkpoint == 0 or inner_step == max_iter:
                with torch.no_grad():
                    final_terms = self._build_linear_terms(X_t, W_t.detach(), penalties, s_value)
                    obj_new_t = mu * (
                        final_terms["nll_loss"] + final_terms["mcp_reg"] + final_terms["penalty"]
                    ) + final_terms["h"]
                    obj_new = float(obj_new_t.item())
                    iter_increment = checkpoint if inner_step % checkpoint == 0 else inner_step % checkpoint
                    self._global_iter += iter_increment
                    stage_history.append(
                        {
                            "iter": self._global_iter,
                            "mu": float(mu),
                            "score": float(final_terms["nll_loss"].item()),
                            "nll_loss": float(final_terms["nll_loss"].item()),
                            "l1": float(final_terms["mcp_reg"].item()),
                            "mcp_reg": float(final_terms["mcp_reg"].item()),
                            "h": float(final_terms["h"].item()),
                            "penalty": float(final_terms["penalty"].item()),
                            "obj": obj_new,
                            "mu_score": float(mu * final_terms["nll_loss"].item()),
                            "mu_l1": float(mu * final_terms["mcp_reg"].item()),
                            "mu_penalty": float(mu * final_terms["penalty"].item()),
                            "w_max": float(torch.max(torch.abs(W_t)).item()),
                            "w_nnz": int(torch.count_nonzero(W_t).item()),
                            "s": float(s_value),
                        }
                    )
                    if np.abs((obj_prev - obj_new) / obj_prev) <= tol:
                        break
                    obj_prev = obj_new
        return W_t.detach(), stage_history, True

    def _fit_linear_l2_l1_warmstart(
        self,
        X: np.ndarray,
        W_init: Optional[np.ndarray] = None,
        lr: Optional[float] = None,
        max_iter: Optional[int] = None,
        lambda1: Optional[float] = None,
    ) -> tuple[np.ndarray, list[dict[str, Any]]]:
        return NOTEARS._fit_linear_l2_l1_warmstart(
            self,
            X,
            W_init=W_init,
            lr=lr,
            max_iter=max_iter,
            lambda1=lambda1,
        )

    @staticmethod
    def evaluate_nll(
        X: np.ndarray,
        W: np.ndarray | None,
        dtype: torch.dtype = torch.double,
    ) -> float | None:
        return NOTEARS.evaluate_nll(X, W, dtype=dtype)

    def _fit_linear_data_only_step(
        self,
        X: np.ndarray,
        *,
        W_init: Optional[np.ndarray],
        lr: Optional[float],
        T_override: int,
        lambda1: float,
        gamma: float,
    ) -> tuple[np.ndarray, list[dict[str, Any]]]:
        saved_lambda1 = float(self.lambda1)
        saved_gamma = self.gamma
        try:
            self.lambda1 = float(lambda1)
            self.gamma = float(gamma)
            return self._fit_linear(X, W_init=W_init, lr=lr, T_override=T_override)
        finally:
            self.lambda1 = saved_lambda1
            self.gamma = saved_gamma

    def _fit_linear(
        self,
        X: np.ndarray,
        penalties: Optional[List[DagmaPenalty]] = None,
        W_init: Optional[np.ndarray] = None,
        lr: Optional[float] = None,
        T_override: Optional[int] = None,
    ) -> tuple[np.ndarray, list[dict[str, Any]]]:
        _, d = X.shape
        X_centered = X - np.mean(X, axis=0)
        X_t = torch.tensor(X_centered, dtype=self.dtype, device=self.device)

        if W_init is None:
            W_t = torch.zeros((d, d), dtype=self.dtype, device=self.device)
        else:
            W_init_safe = np.array(W_init, copy=True)
            np.fill_diagonal(W_init_safe, 0.0)
            W_t = torch.tensor(W_init_safe, dtype=self.dtype, device=self.device)

        opt_lr = lr if lr is not None else (self.lr if self.lr is not None else 0.0003)
        history: list[dict[str, Any]] = []

        outer_iter = self.T_feedback if penalties else self.T
        if T_override is not None:
            outer_iter = int(T_override)
        s_schedule = self._resolve_s_schedule(outer_iter, penalties)
        mu = self.mu_init
        warm_iter = self.warm_iter_feedback if penalties else self.warm_iter
        final_iter = self.max_iter_feedback if penalties else self.max_iter
        self._global_iter = 0

        for step in range(outer_iter):
            current_s = float(s_schedule[step])
            current_lr = opt_lr
            retries = 0
            success = False
            stage_history: list[dict[str, Any]] = []
            inner_steps = int(final_iter if step == outer_iter - 1 else warm_iter)

            while not success:
                W_candidate, stage_history, success = self._minimize_dagma_objective(
                    X_t,
                    W_t,
                    penalties,
                    mu=mu,
                    s_value=current_s,
                    max_iter=inner_steps,
                    lr=current_lr,
                    beta_1=self.beta_1,
                    beta_2=self.beta_2,
                    checkpoint=self.checkpoint,
                )
                if success:
                    W_t = W_candidate
                    break

                retries += 1
                current_lr *= 0.5
                current_s += 0.1
                if current_lr <= 1e-8 or retries > 25:
                    raise RuntimeError(
                        "DAGMA_NLL failed to keep iterates inside the DAGMA domain. "
                        "Try a smaller learning rate or a larger s schedule."
                    )
                if self.verbose:
                    print(
                        f"[Linear-DAGMA-NLL] Retrying outer step {step} with lr={current_lr:.2e}, s={current_s:.2f}"
                    )

            for rec in stage_history:
                rec["outer_step"] = step + 1
                rec["inner_budget"] = inner_steps
            history.extend(stage_history)
            latest = stage_history[-1]

            if self.verbose:
                print(
                    f"[Linear-DAGMA-NLL] Iter {step}: "
                    f"mu={mu:.2e}, s={current_s:.2f}, obj={latest['obj']:.6e}, "
                    f"h={latest['h']:.2e}, penalty={latest['penalty']:.2e}, budget={inner_steps}"
                )

            mu *= self.mu_factor

        return W_t.detach().cpu().numpy(), history

    def fit(self, data: DataFrame, lr: Optional[float] = None) -> None:
        if self.variant == "nonlinear":
            resolved_lr = lr if lr is not None else self.lr
            X = data.values.astype(np.float64)
            columns = list(data.columns)
            warmstart_history: list[dict[str, Any]] = []
            W_init: np.ndarray | None = None

            if self.warmstart_iter > 0:
                W_init, warmstart_history = self._fit_linear_l2_l1_warmstart(X)
                for rec in warmstart_history:
                    rec["phase"] = "warmstart_l2_l1"

            W_est, history = self._fit_nonlinear(X, W_init=W_init, lr=resolved_lr)
            for rec in history:
                rec["phase"] = "data_only"

            self.loss_history = warmstart_history + history
            self.W_est_raw = W_est.copy()

            W_est = W_est.copy()
            W_est[np.abs(W_est) < self.w_threshold] = 0
            self.W_est = W_est
            self.graph = (W_est != 0).astype(int)
            self.columns = columns
            return

        resolved_lr = lr if lr is not None else self.lr
        X = data.values.astype(np.float64)
        columns = list(data.columns)
        T_override = self.T_data_only
        warmstart_history: list[dict[str, Any]] = []
        W_init: np.ndarray | None = None

        if self.warmstart_iter > 0:
            W_init, warmstart_history = self._fit_linear_l2_l1_warmstart(X)
            for rec in warmstart_history:
                rec["phase"] = "warmstart_l2_l1"

        if self.logll_continuation_enabled:
            max_steps = self.logll_continuation_max_steps
            if max_steps is None:
                max_steps = 25
            if max_steps <= 0:
                raise ValueError(
                    "logll_continuation_max_steps must be positive when continuation is enabled."
                )

            continuation_lambda1 = float(self.lambda1)
            continuation_gamma = float(self.gamma)
            best_nll: float | None = None
            best_W_est: np.ndarray | None = None
            history: list[dict[str, Any]] = []

            for continuation_step in range(1, max_steps + 1):
                W_candidate, step_history = self._fit_linear_data_only_step(
                    X,
                    W_init=W_init,
                    lr=resolved_lr,
                    T_override=T_override,
                    lambda1=continuation_lambda1,
                    gamma=continuation_gamma,
                )
                candidate_nll = self.evaluate_nll(X, W_candidate, dtype=self.dtype)
                accepted = best_nll is None or (
                    candidate_nll is not None and best_nll is not None and candidate_nll < best_nll
                ) or (best_nll is None and candidate_nll is not None)

                if best_nll is None and candidate_nll is not None:
                    accepted = True

                phase_name = f"data_only_cont_{continuation_step}"
                for rec in step_history:
                    rec["phase"] = phase_name
                    rec["schedule_lambda1"] = float(continuation_lambda1)
                    rec["schedule_gamma"] = float(continuation_gamma)
                    rec["continuation_step"] = continuation_step
                    rec["continuation_nll"] = candidate_nll
                    rec["continuation_accepted"] = bool(accepted)
                history.extend(step_history)

                if accepted:
                    best_W_est = W_candidate
                    best_nll = candidate_nll
                    W_init = W_candidate
                else:
                    break

                next_lambda1 = float(continuation_lambda1 * self.logll_continuation_shrink)
                next_gamma = float(continuation_gamma * self.logll_continuation_shrink)
                if self.logll_continuation_min_lambda1 is not None:
                    next_lambda1 = max(next_lambda1, float(self.logll_continuation_min_lambda1))
                if self.logll_continuation_min_gamma is not None:
                    next_gamma = max(next_gamma, float(self.logll_continuation_min_gamma))

                if np.isclose(next_lambda1, continuation_lambda1) and np.isclose(next_gamma, continuation_gamma):
                    break

                continuation_lambda1 = next_lambda1
                continuation_gamma = next_gamma

            if best_W_est is None:
                raise RuntimeError("LOGLL continuation did not produce an accepted data-only solution.")
            W_est = best_W_est
        else:
            W_est, history = self._fit_linear(X, W_init=W_init, lr=resolved_lr, T_override=T_override)
            for rec in history:
                rec["phase"] = "data_only"

        self.loss_history = warmstart_history + history
        self.W_est_raw = W_est.copy()

        W_est = W_est.copy()
        W_est[np.abs(W_est) < self.w_threshold] = 0
        self.W_est = W_est
        self.graph = (W_est != 0).astype(int)
        self.columns = columns

    def fit_with_explanations(
        self,
        data: DataFrame,
        explanations: Optional[List[Explanation]] = None,
        penalties: Optional[List[Penalty]] = None,
        normalize_penalties: bool = True,
        recency_weight: float = 1.0,
        encourage_coeff: float = 1.0,
        discourage_coeff: float = 1.0,
        attr_threshold: float = 0.1,
        tau: float = 0.4,
        lr: Optional[float] = None,
    ) -> None:
        super().fit_with_explanations(
            data,
            explanations=explanations,
            penalties=penalties,
            normalize_penalties=normalize_penalties,
            recency_weight=recency_weight,
            encourage_coeff=encourage_coeff,
            discourage_coeff=discourage_coeff,
            attr_threshold=attr_threshold,
            tau=tau,
            lr=lr,
        )