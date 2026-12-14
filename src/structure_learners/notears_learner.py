from typing import Any, List, Optional
import numpy as np
import scipy.linalg as slin
import scipy.optimize as sopt
import torch
from pandas import DataFrame

from structure_learners.structure_learners import StructureLearner
from penalties import (
    Penalty, NoCausalEffectPenalty, HasCausalEffectPenalty,
    IntegratedGradientsPenalty,
    NoClusterCausalEffectPenalty, HasClusterCausalEffectPenalty,
    PathThroughMediatorPenalty,
)
from structure_learners.notears_penalties import NotearsPenalty
from explainer import Explanation

# Import the exact likelihood-based losses from Deng et al. (2024)
# These replace the standard least-squares (MSE) and L1 penalties.
from structure_learners.score import loss_fn, nl_loss_fn, reg_fn

class NOTEARS(StructureLearner):
    """
    Explanatory Interactive NOTEARS implementation aligned with Likelihood-based 
    Differentiable Structure Learning (Deng et al., 2024).

    This class extends the standard continuous structure learning paradigm by:
    1. Replacing the biased MSE loss with the Negative Log-Likelihood (NLL) to guarantee 
       consistent recovery of the Markov Equivalence Class (MEC) under arbitrary noise variances.
    2. Replacing the L1 penalty with the quasi-MCP (Minimax Concave Penalty) to guarantee 
       convergence to the sparsest DAG in the MEC.
    3. Natively injecting differentiable explanatory penalties into the Augmented Lagrangian 
       loop to break MEC symmetries and reach the Explanatory Equivalence Class (EEC).

    Supports both a linear and a nonlinear (MLP-based) variant.
    """

    VALID_VARIANTS = ("linear", "nonlinear")

    def __init__(
        self,
        variant: str = "linear",
        lambda1: float = 0.02,
        lambda1_feedback: Optional[float] = None,
        use_cosine_weighting: bool = False,
        warmstart_iter: int = 0,
        warmstart_lr: Optional[float] = None,
        warmstart_lambda1: Optional[float] = None,
        gamma: float = 0.2,         # Sharpness hyperparameter for the quasi-MCP penalty
        lambda2: float = 0.005,     # L2 weight decay for deep layers in the nonlinear variant
        hidden_dims: Optional[List[int]] = None,
        bias: bool = True,
        dtype: torch.dtype = torch.double,
        w_threshold: float = 0.3,
        lr: Optional[float] = None,
        feedback_lr: Optional[float] = None,
        main_iter: int = 100,       # Maximum number of Augmented Lagrangian iterations
        main_iter_data_only: Optional[int] = None,
        main_iter_feedback: Optional[int] = None,
        logll_continuation_enabled: bool = False,
        logll_continuation_shrink: float = 0.5,
        logll_continuation_max_steps: Optional[int] = None,
        logll_continuation_min_lambda1: Optional[float] = None,
        logll_continuation_min_gamma: Optional[float] = None,
        eps_loss: float = 1e-3,
        rho_max: float = 1e16,      # Maximum penalty coefficient for acyclicity
        h_tol: float = 1e-8,        # Tolerance for acyclicity violation
        verbose: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if variant not in self.VALID_VARIANTS:
            raise ValueError(f"Unknown variant '{variant}'. Must be one of {self.VALID_VARIANTS}.")
            
        self.variant = variant
        self.lambda1 = lambda1
        self.lambda1_feedback = lambda1_feedback
        self.use_cosine_weighting = use_cosine_weighting
        self.warmstart_iter = warmstart_iter
        self.warmstart_lr = warmstart_lr
        self.warmstart_lambda1 = lambda1 if warmstart_lambda1 is None else warmstart_lambda1
        self.gamma = gamma
        self.lambda2 = lambda2
        self.hidden_dims = hidden_dims if hidden_dims is not None else [40]
        self.bias = bias
        self.dtype = dtype
        self.w_threshold = w_threshold
        self.lr = lr
        self.feedback_lr = feedback_lr
        self.main_iter = main_iter
        self.main_iter_data_only = main_iter if main_iter_data_only is None else main_iter_data_only
        self.main_iter_feedback = main_iter if main_iter_feedback is None else main_iter_feedback
        if not 0.0 < logll_continuation_shrink < 1.0:
            raise ValueError(
                "logll_continuation_shrink must be in (0, 1), "
                f"got {logll_continuation_shrink}."
            )
        self.logll_continuation_enabled = logll_continuation_enabled
        self.logll_continuation_shrink = logll_continuation_shrink
        self.logll_continuation_max_steps = logll_continuation_max_steps
        self.logll_continuation_min_lambda1 = logll_continuation_min_lambda1
        self.logll_continuation_min_gamma = logll_continuation_min_gamma
        self.eps_loss = eps_loss
        self.rho_max = rho_max
        self.h_tol = h_tol
        self.verbose = verbose
        
        self.W_est = None          # Final thresholded adjacency matrix
        self.W_est_raw = None      # Unthresholded continuous matrix (used for warm-starting)
        self.loss_history: List[dict] = []
        
        # Determine device for nonlinear torch operations
        self.device = torch.device("cpu")

    def _fit_linear_l2_l1_warmstart(
        self,
        X: np.ndarray,
        W_init: Optional[np.ndarray] = None,
        lr: Optional[float] = None,
        max_iter: Optional[int] = None,
        lambda1: Optional[float] = None,
    ) -> tuple[np.ndarray, list[dict[str, Any]]]:
        """Run a paper-faithful LS+L1 NOTEARS warm start for the linear model."""
        n, d = X.shape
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

        rho, alpha, h_val = 0.8, 0.0, float("inf")
        opt_lr = lr if lr is not None else (self.warmstart_lr if self.warmstart_lr is not None else (self.lr if self.lr is not None else 0.005))
        l1_weight = self.warmstart_lambda1 if lambda1 is None else lambda1
        inner_iter = 500
        tol = 1e-4
        history: list[dict[str, Any]] = []
        prev_total_loss: float | None = None
        outer_iter = self.warmstart_iter if max_iter is None else max_iter

        for step in range(outer_iter):
            while rho < self.rho_max:
                W_backup = W_t.detach().clone()
                opt = torch.optim.Adam([W_t], lr=opt_lr)

                for _ in range(inner_iter):
                    opt.zero_grad()
                    loss_l2 = loss_fn.l2_loss(W_t, X_t)
                    reg_l1 = reg_fn.l1_reg(W_t, lambda1=l1_weight)
                    h = _h_torch(W_t)
                    penalty_aug = 0.5 * rho * h * h + alpha * h
                    total_loss = loss_l2 + reg_l1 + penalty_aug
                    total_loss.backward()
                    opt.step()

                    with torch.no_grad():
                        W_t.fill_diagonal_(0.0)

                    if W_t.grad is not None and W_t.grad.norm() < tol:
                        break

                with torch.no_grad():
                    h_new = _h_torch(W_t).item()

                threshold = 0.25 * h_val
                if h_new > threshold:
                    rho *= 10
                    with torch.no_grad():
                        W_t.copy_(W_backup)
                else:
                    break

            h_val = h_new
            alpha += rho * h_val
            current_total_loss = float(total_loss.item())
            loss_delta = None if prev_total_loss is None else abs(current_total_loss - prev_total_loss)
            history.append(
                {
                    "loss": current_total_loss,
                    "loss_delta": loss_delta,
                    "h": h_val,
                    "rho": rho,
                    "alpha": alpha,
                    "l2_loss": float(loss_l2.item()),
                    "l1_reg": float(reg_l1.item()),
                    "penalty": 0.0,
                }
            )

            if self.verbose:
                print(
                    f"[Linear-NOTEARS-L2L1-Warmstart] Iter {step}: "
                    f"loss={current_total_loss:.6e}, "
                    f"d_loss={loss_delta if loss_delta is not None else float('nan'):.2e}, "
                    f"h={h_val:.2e}, rho={rho:.2e}"
                )

            if loss_delta is not None and loss_delta < self.eps_loss:
                break

            prev_total_loss = current_total_loss
            if h_val <= self.h_tol or rho >= self.rho_max:
                break

        return W_t.detach().cpu().numpy(), history

    @staticmethod
    def evaluate_nll(
        X: np.ndarray,
        W: np.ndarray | None,
        dtype: torch.dtype = torch.double,
    ) -> float | None:
        """Evaluate the linear NOTEARS profile NLL on a fixed weighted adjacency."""
        if W is None:
            return None

        X_centered = X - np.mean(X, axis=0)
        X_t = torch.tensor(X_centered, dtype=dtype)
        W_t = torch.tensor(W, dtype=dtype)

        diff = X_t - X_t @ W_t
        mse = torch.mean(diff ** 2, dim=0)
        d = W_t.shape[0]
        identity = torch.eye(d, dtype=dtype)
        _, logabsdet = torch.linalg.slogdet(identity - W_t)
        loss_nll = 0.5 * torch.sum(torch.log(mse + 1e-16)) - logabsdet
        return float(loss_nll.item())

    def _fit_linear_data_only_step(
        self,
        X: np.ndarray,
        *,
        W_init: Optional[np.ndarray],
        lr: Optional[float],
        max_iter: int,
        lambda1: float,
        gamma: float,
    ) -> tuple[np.ndarray, list[dict[str, Any]]]:
        saved_lambda1 = self.lambda1
        saved_gamma = self.gamma
        try:
            self.lambda1 = float(lambda1)
            self.gamma = float(gamma)
            return self._fit_linear(X, W_init=W_init, lr=lr, max_iter=max_iter)
        finally:
            self.lambda1 = saved_lambda1
            self.gamma = saved_gamma

    @staticmethod
    def _penalty_family_name(penalty: Penalty) -> str:
        if isinstance(penalty, HasCausalEffectPenalty):
            return "HasCausalEffect"
        if isinstance(penalty, NoCausalEffectPenalty):
            return "NoCausalEffect"
        if isinstance(penalty, HasClusterCausalEffectPenalty):
            return "HasClusterCausalEffect"
        if isinstance(penalty, NoClusterCausalEffectPenalty):
            return "NoClusterCausalEffect"
        if isinstance(penalty, PathThroughMediatorPenalty):
            return "PathThroughMediator"
        if isinstance(penalty, IntegratedGradientsPenalty):
            return "IntegratedGradients"
        return type(penalty).__name__

    @staticmethod
    def _grad_cosine_similarity(
        grad_a: "torch.Tensor",
        grad_b: "torch.Tensor",
        eps: float = 1e-16,
    ) -> float | None:
        vec_a = grad_a.reshape(-1)
        vec_b = grad_b.reshape(-1)
        norm_a = torch.linalg.norm(vec_a)
        norm_b = torch.linalg.norm(vec_b)
        if norm_a.item() <= eps or norm_b.item() <= eps:
            return None
        cosine = torch.dot(vec_a, vec_b) / (norm_a * norm_b)
        return float(cosine.item())

    @staticmethod
    def _cosine_scale_multiplier(
        cosine_ema: float | None,
        enabled: bool = True,
        min_scale: float = 0.25,
        max_scale: float = 1.25,
        scale_strength: float = 0.5,
    ) -> float:
        if not enabled or cosine_ema is None:
            return 1.0
        bounded = max(-1.0, min(1.0, float(cosine_ema)))
        scale = 1.0 + scale_strength * bounded
        return float(min(max(scale, min_scale), max_scale))

    def _build_linear_step_penalty_signal(
        self,
        loss_nll: "torch.Tensor",
        W_t: "torch.Tensor",
        penalties: Optional[List[NotearsPenalty]],
        ema_decay: float = 0.8,
    ) -> tuple["torch.Tensor", dict | None, list[tuple[NotearsPenalty, float, float | None, float]]]:
        expert_loss = torch.tensor(0.0, dtype=W_t.dtype, device=W_t.device)
        if not penalties:
            return expert_loss, None, []

        data_grad = torch.autograd.grad(loss_nll, W_t, retain_graph=True)[0]
        data_grad_norm = float(torch.linalg.norm(data_grad.reshape(-1)).item())
        column_names = getattr(self, "columns", None)

        item_summaries: list[dict] = []
        pending_updates: list[tuple[NotearsPenalty, float, float | None, float]] = []
        total_penalty_grad: torch.Tensor | None = None

        for idx, penalty in enumerate(penalties):
            penalty_value = penalty.value_torch(W_t)
            expert_loss = expert_loss + penalty_value
            penalty_grad = torch.autograd.grad(penalty_value, W_t, retain_graph=True)[0]

            cosine = None
            if self.use_cosine_weighting:
                cosine = self._grad_cosine_similarity(data_grad, penalty_grad)
            previous_ema = getattr(penalty, "_cosine_ema", None)
            if not self.use_cosine_weighting:
                cosine_ema = None
            elif cosine is None:
                cosine_ema = previous_ema if isinstance(previous_ema, (int, float)) else None
            elif isinstance(previous_ema, (int, float)):
                cosine_ema = float(ema_decay * float(previous_ema) + (1.0 - ema_decay) * cosine)
            else:
                cosine_ema = float(cosine)

            base_coeff = float(getattr(penalty, "_base_coeff", penalty.coeff))
            scale_multiplier = self._cosine_scale_multiplier(
                cosine_ema,
                enabled=self.use_cosine_weighting,
            )
            next_coeff = float(base_coeff * scale_multiplier)

            if total_penalty_grad is None:
                total_penalty_grad = penalty_grad.detach().clone()
            else:
                total_penalty_grad = total_penalty_grad + penalty_grad.detach()

            item_summaries.append(
                {
                    "index": idx,
                    "penalty_id": getattr(penalty, "_penalty_id", None),
                    "family": self._penalty_family_name(penalty),
                    "description": penalty.describe(column_names),
                    "coeff": float(penalty.coeff),
                    "next_coeff": next_coeff,
                    "base_coeff": base_coeff,
                    "scale_multiplier": scale_multiplier,
                    "cosine_with_data": cosine,
                    "cosine_ema": cosine_ema,
                    "penalty_value": float(penalty_value.item()),
                    "grad_norm": float(torch.linalg.norm(penalty_grad.reshape(-1)).item()),
                }
            )
            pending_updates.append((penalty, next_coeff, cosine_ema, scale_multiplier))

        total_penalty_grad_norm = None
        total_penalty_cosine = None
        if total_penalty_grad is not None:
            total_penalty_grad_norm = float(torch.linalg.norm(total_penalty_grad.reshape(-1)).item())
            total_penalty_cosine = self._grad_cosine_similarity(data_grad, total_penalty_grad)

        return expert_loss, {
            "data_grad_norm": data_grad_norm,
            "total_penalty_value": float(expert_loss.item()),
            "total_penalty_grad_norm": total_penalty_grad_norm,
            "data_vs_total_penalty_cosine": total_penalty_cosine,
            "items": item_summaries,
        }, pending_updates

    def _collect_linear_gradient_alignment(
        self,
        X_t: "torch.Tensor",
        W_t: "torch.Tensor",
        penalties: Optional[List[NotearsPenalty]],
    ) -> dict | None:
        if not penalties:
            return None

        W_eval = W_t.detach().clone().requires_grad_(True)
        diff = X_t - X_t @ W_eval
        mse = torch.mean(diff ** 2, dim=0)
        d = W_eval.shape[0]
        identity = torch.eye(d, dtype=W_eval.dtype, device=W_eval.device)
        _, logabsdet = torch.linalg.slogdet(identity - W_eval)
        loss_nll = 0.5 * torch.sum(torch.log(mse + 1e-16)) - logabsdet
        data_grad = torch.autograd.grad(loss_nll, W_eval, retain_graph=True)[0]

        family_losses: dict[str, torch.Tensor] = {}
        item_summaries: list[dict] = []
        column_names = getattr(self, "columns", None)

        for idx, penalty in enumerate(penalties):
            family = self._penalty_family_name(penalty)
            penalty_value = penalty.value_torch(W_eval)
            if family in family_losses:
                family_losses[family] = family_losses[family] + penalty_value
            else:
                family_losses[family] = penalty_value

            penalty_grad = torch.autograd.grad(
                penalty_value,
                W_eval,
                retain_graph=True,
            )[0]
            item_summaries.append(
                {
                    "index": idx,
                    "penalty_id": getattr(penalty, "_penalty_id", None),
                    "family": family,
                    "description": penalty.describe(column_names),
                    "coeff": float(penalty.coeff),
                    "penalty_value": float(penalty_value.item()),
                    "grad_norm": float(torch.linalg.norm(penalty_grad.reshape(-1)).item()),
                    "cosine_with_data": self._grad_cosine_similarity(data_grad, penalty_grad),
                }
            )

        family_summaries: dict[str, dict] = {}
        family_names = list(family_losses.keys())
        for family_idx, family in enumerate(family_names):
            family_grad = torch.autograd.grad(
                family_losses[family],
                W_eval,
                retain_graph=True,
            )[0]
            family_summaries[family] = {
                "penalty_value": float(family_losses[family].item()),
                "grad_norm": float(torch.linalg.norm(family_grad.reshape(-1)).item()),
                "cosine_with_data": self._grad_cosine_similarity(data_grad, family_grad),
            }

        total_penalty_loss = torch.tensor(0.0, dtype=W_eval.dtype, device=W_eval.device)
        for family_loss in family_losses.values():
            total_penalty_loss = total_penalty_loss + family_loss
        total_penalty_grad = torch.autograd.grad(total_penalty_loss, W_eval)[0]
        return {
            "data_grad_norm": float(torch.linalg.norm(data_grad.reshape(-1)).item()),
            "total_penalty_value": float(total_penalty_loss.item()),
            "total_penalty_grad_norm": float(torch.linalg.norm(total_penalty_grad.reshape(-1)).item()),
            "data_vs_total_penalty_cosine": self._grad_cosine_similarity(data_grad, total_penalty_grad),
            "families": family_summaries,
            "items": item_summaries,
        }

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
        )
        for attr in runtime_attrs:
            if hasattr(source, attr):
                setattr(target, attr, getattr(source, attr))

    @staticmethod
    def _wrap_penalties(penalties: list) -> List[NotearsPenalty]:
        """
        Wrap generic interactive penalties into NOTEARS-specific equivalents.
        
        This step ensures that the generic logical constraints provided by the expert 
        (e.g., 'NoCausalEffectPenalty') are mapped to the specific matrix calculus 
        (numpy/torch) required by the NOTEARS objective function.
        """
        from structure_learners.notears_penalties import (
            TotalCausalEffectPenalty,
            HasCausalEffectNotearsPenalty,
            IntegratedGradientsNotearsPenalty,
            NoClusterCausalEffectNotearsPenalty,
            HasClusterCausalEffectNotearsPenalty,
            PathThroughMediatorNotearsPenalty,
        )
        wrapped: List[NotearsPenalty] = []
        for p in penalties:
            if isinstance(p, NotearsPenalty):
                wrapped_penalty = p
            elif isinstance(p, NoCausalEffectPenalty):
                wrapped_penalty = TotalCausalEffectPenalty(
                    pairs=p.pairs,
                    coeff=p.coeff,
                    tau=p.tau,
                    alpha=p.alpha,
                    mode=p.mode,
                    eps=p.eps,
                )
            elif isinstance(p, HasCausalEffectPenalty):
                wrapped_penalty = HasCausalEffectNotearsPenalty(
                    pairs=p.pairs,
                    coeff=p.coeff,
                    tau=p.tau,
                    eps=p.eps,
                )
            elif isinstance(p, IntegratedGradientsPenalty):
                wrapped_penalty = IntegratedGradientsNotearsPenalty(
                    pairs=p.pairs,
                    target_effects=p.target_effects,
                    coeff=p.coeff,
                    eps=p.eps,
                )
            elif isinstance(p, NoClusterCausalEffectPenalty):
                wrapped_penalty = NoClusterCausalEffectNotearsPenalty(
                    source_cluster=p.source_cluster,
                    target_cluster=p.target_cluster,
                    coeff=p.coeff,
                    eps=p.eps,
                )
            elif isinstance(p, HasClusterCausalEffectPenalty):
                wrapped_penalty = HasClusterCausalEffectNotearsPenalty(
                    source_cluster=p.source_cluster,
                    target_cluster=p.target_cluster,
                    coeff=p.coeff,
                    tau=p.tau,
                    alpha=p.alpha,
                    eps=p.eps,
                )
            elif isinstance(p, PathThroughMediatorPenalty):
                wrapped_penalty = PathThroughMediatorNotearsPenalty(
                    source=p.source,
                    target=p.target,
                    mediators=p.mediators,
                    coeff=p.coeff,
                    tau=p.tau,
                    min_segment_length=p.min_segment_length,
                    max_segment_length=p.max_segment_length,
                    forbid_direct_edge=p.forbid_direct_edge,
                    direct_edge_beta=p.direct_edge_beta,
                )
            else:
                raise TypeError(f"Cannot use {type(p).__name__} with NOTEARS.")

            NOTEARS._copy_penalty_runtime_metadata(p, wrapped_penalty)
            wrapped.append(wrapped_penalty)
        return wrapped
    
    def _fit_linear(
        self,
        X: np.ndarray,
        penalties: Optional[List[NotearsPenalty]] = None,
        W_init: Optional[np.ndarray] = None,
        lr: Optional[float] = None,
        max_iter: Optional[int] = None,
    ) -> tuple:
        """
        Executes the Augmented Lagrangian optimization for the Linear Likelihood objective
        entirely in PyTorch using the Adam optimizer and automatic differentiation.
        """
        n, d = X.shape
        
        # Center data (crucial for Profile Log-Likelihood)
        X_centered = X - np.mean(X, axis=0)
        X_t = torch.tensor(X_centered, dtype=self.dtype, device=self.device)

        # Initialize W as a differentiable PyTorch parameter
        if W_init is None:
            W_t = torch.zeros((d, d), dtype=self.dtype, device=self.device, requires_grad=True)
        else:
            W_init_safe = np.array(W_init, copy=True)
            np.fill_diagonal(W_init_safe, 0.0)
            W_t = torch.tensor(W_init_safe, dtype=self.dtype, device=self.device, requires_grad=True)

        def _h_torch(W):
            """Continuous acyclicity constraint: h(W) = Tr(e^(W * W)) - d = 0"""
            M = W * W
            # Taylor expansion approximation for numerical stability
            d_t = torch.tensor(d, dtype=self.dtype, device=self.device)
            E = torch.matrix_power(torch.eye(d, dtype=self.dtype, device=self.device) + M / d_t, d)
            return torch.trace(E) - d

        # Augmented Lagrangian multipliers
        rho, alpha, h_val = 0.8, 0.0, float('inf')
        
        # Adam hyperparameters
        opt_lr = lr if lr is not None else (self.lr if self.lr is not None else 0.005)
        inner_iter = 500 if not penalties else 400  # Max Adam steps per augmented lagrangian update
        tol = 1e-4        # Tolerance for inner convergence
        
        history = []
        prev_total_loss: float | None = None
        
        # Outer Augmented Lagrangian Loop
        outer_iter = self.main_iter if max_iter is None else max_iter
        for step in range(outer_iter):
            while rho < self.rho_max:
                # Backup weights in case the inner loop fails to reduce acyclicity
                W_backup = W_t.detach().clone()
                opt = torch.optim.Adam([W_t], lr=opt_lr)
                
                # Inner Adam Optimization Loop
                step_gradient_alignment: list[dict] = []
                for inner_step in range(inner_iter):
                    opt.zero_grad()
                    
                    # 1. Base Data Loss: Exact Profile Negative Log-Likelihood (NLL)
                    # Computes MSE per node, then sums their logarithms
                    diff = X_t - X_t @ W_t
                    mse = torch.mean(diff ** 2, dim=0)
                    
                    # The crucial log-determinant term for the continuous non-DAG domain
                    Id = torch.eye(d, dtype=self.dtype, device=self.device)
                    _, logabsdet = torch.linalg.slogdet(Id - W_t)
                    
                    # Full Deng et al. (2024) Likelihood Loss
                    loss_nll = 0.5 * torch.sum(torch.log(mse + 1e-16)) - logabsdet
                    
                    # 2. Sparsity Prior (quasi-MCP)
                    abs_w = torch.abs(W_t)
                    cond = abs_w <= self.gamma
                    mcp_val = torch.where(
                        cond, 
                        abs_w - (abs_w ** 2) / (2 * self.gamma), 
                        torch.tensor(self.gamma / 2, dtype=self.dtype, device=self.device)
                    )
                    reg_mcp = self.lambda1 * torch.sum(mcp_val)
                    
                    # 3. Acyclicity Constraint
                    h = _h_torch(W_t)
                    penalty_aug = 0.5 * rho * h * h + alpha * h
                    
                    # 4. Explanatory Expert Penalties
                    expert_loss, step_alignment, pending_updates = self._build_linear_step_penalty_signal(
                        loss_nll=loss_nll,
                        W_t=W_t,
                        penalties=penalties,
                    )
                    if step_alignment is not None:
                        step_gradient_alignment.append(
                            {
                                "inner_step": inner_step,
                                **step_alignment,
                            }
                        )
                            
                    # Combine and backpropagate
                    total_loss = loss_nll + reg_mcp + penalty_aug + expert_loss
                    total_loss.backward()
                    
                    opt.step()
                    
                    # Enforce Bounds: Diagonal must remain exactly 0 (no self-loops)
                    with torch.no_grad():
                        W_t.fill_diagonal_(0.0)
                        for penalty, next_coeff, cosine_ema, scale_multiplier in pending_updates:
                            penalty._cosine_ema = cosine_ema
                            penalty._latest_effective_coeff = next_coeff
                            penalty._latest_scale_multiplier = scale_multiplier
                            penalty.coeff = next_coeff
                        
                    # Early stopping: break if gradients vanish (local valley reached)
                    if W_t.grad is not None and W_t.grad.norm() < tol:
                        break
                
                # Evaluate new acyclicity violation
                with torch.no_grad():
                    h_new = _h_torch(W_t).item()
                    
                if penalties:
                    small_h_tol = max(1e-3, 10.0 * self.h_tol)
                    if np.isfinite(h_val) and h_val <= small_h_tol:
                        threshold = h_val + max(1e-4, 10.0 * self.h_tol)
                    else:
                        threshold = 0.8 * h_val
                else:
                    threshold = 0.25 * h_val

                if h_new > threshold:
                    rho *= 10  # Penalize violations more strictly
                    with torch.no_grad():
                        W_t.copy_(W_backup)  # Revert to backup and try again with steeper landscape
                else:
                    break
            
            # Update dual multiplier
            h_val = h_new
            alpha += rho * h_val
            current_total_loss = float(total_loss.item())
            loss_delta = (
                None
                if prev_total_loss is None
                else abs(current_total_loss - prev_total_loss)
            )
            
            gradient_alignment = self._collect_linear_gradient_alignment(X_t, W_t, penalties)
            history.append(
                {
                    "loss": current_total_loss,
                    "loss_delta": loss_delta,
                    "h": h_val,
                    "rho": rho,
                    "alpha": alpha,
                    "penalty": float(expert_loss.item()),
                    "gradient_alignment": gradient_alignment,
                    "step_gradient_alignment": step_gradient_alignment,
                    "grad_cosine_total": (
                        None
                        if gradient_alignment is None
                        else gradient_alignment.get("data_vs_total_penalty_cosine")
                    ),
                    "data_grad_norm": (
                        None if gradient_alignment is None else gradient_alignment.get("data_grad_norm")
                    ),
                    "penalty_grad_norm": (
                        None
                        if gradient_alignment is None
                        else gradient_alignment.get("total_penalty_grad_norm")
                    ),
                }
            )
            if self.verbose:
                print(
                    f"[Linear-NOTEARS-PyTorch-Adam] Iter {step}: "
                    f"loss={current_total_loss:.6e}, "
                    f"d_loss={loss_delta if loss_delta is not None else float('nan'):.2e}, "
                    f"h={h_val:.2e}, rho={rho:.2e}, penalty={float(expert_loss.item()):.2e}"
                )

            if loss_delta is not None and loss_delta < self.eps_loss:
                if self.verbose:
                    print(
                        f"[Linear-NOTEARS-PyTorch-Adam] Stopping early: "
                        f"|delta loss|={loss_delta:.2e} < eps_loss={self.eps_loss:.2e}"
                    )
                break

            prev_total_loss = current_total_loss
                
            # Convergence check: stop if strictly acyclic or rho exploded
            if h_val <= self.h_tol or rho >= self.rho_max:
                break
                
        return W_t.detach().cpu().numpy(), history
    
    def _fit_nonlinear(
        self,
        X: np.ndarray,
        penalties: Optional[List[NotearsPenalty]] = None,
        W_init: Optional[np.ndarray] = None,
        lr: Optional[float] = None,
        max_iter: Optional[int] = None,
    ) -> np.ndarray:
        """
        Executes the PyTorch-based Augmented Lagrangian loop for the Nonlinear SCM.
        Utilizes Multi-Layer Perceptrons (MLPs) to model complex functional mechanisms.
        """
        from structure_learners.notears_structure import NotearsMLP
        
        n, d = X.shape
        X_t = torch.tensor(X, dtype=self.dtype, device=self.device)
        binary_data = bool(torch.all((X_t == 0) | (X_t == 1)).item())
        
        # Network architecture: Input layer [d] -> Hidden layers -> Output layer [1]
        dims = [d] + self.hidden_dims + [1]
        model = NotearsMLP(dims=dims, bias=self.bias, activation='sigmoid', dtype=self.dtype).to(self.device)
        
        # Note on warm-starting nonlinear SCMs: 
        # Directly warm-starting MLP weights from a raw adjacency matrix `W_init` is non-trivial 
        # due to the complex mapping of layer weights to the induced adjacency matrix. 
        # In a fully deployed system, the `model.state_dict()` should be cached externally.

        def _h_torch(W):
            """Torch implementation of the NOTEARS acyclicity constraint."""
            M = W * W
            d_t = torch.tensor(d, dtype=self.dtype, device=self.device)
            # Taylor expansion approximation of matrix exponential for stable gradients
            E = torch.matrix_power(torch.eye(d, dtype=self.dtype, device=self.device) + M / d_t, d)
            return torch.trace(E) - d

        rho, alpha, h_val = 0.8, 0.0, float('inf')
        opt_lr = lr if lr is not None else 0.005
        
        # Outer Augmented Lagrangian Loop
        outer_iter = self.main_iter if max_iter is None else max_iter
        for step in range(outer_iter):
            while rho < self.rho_max:
                # Backup model weights in case the inner optimization fails to reduce acyclicity
                model_backup = {k: v.clone() for k, v in model.state_dict().items()}
                opt = torch.optim.Adam(model.parameters(), lr=opt_lr)
                
                # Inner optimization steps (fixed count as an approximation of line-search convergence)
                for _ in range(150): 
                    opt.zero_grad()
                    X_hat = model(X_t)
                    W_adj = model.fc1_to_adj_diff()
                    
                    # 1. Base Data Loss
                    if binary_data:
                        loss = nl_loss_fn.nl_logistic_loss(X_hat, X_t)
                    else:
                        loss = nl_loss_fn.nl_logll_loss(X_hat, X_t, W_adj=W_adj)
                    
                    # 2. Acyclicity Penalty
                    h = _h_torch(W_adj)
                    penalty_aug = 0.5 * rho * h * h + alpha * h
                    
                    # 3. Regularization (L2 for deep layers to prevent overfitting)
                    l2_reg = 0.5 * self.lambda2 * model.l2_reg()
                    
                    # 4. Sparsity Prior (quasi-MCP on the induced adjacency matrix)
                    cond = torch.abs(W_adj) <= self.gamma
                    mcp_reg = self.lambda1 * torch.where(cond, torch.abs(W_adj) - W_adj**2/(2*self.gamma), torch.tensor(self.gamma/2, dtype=self.dtype, device=self.device)).sum()
                    
                    # Total base objective
                    total_loss = loss + penalty_aug + l2_reg + mcp_reg
                    
                    # 5. Inject Explanatory Expert Penalties
                    if penalties:
                        for p in penalties:
                            total_loss += p.value_torch(W_adj)
                            
                    total_loss.backward()
                    opt.step()
                
                # Evaluate new acyclicity violation
                with torch.no_grad():
                    h_new = _h_torch(model.fc1_to_adj_diff()).item()
                
                # Update rho or revert depending on progress
                if h_new > 0.25 * h_val:
                    rho *= 10  # Increase penalty if not acyclic enough
                    model.load_state_dict(model_backup) # Revert and try again with steeper landscape
                else:
                    break
            
            # Update multiplier
            h_val = h_new
            alpha += rho * h_val
            
            if self.verbose:
                print(f"[Nonlinear-NOTEARS] Iter {step}: h={h_val:.2e}, rho={rho:.2e}")
                
            if h_val <= self.h_tol or rho >= self.rho_max:
                break
                
        return model.fc1_to_adj()

    # ------------------------------------------------------------------
    # Explanation -> Penalty conversion
    # ------------------------------------------------------------------
    @staticmethod
    def _explanations_to_penalties(explanations: List[Explanation], columns: List[str], encourage_coeff: float = 1.0, discourage_coeff: float = 1.0, threshold: float = 0.1, tau: float = 0.4) -> List[NotearsPenalty]:
        """
        Translates raw feature attributions (e.g., SHAP values) into hard causal penalties.
        If an attribution exceeds the `threshold`, it is encouraged as a direct edge.
        If it falls below, its presence is actively penalized.
        """
        from structure_learners.notears_penalties import EdgeExistencePenalty, EdgeAbsencePenalty
        col_to_idx = {c: i for i, c in enumerate(columns)}
        encourage_edges, discourage_edges = [], []

        for expl in explanations:
            if expl.target_var not in col_to_idx: continue
            target_idx = col_to_idx[expl.target_var]
            attrs = np.abs(expl.attributes)
            for feat_idx, attr_val in enumerate(attrs):
                if feat_idx == target_idx: continue
                if attr_val >= threshold: encourage_edges.append((feat_idx, target_idx))
                else: discourage_edges.append((feat_idx, target_idx))

        penalties = []
        if encourage_edges: penalties.append(EdgeExistencePenalty(edges=list(set(encourage_edges)), coeff=encourage_coeff, tau=tau))
        if discourage_edges: penalties.append(EdgeAbsencePenalty(edges=list(set(discourage_edges)), coeff=discourage_coeff))
        return penalties

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------
    def fit(self, data: DataFrame, lr: Optional[float] = None) -> None:
        """
        Phase 1: Pure observational initialization.
        Runs the NOTEARS optimizer strictly on the NLL data loss to securely 
        identify the Markov Equivalence Class (MEC).
        """
        resolved_lr = lr if lr is not None else self.lr
        X, columns = data.values.astype(np.float64), list(data.columns)
        max_iter = self.main_iter_data_only
        warmstart_history: list[dict] = []
        W_init: np.ndarray | None = None

        if self.variant == "linear" and self.warmstart_iter > 0:
            W_init, warmstart_history = self._fit_linear_l2_l1_warmstart(X)
            for rec in warmstart_history:
                rec["phase"] = "warmstart_l2_l1"

        if self.variant == "linear":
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
                history = []

                for continuation_step in range(1, max_steps + 1):
                    W_candidate, step_history = self._fit_linear_data_only_step(
                        X,
                        W_init=W_init,
                        lr=resolved_lr,
                        max_iter=max_iter,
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
                W_est, history = self._fit_linear(X, W_init=W_init, lr=resolved_lr, max_iter=max_iter)
        else:
            W_est = self._fit_nonlinear(X, lr=resolved_lr, max_iter=max_iter)
            history = []

        # Tag phase in history
        if not self.logll_continuation_enabled:
            for rec in history: rec['phase'] = 'data_only'
        self.loss_history = warmstart_history + history
        
        # Save unthresholded matrix for phase 2 warm-starts
        self.W_est_raw = W_est.copy()

        # Apply absolute threshold to generate discrete DAG
        W_est[np.abs(W_est) < self.w_threshold] = 0
        self.W_est = W_est
        self.graph = (W_est != 0).astype(int)
        self.columns = columns

    def fit_with_explanations(
        self, data: DataFrame, explanations: Optional[List[Explanation]] = None, penalties: Optional[List[Penalty]] = None,
        normalize_penalties: bool = True, recency_weight: float = 1.0, encourage_coeff: float = 1.0, discourage_coeff: float = 1.0,
        attr_threshold: float = 0.1, tau: float = 0.4, lr: Optional[float] = None
    ) -> None:
        """
        Phase 2: Explanatory Fine-Tuning.
        Warm-starts the optimizer from the MEC identified in `fit()` and injects 
        expert explanations as differentiable penalties to correctly orient edges.
        """
        resolved_lr = lr if lr is not None else (self.feedback_lr if self.feedback_lr is not None else self.lr)
        X, columns = data.values.astype(np.float64), list(data.columns)
        max_iter = self.main_iter_feedback

        # Parse explanations and map generic penalties to NOTEARS implementations
        derived_penalties = self._explanations_to_penalties(
            explanations if explanations is not None else [],
            columns,
            encourage_coeff,
            discourage_coeff,
            attr_threshold,
            tau,
        )
        base_penalties = derived_penalties + (penalties if penalties is not None else [])

        for p in base_penalties:
            base_coeff = float(getattr(p, "_base_coeff", p.coeff))
            p._base_coeff = base_coeff
            p.coeff = base_coeff
            p._latest_effective_coeff = base_coeff
            p._latest_scale_multiplier = 1.0
            p._cosine_ema = None

        all_penalties = self._wrap_penalties(base_penalties)

        # Normalize penalty budgets to prevent over-constraining the optimizer
        if normalize_penalties and all_penalties:
            for p in all_penalties:
                if not hasattr(p, '_original_coeff'): p._original_coeff = p.coeff
            raw_weights = [recency_weight ** getattr(p, '_round', 0) for p in all_penalties]
            total_w, n_total = sum(raw_weights), len(all_penalties)
            for p, w in zip(all_penalties, raw_weights):
                p.coeff = p._original_coeff * w / total_w

        # Critical: warm-start from previous state to traverse the MEC smoothly
        W_init = getattr(self, "W_est_raw", self.W_est)
        
        # Temporarily drop sparsity pressure (lambda1) to allow new edges to form
        saved_lambda1 = self.lambda1
        if self.lambda1_feedback is not None: self.lambda1 = self.lambda1_feedback

        if self.variant == "linear":
            W_est, history = self._fit_linear(
                X,
                penalties=all_penalties,
                W_init=W_init,
                lr=resolved_lr,
                max_iter=max_iter,
            )
        else:
            W_est = self._fit_nonlinear(
                X,
                penalties=all_penalties,
                W_init=W_init,
                lr=resolved_lr,
                max_iter=max_iter,
            )
            history = []

        self.lambda1 = saved_lambda1

        # Log history
        existing_phases = {r.get('phase', '') for r in self.loss_history}
        round_num = sum(1 for p in existing_phases if p.startswith('round_')) + 1
        for rec in history: rec['phase'] = f'round_{round_num}'
        self.loss_history.extend(history)

        self.W_est_raw = W_est.copy()
        W_est[np.abs(W_est) < self.w_threshold] = 0
        self.W_est = W_est
        self.graph = (W_est != 0).astype(int)
        self.columns = columns