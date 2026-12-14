from typing import List, Optional

import numpy as np
import torch
from pandas import DataFrame
from structure_learners.dagma_src.linear import DagmaLinear
from structure_learners.dagma_src.nonlinear import DagmaMLP, DagmaNonlinear
from structure_learners.structure_learners import StructureLearner
from structure_learners.dagma_penalties import DagmaPenalty
from penalties import (
    Penalty, NoCausalEffectPenalty, HasCausalEffectPenalty,
    IntegratedGradientsPenalty,
    NoClusterCausalEffectPenalty, HasClusterCausalEffectPenalty,
    PathThroughMediatorPenalty,
)
from explainer import Explanation


class DAGMA(StructureLearner):
    """DAGMA (DAGs via M-matrices and a Log-Determinant Acyclicity characterization) implementation.

    Supports both a linear and a nonlinear (MLP-based) variant, selectable at initialization.

    Use :meth:`fit` for standard data-driven structure learning (no extra
    penalties).  Use :meth:`fit_with_explanations` to incorporate
    explanation-derived constraints as additional penalty terms in the
    DAGMA objective.

    Args:
        variant: Which DAGMA variant to use. Must be ``"linear"`` or ``"nonlinear"``.
        loss_type: Loss used by the linear variant (default ``"l2"``).
        lambda1: L1 regularisation coefficient (default ``0.02``).
        lambda1_feedback: L1 regularisation coefficient used only during
            :meth:`fit_with_explanations`.  When ``None`` (default) falls
            back to ``lambda1``.  Set lower than ``lambda1`` to reduce
            sparsity pressure during feedback rounds so that path-penalty
            edges are not aggressively pruned.
        lambda2: L2 regularisation coefficient, only used by the nonlinear variant (default ``0.005``).
        hidden_dims: Hidden layer sizes for the MLP in the nonlinear variant (default ``[10]``).
        bias: Whether the MLP uses bias terms (default ``True``).
        dtype: Torch dtype for the nonlinear variant (default ``torch.double``).
        w_threshold: Absolute-value threshold applied to the estimated weighted
            adjacency matrix to obtain a binary graph (default ``0.3``).
        lr: Base learning rate for the DAGMA optimiser. When ``None``
            (default) the core solver's built-in default is used
            (0.0003 for linear, 0.0002 for nonlinear).
        feedback_lr: Learning rate used by :meth:`fit_with_explanations`
            when penalties are present.  When ``None`` (default) falls
            back to ``lr`` (and then to the core default).
    """

    VALID_VARIANTS = ("linear", "nonlinear")

    def __init__(
        self,
        variant: str = "linear",
        loss_type: str = "l2",
        lambda1: float = 0.02,
        lambda1_feedback: Optional[float] = None,
        lambda2: float = 0.005,
        hidden_dims: List[int] = None,
        bias: bool = True,
        dtype: torch.dtype = torch.double,
        w_threshold: float = 0.3,
        lr: Optional[float] = None,
        feedback_lr: Optional[float] = None,
        verbose: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if variant not in self.VALID_VARIANTS:
            raise ValueError(
                f"Unknown variant '{variant}'. Must be one of {self.VALID_VARIANTS}."
            )
        self.variant = variant
        self.loss_type = loss_type
        self.lambda1 = lambda1
        self.lambda1_feedback = lambda1_feedback
        self.lambda2 = lambda2
        self.hidden_dims = hidden_dims if hidden_dims is not None else [10]
        self.bias = bias
        self.dtype = dtype
        self.w_threshold = w_threshold
        self.lr = lr
        self.feedback_lr = feedback_lr
        self.verbose = verbose
        self.W_est = None  # raw estimated weighted adjacency matrix
        self.W_est_raw = None  # unthresholded estimate (for warm-starting)
        self.loss_history: List[dict] = []  # aggregated across all phases

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _wrap_penalties(penalties: list) -> List[DagmaPenalty]:
        """Wrap generic penalties into their DAGMA-specific equivalents.

        Generic :class:`NoCausalEffectPenalty` and
        :class:`HasCausalEffectPenalty` objects (which lack the NumPy
        gradient and Torch interfaces) are automatically promoted to
        :class:`TotalCausalEffectPenalty` and
        :class:`HasCausalEffectDagmaPenalty` respectively.  Penalties
        that are already :class:`DagmaPenalty` instances pass through
        unchanged.
        """
        from structure_learners.dagma_penalties import (
            TotalCausalEffectPenalty,
            HasCausalEffectDagmaPenalty,
            IntegratedGradientsDagmaPenalty,
            NoClusterCausalEffectDagmaPenalty,
            HasClusterCausalEffectDagmaPenalty,
            PathThroughMediatorDagmaPenalty,
        )
        wrapped: List[DagmaPenalty] = []
        for p in penalties:
            if isinstance(p, DagmaPenalty):
                wrapped.append(p)
            elif isinstance(p, NoCausalEffectPenalty):
                wrapped.append(
                    TotalCausalEffectPenalty(
                        pairs=p.pairs, coeff=p.coeff, eps=p.eps,
                    )
                )
            elif isinstance(p, HasCausalEffectPenalty):
                wrapped.append(
                    HasCausalEffectDagmaPenalty(
                        pairs=p.pairs, coeff=p.coeff,
                        tau=p.tau, eps=p.eps,
                    )
                )
            elif isinstance(p, IntegratedGradientsPenalty):
                wrapped.append(
                    IntegratedGradientsDagmaPenalty(
                        pairs=p.pairs,
                        target_effects=p.target_effects,
                        coeff=p.coeff, eps=p.eps,
                    )
                )
            elif isinstance(p, NoClusterCausalEffectPenalty):
                wrapped.append(
                    NoClusterCausalEffectDagmaPenalty(
                        source_cluster=p.source_cluster,
                        target_cluster=p.target_cluster,
                        coeff=p.coeff,
                        eps=p.eps,
                    )
                )
            elif isinstance(p, HasClusterCausalEffectPenalty):
                wrapped.append(
                    HasClusterCausalEffectDagmaPenalty(
                        source_cluster=p.source_cluster,
                        target_cluster=p.target_cluster,
                        coeff=p.coeff,
                        tau=p.tau,
                        alpha=p.alpha,
                        eps=p.eps,
                    )
                )
            elif isinstance(p, PathThroughMediatorPenalty):
                wrapped.append(
                    PathThroughMediatorDagmaPenalty(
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
                )
            else:
                raise TypeError(
                    f"Cannot use {type(p).__name__} with DAGMA. "
                    f"Penalty must be a DagmaPenalty or a recognised "
                    f"generic penalty (NoCausalEffectPenalty, "
                    f"HasCausalEffectPenalty, IntegratedGradientsPenalty, "
                    f"NoClusterCausalEffectPenalty, "
                    f"HasClusterCausalEffectPenalty, "
                    f"PathThroughMediatorPenalty)."
                )
        return wrapped

    def _fit_linear(
        self, X: np.ndarray, penalties: List[DagmaPenalty] = None,
        W_init: np.ndarray = None, lr: Optional[float] = None,
    ) -> tuple:
        """Fit the linear DAGMA model and return (W_est, loss_history).

        Parameters
        ----------
        X : np.ndarray
            Dataset.
        penalties : list of DagmaPenalty, optional
            Extra penalty terms injected into the optimisation objective.
        W_init : np.ndarray, optional
            Initial adjacency matrix for warm-starting.  If ``None``,
            starts from the zero matrix.
        lr : float, optional
            Learning rate override.  When ``None`` the core solver's
            built-in default (0.0003) is used.

        Returns
        -------
        tuple of (np.ndarray, list[dict])
            Estimated adjacency matrix and per-checkpoint loss history.
        """
        model = DagmaLinear(
            loss_type=self.loss_type,
            verbose=self.verbose,
            penalties=penalties if penalties is not None else [],
        )
        fit_kwargs: dict = dict(lambda1=self.lambda1, W_init=W_init)
        if lr is not None:
            fit_kwargs["lr"] = lr
        W_est = model.fit(X, **fit_kwargs)
        return W_est, model.loss_history

    def _fit_nonlinear(
        self, X: np.ndarray, penalties: List[DagmaPenalty] = None,
        W_init: np.ndarray = None, lr: Optional[float] = None,
    ) -> tuple[np.ndarray, list[dict]]:
        """Fit the nonlinear (MLP) DAGMA model and return (W_est, loss_history).

        Parameters
        ----------
        X : np.ndarray
            Dataset.
        penalties : list of DagmaPenalty, optional
            Extra penalty terms injected into the optimisation objective.
        W_init : np.ndarray, optional
            Optional weighted adjacency matrix used to warm-start the first
            nonlinear layer before optimisation.
        lr : float, optional
            Learning rate override.  When ``None`` the core solver's
            built-in default (0.0002) is used.
        """
        d = X.shape[1]
        dims = [d] + self.hidden_dims + [1]
        eq_model = DagmaMLP(dims=dims, bias=self.bias, dtype=self.dtype)
        if W_init is not None:
            eq_model.initialize_fc1_from_adj(W_init)
        model = DagmaNonlinear(
            eq_model,
            dtype=self.dtype,
            penalties=penalties if penalties is not None else [],
            loss_type=self._resolve_nonlinear_loss_type(),
        )
        fit_kwargs: dict = dict(lambda1=self.lambda1, lambda2=self.lambda2)
        if lr is not None:
            fit_kwargs["lr"] = lr
        fit_kwargs.update(self._get_nonlinear_fit_kwargs(penalties=penalties))
        W_est = model.fit(X, **fit_kwargs)
        return W_est, model.loss_history

    def _resolve_nonlinear_loss_type(self) -> str:
        if self.loss_type in (None, "l2", "log_mse"):
            return "log_mse"
        if self.loss_type == "nl_logll":
            return "nl_logll"
        raise ValueError(
            f"Unsupported nonlinear DAGMA loss_type {self.loss_type!r}. "
            "Expected 'log_mse' or 'nl_logll'."
        )

    def _get_nonlinear_fit_kwargs(
        self,
        penalties: Optional[List[DagmaPenalty]] = None,
    ) -> dict:
        del penalties
        return {}

    # ------------------------------------------------------------------
    # Explanation → Penalty conversion
    # ------------------------------------------------------------------
    @staticmethod
    def _explanations_to_penalties(
        explanations: List[Explanation],
        columns: List[str],
        encourage_coeff: float = 1.0,
        discourage_coeff: float = 1.0,
        threshold: float = 0.1,
        tau: float = 0.4,
    ) -> List[DagmaPenalty]:
        """Convert a list of :class:`Explanation` objects into DAGMA penalties.

        Each :class:`Explanation` carries a ``target_var`` (the explained
        variable) and an ``attributes`` array whose length equals the
        number of features.  For every feature *i*:

        * If ``|attributes[i]| >= threshold`` the edge *i → target* is
          **encouraged** via an :class:`EdgeExistencePenalty`.
        * If ``|attributes[i]| < threshold`` the edge *i → target* is
          **discouraged** via an :class:`EdgeAbsencePenalty`.

        Parameters
        ----------
        explanations : list of Explanation
            Explanation objects (e.g. from SHAP or another explainer).
        columns : list of str
            Column names of the dataset, used to map ``target_var`` to an
            index.
        encourage_coeff : float
            Penalty coefficient for encouraged edges.
        discourage_coeff : float
            Penalty coefficient for discouraged edges.
        threshold : float
            Absolute attribution value below which an edge is considered
            irrelevant and therefore discouraged.
        tau : float
            Target minimum weight for encouraged edges (passed to
            :class:`EdgeExistencePenalty`).

        Returns
        -------
        list of DagmaPenalty
        """
        from structure_learners.dagma_penalties import (
            EdgeExistencePenalty,
            EdgeAbsencePenalty,
        )

        col_to_idx = {c: i for i, c in enumerate(columns)}
        encourage_edges: List[tuple] = []
        discourage_edges: List[tuple] = []

        for expl in explanations:
            if expl.target_var not in col_to_idx:
                continue
            target_idx = col_to_idx[expl.target_var]
            attrs = np.abs(expl.attributes)
            for feat_idx, attr_val in enumerate(attrs):
                if feat_idx == target_idx:
                    continue  # skip self-loops
                if attr_val >= threshold:
                    encourage_edges.append((feat_idx, target_idx))
                else:
                    discourage_edges.append((feat_idx, target_idx))

        # De-duplicate
        encourage_edges = list(set(encourage_edges))
        discourage_edges = list(set(discourage_edges))

        penalties: List[DagmaPenalty] = []
        if encourage_edges:
            penalties.append(
                EdgeExistencePenalty(
                    edges=encourage_edges, coeff=encourage_coeff, tau=tau
                )
            )
        if discourage_edges:
            penalties.append(
                EdgeAbsencePenalty(
                    edges=discourage_edges, coeff=discourage_coeff
                )
            )
        return penalties

    # ------------------------------------------------------------------
    # Public interface (StructureLearner)
    # ------------------------------------------------------------------
    def fit(self, data: DataFrame, lr: Optional[float] = None) -> None:
        """Standard data-driven structure learning (no explanation penalties).

        Parameters
        ----------
        data : DataFrame
            Observational dataset.
        lr : float, optional
            Per-call learning-rate override.  Resolution order:
            *lr* → ``self.lr`` → core solver default.
        """
        # Resolve learning rate: per-call > instance > core default (None)
        resolved_lr = lr if lr is not None else self.lr
        lr_msg = f", lr={resolved_lr}" if resolved_lr is not None else ""
        print(f"Fitting DAGMA model ({self.variant}{lr_msg})...")
        X = data.values.astype(np.float64)
        columns = list(data.columns)

        if self.variant == "linear":
            W_est, history = self._fit_linear(X, lr=resolved_lr)
        else:
            W_est, history = self._fit_nonlinear(X, lr=resolved_lr)

        # Tag and store loss history
        for rec in history:
            rec['phase'] = 'data_only'
        self.loss_history = history  # reset: data-only is phase 0

        # Store the raw (continuous) estimate for warm-starting future runs
        self.W_est_raw = W_est.copy()

        # Threshold small weights to obtain a sparse graph
        W_est = W_est.copy()
        W_est[np.abs(W_est) < self.w_threshold] = 0
        self.W_est = W_est
        self.graph = (W_est != 0).astype(int)
        self.columns = columns
        return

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
        """Structure learning with explanation-derived penalty constraints.

        Explanations are automatically converted into :class:`DagmaPenalty`
        objects that encourage or discourage specific edges during
        optimisation.  Pre-built penalties can also be passed directly.

        Parameters
        ----------
        data : DataFrame
            Observational dataset.
        explanations : list of Explanation, optional
            Explanations to convert into edge penalties.
        penalties : list of Penalty, optional
            Pre-built penalties (generic or DAGMA-specific) to include
            on top of the explanation-derived ones.  Generic penalties
            are automatically wrapped into DAGMA equivalents.
        normalize_penalties : bool
            When ``True`` (default), rescale each penalty's coefficient
            so that the total penalty budget stays constant regardless of
            how many penalties accumulate.
        recency_weight : float
            Controls how much more weight newer penalties receive
            relative to older ones during normalization.

            * ``1.0`` (default) – flat: every penalty gets equal
              weight (``original_coeff / n``).
            * ``> 1.0`` – newer feedback is amplified.  Each penalty's
              share is proportional to
              ``recency_weight ** penalty_round``, so a value of
              ``2.0`` means a round-3 penalty gets :math:`2\times`
              the weight of a round-2 penalty.
        encourage_coeff : float
            Coefficient for the edge-encouragement penalty derived from
            explanations.
        discourage_coeff : float
            Coefficient for the edge-discouragement penalty derived from
            explanations.
        attr_threshold : float
            Attribution magnitude below which an edge is discouraged.
        tau : float
            Target minimum weight for encouraged edges.
        lr : float, optional
            Per-call learning-rate override.  Resolution order:
            *lr* → ``self.feedback_lr`` → ``self.lr`` → core solver
            default.
        """
        # Resolve learning rate: per-call > feedback_lr > base lr > core default
        resolved_lr = lr if lr is not None else (self.feedback_lr if self.feedback_lr is not None else self.lr)
        lr_msg = f", lr={resolved_lr}" if resolved_lr is not None else ""
        print(f"Fitting DAGMA model ({self.variant}{lr_msg}) with explanations...")
        X = data.values.astype(np.float64)
        columns = list(data.columns)

        # Convert explanations → penalties
        derived_penalties = self._explanations_to_penalties(
            explanations if explanations is not None else [],
            columns,
            encourage_coeff=encourage_coeff,
            discourage_coeff=discourage_coeff,
            threshold=attr_threshold,
            tau=tau,
        )

        # Merge with any user-supplied penalties
        all_penalties = derived_penalties + (penalties if penalties is not None else [])

        # Wrap generic penalties into DAGMA-compatible equivalents
        all_penalties = self._wrap_penalties(all_penalties)

        # Normalize penalty coefficients so total budget stays constant.
        # When recency_weight > 1 newer penalties (higher _round) get a
        # larger share of the budget.
        if normalize_penalties and all_penalties:
            # Snapshot original coefficients
            for p in all_penalties:
                if not hasattr(p, '_original_coeff'):
                    p._original_coeff = p.coeff

            if recency_weight == 1.0:
                # Flat: simple divide-by-n
                n_total = len(all_penalties)
                for p in all_penalties:
                    p.coeff = p._original_coeff / n_total
                print(f"  Penalty normalization: coeff / {n_total} "
                      f"(effective coeff ~ {all_penalties[0].coeff:.3f})")
            else:
                # Recency-weighted: weight_i = recency_weight ** round_i
                raw_weights = []
                for p in all_penalties:
                    r = getattr(p, '_round', 0)
                    raw_weights.append(recency_weight ** r)
                total_w = sum(raw_weights)
                n_total = len(all_penalties)
                for p, w in zip(all_penalties, raw_weights):
                    # Scale so that sum of shares equals n_total shares
                    # (i.e. same total budget as flat normalization)
                    p.coeff = p._original_coeff * (w / total_w) * n_total / n_total
                    # Simplifies to: original_coeff * w / total_w
                    p.coeff = p._original_coeff * w / total_w
                eff_min = min(p.coeff for p in all_penalties)
                eff_max = max(p.coeff for p in all_penalties)
                print(f"  Recency-weighted normalization (gamma={recency_weight}): "
                      f"coeff range [{eff_min:.4f}, {eff_max:.4f}]")

        print(
            f"  {len(derived_penalties)} penalty term(s) from explanations, "
            f"{len(all_penalties)} total"
        )

        # Warm-start from previous solution so penalties based on total
        # causal effects (which are zero at W=0) can actually influence
        # the optimisation.
        W_init = getattr(self, "W_est_raw", self.W_est)

        # Use a reduced L1 sparsity for feedback rounds so that path-
        # penalty edges are not aggressively pushed toward zero.
        saved_lambda1 = self.lambda1
        if self.lambda1_feedback is not None:
            self.lambda1 = self.lambda1_feedback
            print(f"  Using lambda1_feedback={self.lambda1} "
                  f"(base lambda1={saved_lambda1})")

        if self.variant == "linear":
            W_est, history = self._fit_linear(X, penalties=all_penalties, W_init=W_init, lr=resolved_lr)
        else:
            W_est, history = self._fit_nonlinear(X, penalties=all_penalties, W_init=W_init, lr=resolved_lr)

        self.lambda1 = saved_lambda1  # restore base sparsity

        # Tag and append loss history (determine round number from existing entries)
        existing_phases = {r.get('phase', '') for r in self.loss_history}
        round_num = sum(1 for p in existing_phases if p.startswith('round_')) + 1
        for rec in history:
            rec['phase'] = f'round_{round_num}'
        self.loss_history.extend(history)

        # Store the raw (continuous) estimate for warm-starting future runs
        self.W_est_raw = W_est.copy()

        # Threshold small weights to obtain a sparse graph
        W_est = W_est.copy()
        W_est[np.abs(W_est) < self.w_threshold] = 0
        self.W_est = W_est
        self.graph = (W_est != 0).astype(int)
        self.columns = columns
        return


if __name__ == "__main__":
    from data.load_data import load_data
    from structure_learners.dagma_penalties import TotalCausalEffectPenalty

    data, ground_truth = load_data("ASIA")
    columns = list(data.columns)

    # --- Standard fit (no penalties) ---
    learner = DAGMA(variant="linear")
    learner.fit(data)
    print("Standard training complete!")
    print(learner.graph)

    # --- fit_with_explanations (penalties derived from explanations) ---
    # Simulate some explanations: each Explanation has a target variable
    # and an attribution vector over features.
    dummy_model_explanations = [
        Explanation(target_var=columns[2], attributes=np.array([0.5, 0.0, 0.0, 0.8, 0.0, 0.0, 0.0, 0.0])),
    ]
    dummy_expert_explanations = [
        Explanation(target_var=columns[4], attributes=np.array([0.0, 0.3, 0.0, 0.0, 0.0, 0.0, 0.7, 0.0])),
    ]

    # You can also add hand-crafted penalties on top of explanation-derived ones
    # e.g. "changing variable 0 should not affect variable 3 (even indirectly)"
    extra_penalties = [TotalCausalEffectPenalty(pairs=[(0, 3)], coeff=1.0)]

    learner2 = DAGMA(variant="linear")
    learner2.fit_with_explanations(
        data,
        model_explanations=dummy_model_explanations,
        expert_explanations=dummy_expert_explanations,
        penalties=extra_penalties,
        encourage_coeff=1.0,
        discourage_coeff=0.5,
        attr_threshold=0.1,
    )
    print("Explanation-constrained training complete!")
    print(learner2.graph)
