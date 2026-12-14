from __future__ import annotations

import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from causal_explanatory_learning import (  # noqa: E402
    _print_feedback_acceptance_diagnostics,
    explanatory_causal_discovery,
)
from data.load_data import load_data  # noqa: E402
from expert import BaseExpert, ConfigurableExpert  # noqa: E402
from factories.LearnerFactory import create_learner  # noqa: E402
from plotting import plot_loss_history  # noqa: E402
from utils.graph import ground_truth_to_adjacency  # noqa: E402


def main() -> None:
    dataset = "neuropathic_pain"
    learner_name = "dagma_nll"
    learner_variant = "linear"
    feedback_plan_path = REPO_ROOT / "configs" / "feedback_plan_neuropathic.json"
    output_dir = REPO_ROOT / "results"
    penalty_coeff = 2
    standardize_mode = "center"

    n_rounds = 1
    k = 4
    active_penalty_window: int | None = None
    filter_satisfied_penalties = False
    activation_mode = "cumulative_acceptance"  # "legacy" or "cumulative_accept_reject"
    normalize_penalties = False

    # Base sparsity / continuation start
    lambda1 = 0.4

    # NOTEARS warm-start
    warmstart_iter = 30
    warmstart_lr = 0.01
    warmstart_lambda1 = 0.05

    # NLL+MCP score and LOGLL continuation
    gamma = 0.2
    logll_continuation_enabled = True
    logll_continuation_shrink = 0.8
    logll_continuation_max_steps: int | None = 25
    logll_continuation_min_lambda1: float | None = None
    logll_continuation_min_gamma: float | None = None
    eps_loss = 1e-5

    # DAGMA continuation schedule
    T_data_only = 5
    T_feedback = 5
    dagma_s = [1.0, 0.9, 0.8, 0.7, 0.6]
    dagma_s_feedback: list[float] | None = None
    mu_init = 1.0
    mu_factor = 0.1
    warm_iter = 500
    max_iter = 1000
    warm_iter_feedback: int | None = 700
    max_iter_feedback: int | None = 700
    checkpoint = 1000
    beta_1 = 0.99
    beta_2 = 0.999

    # Phase 2: per-round explanatory fine-tuning
    feedback_lr = 0.001
    lambda1_feedback = 0.05

    # Feedback-ALM dynamics
    feedback_alm_init_rho = 0.8
    feedback_alm_rho_scale = 2.0
    feedback_alm_rho_max = 1e6
    feedback_alm_warmup = 2
    feedback_alm_reject_patience = 3
    feedback_alm_min_improvement = 0.05
    feedback_alm_residual_tol = 1e-3
    feedback_alm_dual_cap = 1e4

    if not feedback_plan_path.exists():
        raise FileNotFoundError(f"Feedback plan file not found: {feedback_plan_path}")

    data, ground_truth_dict = load_data(
        dataset,
        standardize_mode=standardize_mode,
    )
    columns = list(data.columns)
    gt_adj = ground_truth_to_adjacency(ground_truth_dict, columns)

    learner = create_learner(
        learner_name,
        variant=learner_variant,
        verbose=True,
        lambda1=lambda1,
        warmstart_iter=warmstart_iter,
        warmstart_lr=warmstart_lr,
        warmstart_lambda1=warmstart_lambda1,
        gamma=gamma,
        logll_continuation_enabled=logll_continuation_enabled,
        logll_continuation_shrink=logll_continuation_shrink,
        logll_continuation_max_steps=logll_continuation_max_steps,
        logll_continuation_min_lambda1=logll_continuation_min_lambda1,
        logll_continuation_min_gamma=logll_continuation_min_gamma,
        eps_loss=eps_loss,
        T_data_only=T_data_only,
        T_feedback=T_feedback,
        s=dagma_s,
        s_feedback=dagma_s_feedback,
        mu_init=mu_init,
        mu_factor=mu_factor,
        warm_iter=warm_iter,
        max_iter=max_iter,
        warm_iter_feedback=warm_iter_feedback,
        max_iter_feedback=max_iter_feedback,
        checkpoint=checkpoint,
        beta_1=beta_1,
        beta_2=beta_2,
        feedback_lr=feedback_lr,
        lambda1_feedback=lambda1_feedback,
        feedback_alm_init_rho=feedback_alm_init_rho,
        feedback_alm_rho_scale=feedback_alm_rho_scale,
        feedback_alm_rho_max=feedback_alm_rho_max,
        feedback_alm_warmup=feedback_alm_warmup,
        feedback_alm_reject_patience=feedback_alm_reject_patience,
        feedback_alm_min_improvement=feedback_alm_min_improvement,
        feedback_alm_residual_tol=feedback_alm_residual_tol,
        feedback_alm_dual_cap=feedback_alm_dual_cap,
    )

    with open(feedback_plan_path, "r", encoding="utf-8") as fp:
        feedback_plan = json.load(fp)
    if not isinstance(feedback_plan, list):
        raise ValueError("Feedback plan JSON must be a list of feedback items.")

    expert: BaseExpert = ConfigurableExpert(
        feedback_plan=feedback_plan,
        loop=False,
        debug=True,
        column_names=columns,
        penalty_coeff=penalty_coeff,
    )

    result = explanatory_causal_discovery(
        data,
        learner,
        expert,
        ground_truth=gt_adj,
        dataset_name=dataset,
        n_rounds=n_rounds,
        k=k,
        active_penalty_window=active_penalty_window,
        filter_satisfied_penalties=filter_satisfied_penalties,
        activation_mode=activation_mode,
        normalize_penalties=normalize_penalties,
    )

    exp_dir = result.save(output_dir)

    if hasattr(learner, "loss_history") and learner.loss_history:
        plot_loss_history(
            learner.loss_history,
            save_path=str(exp_dir / "loss_history.png"),
            show=False,
        )

    result.save_graph_plots(exp_dir / "graphs", column_names=columns)
    result.print_summary_table()
    _print_feedback_acceptance_diagnostics(result.feedback_acceptance_summary)
    result.save_csv(exp_dir / "results.csv")


if __name__ == "__main__":
    main()
