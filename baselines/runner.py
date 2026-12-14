"""Single baseline experiment runner.

The same function is used by the flexible single-experiment script
(``scripts/run_baseline.py``) and by the batch worker
(``scripts/run_batch_baselines.py --single-run``). Keeping it here makes
both entry points trivially thin wrappers.

The flow is intentionally simple, mirroring the structure used by the main
explanatory loop but without rounds:

  1. Load data and ground truth.
  2. Build the same ``Expert`` object the main loop uses.
  3. Sample N prior edges from that expert (against an empty graph).
  4. Build the baseline from the registry; fit it once, passing the priors
     (baselines that do not consume them ignore the argument).
  5. Compute graph-recovery metrics + the prior-edge satisfaction summary.
  6. Persist results to disk.
"""

from __future__ import annotations

import json
import random
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from base import (
    BaselineRegistry,
    sample_prior_edges_from_expert,
)


# Importing wrappers here populates the registry on first use of this module.
import wrappers  # noqa: F401


def _resolve_preprocessing_mode(
    standardize: bool,
    standardize_mode: str | None,
) -> str:
    if standardize_mode is None:
        return "standardize" if standardize else "none"

    resolved = standardize_mode.strip().lower()
    if resolved not in {"none", "center", "standardize"}:
        raise ValueError(
            "standardize_mode must be one of {'none', 'center', 'standardize'}"
        )
    return resolved


def _set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except Exception:
        pass


def _build_expert(
    expert_kwargs: dict[str, Any],
    ground_truth: np.ndarray,
    ground_truth_weights: np.ndarray | None,
    columns: list[str],
):
    from expert import Expert

    defaults = dict(
        feedback_mode="binary",
        max_path_length=1,
        min_path_length=1,
        allow_no_causal_effect=True,
        penalty_coeff=0.5,
        positive_tau=0.5,
        positive_alpha=0.5,
        no_effect_tau=0.1,
        no_effect_alpha=20.0,
        max_mediators=2,
        path_tau=0.8,
        path_min_segment_length=1,
        path_max_segment_length=1,
        path_forbid_direct_edge=False,
        path_direct_edge_beta=3.0,
        debug=False,
    )
    defaults.update(expert_kwargs)
    return Expert(
        ground_truth=ground_truth,
        ground_truth_weights=ground_truth_weights,
        column_names=columns,
        **defaults,
    )


def run_baseline_experiment(
    *,
    dataset: str,
    baseline_name: str,
    baseline_kwargs: dict[str, Any] | None = None,
    seed: int = 41,
    n_prior_edges: int = 0,
    oracle_error_rate: float = 0.0,
    expert_kwargs: dict[str, Any] | None = None,
    output_dir: Path | str,
    synthetic_config: dict[str, Any] | str | None = None,
    num_samples: int | None = None,
    standardize: bool = True,
    standardize_mode: str | None = None,
) -> dict[str, Any]:
    """Run one baseline on one dataset with optional sampled prior edges.

    Parameters
    ----------
    dataset : str
        Identifier passed to ``data.load_data.load_data``.
    baseline_name : str
        Registry key; one of ``BaselineRegistry.list_baselines()``.
    baseline_kwargs : dict or None
        Constructor kwargs for the baseline.
    seed : int
        Master seed for data sampling, baseline RNG, and prior sampling.
    n_prior_edges : int
        Number of edge-level priors to sample from the expert. ``0`` runs the
        baseline with no priors.
    oracle_error_rate : float
        Belief-graph corruption rate forwarded to ``Expert``. Only used to
        sample priors; unconstrained baselines see no effect from this value.
    expert_kwargs : dict or None
        Extra kwargs forwarded to ``Expert``. Defaults match the synthetic-grid
        settings (binary feedback mode, path-length 1, etc.).
    output_dir : Path or str
        Directory where ``results.json`` and the learned adjacency are saved.
    synthetic_config : dict, str, or None
        Optional SCM override, mirroring the main-loop semantics.
    num_samples : int or None
        Sample-count override.
    standardize : bool
        Legacy preprocessing toggle.
    standardize_mode : {"none", "center", "standardize"} or None
        Explicit preprocessing mode. When provided, overrides ``standardize``.

    Returns
    -------
    dict
        The results record that was also written to ``output_dir/results.json``.
    """
    from data.load_data import load_data
    from metrics import compute_metrics, print_metrics
    from utils.graph import ground_truth_to_adjacency

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    baseline_kwargs = dict(baseline_kwargs or {})
    expert_kwargs = dict(expert_kwargs or {})
    effective_standardize_mode = _resolve_preprocessing_mode(
        standardize=standardize,
        standardize_mode=standardize_mode,
    )

    _set_seeds(seed)

    # ------------------------------------------------------------------
    # Data + ground truth
    # ------------------------------------------------------------------
    if isinstance(synthetic_config, str):
        synthetic_config = json.loads(synthetic_config)
    data, ground_truth_dict = load_data(
        dataset,
        synthetic_config=synthetic_config,
        num_samples=num_samples,
        seed=seed,
        standardize=standardize,
        standardize_mode=standardize_mode,
    )
    columns = list(data.columns)
    gt_adj = ground_truth_to_adjacency(ground_truth_dict, columns)
    n_nodes = gt_adj.shape[0]

    # ------------------------------------------------------------------
    # Expert + prior-edge sampling
    # ------------------------------------------------------------------
    expert = _build_expert(
        expert_kwargs={**expert_kwargs, "error_rate": oracle_error_rate},
        ground_truth=gt_adj,
        ground_truth_weights=ground_truth_dict.get("weight_matrix"),
        columns=columns,
    )
    only_positive = True if baseline_kwargs.get("baseline") == "lges_with_constraints" else False
    prior = sample_prior_edges_from_expert(
        expert, n_edges=n_prior_edges, n_nodes=n_nodes, only_positive = only_positive
    )

    # ------------------------------------------------------------------
    # Baseline fit
    # ------------------------------------------------------------------
    baseline = BaselineRegistry.create(baseline_name, **baseline_kwargs)
    accepts = BaselineRegistry.accepts_constraints(baseline_name)

    start = time.time()
    learned_adj = baseline.fit(data, prior=prior if accepts else None)
    end = time.time()
    runtime = end - start

    learned_adj = np.asarray(learned_adj).astype(np.int8)

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------
    metrics = compute_metrics(learned_adj, gt_adj)
    metrics_dict = metrics.to_dict() if hasattr(metrics, "to_dict") else dict(metrics)

    print(f"\nBaseline {baseline_name} on {dataset} (seed={seed}):")
    print_metrics(learned_adj, gt_adj)

    # Prior-edge satisfaction is meaningful for ALL baselines: for
    # constrained ones it sanity-checks that the priors were respected; for
    # unconstrained ones it measures how often they happen to satisfy the
    # expert's claims by chance.
    prior_satisfaction = prior.satisfaction_summary(learned_adj)
    print(
        f"  Prior edges: {prior.n_required} required, {prior.n_forbidden} forbidden; "
        f"satisfied {prior_satisfaction['total_satisfied']}/"
        f"{prior_satisfaction['n_total']}"
    )

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    np.save(output_dir / "learned_graph.npy", learned_adj)
    np.save(output_dir / "ground_truth.npy", gt_adj)

    record: dict[str, Any] = {
        "dataset": dataset,
        "baseline_name": baseline_name,
        "baseline_kwargs": baseline_kwargs,
        "accepts_constraints": accepts,
        "seed": seed,
        "n_prior_edges_requested": n_prior_edges,
        "oracle_error_rate": oracle_error_rate,
        "expert_kwargs": {k: v for k, v in expert_kwargs.items() if k != "error_rate"},
        "synthetic_config": synthetic_config,
        "num_samples": num_samples,
        "standardize": standardize,
        "standardize_mode": standardize_mode,
        "effective_standardize_mode": effective_standardize_mode,
        "metrics": metrics_dict,
        "prior_edges": prior.to_dict(),
        "prior_satisfaction": prior_satisfaction,
        "runtime_seconds": runtime,
        "start_time": datetime.fromtimestamp(start).isoformat(),
        "end_time": datetime.fromtimestamp(end).isoformat(),
        "n_nodes": n_nodes,
        "columns": columns,
    }
    with open(output_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, default=str)

    print(f"  Saved to {output_dir}")
    return record
