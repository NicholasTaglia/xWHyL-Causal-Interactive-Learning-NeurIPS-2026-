"""Optuna-based hyperparameter tuner for explanatory causal discovery.

Searches over DAGMA learner and expert penalty parameters while keeping
the experiment loop itself unchanged.  Each trial averages SHD across the
provided seeds; Optuna's median pruner kills unpromising trials early.

Results are persisted to a SQLite database so studies can be resumed::

    python scripts/tune_hyperparameters.py --dataset ASIA --seeds 41 42 43

Resume a previous study by passing the same ``--study-name``::

    python scripts/tune_hyperparameters.py --dataset ASIA --seeds 41 42 43 \\
        --study-name my_study
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np

try:
    import optuna
except ImportError:
    raise SystemExit(
        "Optuna is required.  Install it with:  pip install optuna"
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _prepare_sys_path() -> Path:
    """Ensure ``src/`` is importable and return the repo root."""
    repo_root = Path(__file__).resolve().parents[1]
    src_dir = repo_root / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    return repo_root


def _set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Objective
# ---------------------------------------------------------------------------
def make_objective(args: argparse.Namespace):
    """Return a closure that Optuna can call with a ``Trial``."""

    _prepare_sys_path()

    from causal_explanatory_learning import explanatory_causal_discovery
    from data.load_data import load_data
    from expert import Expert
    from factories.LearnerFactory import create_learner
    from metrics import compute_metrics
    from utils.graph import ground_truth_to_adjacency

    def objective(trial: optuna.Trial) -> float:
        # ----- hyper-parameters to tune -----
        feedback_lr = trial.suggest_float(
            "feedback_lr", 1e-4, 1e-3, log=True,
        )
        lambda1_feedback = trial.suggest_float(
            "lambda1_feedback", 1e-3, 0.03, log=True,
        )
        penalty_coeff = trial.suggest_float(
            "penalty_coeff", 1.0, 15.0,
        )
        w_threshold = trial.suggest_float(
            "w_threshold", 0.1, 0.5,
        )

        # ----- run across seeds -----
        shds: list[float] = []

        for step, seed in enumerate(args.seeds):
            _set_seeds(seed)

            load_kwargs: dict[str, Any] = {
                "standardize": not args.no_standardize,
            }
            if args.num_samples is not None:
                load_kwargs["num_samples"] = args.num_samples
            if args.synthetic_config_json:
                load_kwargs["synthetic_config"] = json.loads(
                    args.synthetic_config_json
                )
                load_kwargs["seed"] = seed

            SYNTHETIC_CONFIG = dict(
                n_nodes=30, edge_prob=0.1, graph_type="ER",
                mechanism_type="linear", noise_type="exponential",
                noise_std=0.3,
            )
            data, ground_truth_dict = load_data(
                args.dataset,
                synthetic_config=SYNTHETIC_CONFIG,
                num_samples=args.num_samples,
                seed=seed,
            )
            columns = list(data.columns)
            gt_adj = ground_truth_to_adjacency(ground_truth_dict, columns)

            learner = create_learner(
                name="dagma",
                variant=args.learner_variant,
                verbose=False,
                feedback_lr=feedback_lr,
                lambda1_feedback=lambda1_feedback,
                w_threshold=w_threshold,
            )

            expert = Expert(
                ground_truth=gt_adj,
                error_rate=args.error_rate,
                penalty_coeff=penalty_coeff,
                debug=False,
                column_names=columns,
                ground_truth_weights=ground_truth_dict.get("weight_matrix"),
                feedback_mode="path",
                min_path_length=2,
                allow_no_causal_effect=args.allow_no_causal_effect,
                max_path_length=args.max_path_length,
                path_tau=args.path_tau,
                path_min_segment_length=args.path_min_segment_length,
                path_max_segment_length=args.path_max_segment_length,
                path_forbid_direct_edge=False,
                path_direct_edge_beta=args.path_direct_edge_beta,
            )

            result = explanatory_causal_discovery(
                data=data,
                learner=learner,
                expert=expert,
                ground_truth=gt_adj,
                dataset_name=args.dataset,
                n_rounds=5,
                k=args.k,
                normalize_penalties=args.normalize_penalties,
            )

            metrics = compute_metrics(result.final_graph, gt_adj)
            shds.append(metrics.shd)

            # Report intermediate result so the pruner can act
            trial.report(mean(shds), step)
            if trial.should_prune():
                raise optuna.TrialPruned()

        return mean(shds)

    return objective


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Tune DAGMA + expert hyperparameters with Optuna.",
    )

    # --- Optuna settings ---
    g = p.add_argument_group("Optuna")
    g.add_argument("--n-trials", type=int, default=100,
                   help="Number of Optuna trials (default: 100).")
    g.add_argument("--timeout", type=int, default=None,
                   help="Stop after this many seconds (default: unlimited).")
    g.add_argument("--study-name", default=None,
                   help="Name of the Optuna study (default: auto-generated).")
    g.add_argument("--output-dir", default="tuning_results",
                   help="Directory for the SQLite DB and result files.")
    g.add_argument("--pruner", default="median",
                   choices=["median", "none"],
                   help="Optuna pruner strategy (default: median).")
    g.add_argument("--n-jobs", type=int, default=1,
                   help="Parallel trial workers (default: 1).")

    # --- Expert (fixed) settings ---
    g = p.add_argument_group("Expert")
    g.add_argument("--allow-no-causal-effect", dest="allow_no_causal_effect",
                   action="store_true", default=False,
                   help="Allow the expert to give NoCausalEffect feedback (default: False)")

    # --- Experiment (fixed) settings ---
    g = p.add_argument_group("Experiment")
    g.add_argument("--dataset", required=True)
    g.add_argument("--seeds", type=int, nargs="+", default=[41, 42, 43])
    g.add_argument("--k", type=int, default=5)
    g.add_argument("--normalize-penalties", dest="normalize_penalties",
                   action="store_true")
    g.add_argument("--no-standardize", dest="no_standardize",
                   action="store_true")
    g.add_argument("--num-samples", type=int, default=None)
    g.add_argument("--synthetic-config-json", default=None)
    g.add_argument("--learner-variant", dest="learner_variant",
                   default="linear")

    # --- Expert (fixed) settings ---
    g = p.add_argument_group("Expert")
    g.add_argument(
        "--error-rate",
        type=float,
        default=0.0,
        help=(
            "Structural mismatch rate for the expert belief graph, measured "
            "as a fraction of off-diagonal directed adjacency entries."
        ),
    )
    g.add_argument("--max-path-length", dest="max_path_length",
                   type=int, default=5)
    g.add_argument("--path-tau", type=float, default=0.8)
    g.add_argument("--path-min-segment-length", dest="path_min_segment_length",
                   type=int, default=2)
    g.add_argument("--path-max-segment-length", dest="path_max_segment_length",
                   type=int, default=5)
    g.add_argument("--path-direct-edge-beta", dest="path_direct_edge_beta",
                   type=float, default=3.0)

    return p


def main() -> int:
    args = build_parser().parse_args()

    repo_root = _prepare_sys_path()
    out_dir = repo_root / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    study_name = args.study_name or (
        f"{args.dataset}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    storage = f"sqlite:///{out_dir / study_name}.db"

    pruner: optuna.pruners.BasePruner
    if args.pruner == "median":
        pruner = optuna.pruners.MedianPruner(
            n_startup_trials=5, n_warmup_steps=1,
        )
    else:
        pruner = optuna.pruners.NopPruner()

    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        direction="minimize",
        pruner=pruner,
        load_if_exists=True,
    )

    print(f"Study '{study_name}' -> {storage}")
    print(f"  dataset        = {args.dataset}")
    print(f"  seeds          = {args.seeds}")
    print(f"  n_trials       = {args.n_trials}")
    print(f"  timeout        = {args.timeout}")
    print("  feedback_mode  = path (fixed)")
    print("  min_path_len   = 2 (fixed, no direct edges)")
    print("  n_rounds       = 5 (fixed)")
    print()

    study.optimize(
        make_objective(args),
        n_trials=args.n_trials,
        timeout=args.timeout,
        n_jobs=args.n_jobs,
        show_progress_bar=True,
    )

    # ---- Save summary ----
    print("\n===== Best trial =====")
    best = study.best_trial
    print(f"  Value (mean SHD): {best.value:.2f}")
    print(f"  Params: {json.dumps(best.params, indent=4)}")

    with open(out_dir / f"{study_name}_best.json", "w") as f:
        json.dump(
            {"value": best.value, "params": best.params,
             "number": best.number},
            f, indent=2,
        )

    df = study.trials_dataframe()
    csv_path = out_dir / f"{study_name}_trials.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nAll trials saved to {csv_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
