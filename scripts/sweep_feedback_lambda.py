"""Sweep expert-feedback strength under structurally imperfect supervision.

This script measures how strongly NOTEARS linear should trust expert
feedback on synthetic ER graphs with 20 nodes when the expert's
believed graph differs structurally from the ground truth by 20% of the
directed adjacency entries. For each seed it runs:

1. A data-only baseline.
2. A faulty expert condition (error_rate=0.2).

It then recommends the lambda (implemented as ``penalty_coeff`` on the
expert) that minimizes the faulty-expert SHD while also reporting how
well the learned graph accepts good feedback and rejects bad feedback.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
import io
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import numpy as np


def _prepare_sys_path() -> Path:
    """Ensure the repository ``src/`` directory is importable."""
    repo_root = Path(__file__).resolve().parents[1]
    src_dir = repo_root / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    return repo_root


REPO_ROOT = _prepare_sys_path()

from causal_explanatory_learning import explanatory_causal_discovery
from data.load_data import load_data
from expert import Expert
from factories.LearnerFactory import create_learner
from metrics import CausalMetrics
from utils.graph import ground_truth_to_adjacency


DEFAULT_DATASET = "ER_linear_20"
DEFAULT_SEEDS = [41] #, 42, 43, 44, 45]
DEFAULT_LAMBDAS = [0.0, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0]


def _print_progress(message: str) -> None:
    print(message, flush=True)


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


def _run_job(
    *,
    seed: int,
    condition: str,
    args_dict: dict[str, Any],
    lambda_value: float | None = None,
    baseline_metrics_dict: dict[str, Any] | None = None,
) -> dict[str, Any]:
    args = argparse.Namespace(**args_dict)
    quiet = (not args.verbose_runs) or args.max_workers > 1

    _set_seeds(seed)
    data, gt_adj, columns, gt_weights = _load_seed_data(
        dataset=args.dataset,
        seed=seed,
        standardize=not args.no_standardize,
        num_samples=args.num_samples,
    )

    if condition == "baseline":
        _print_progress(f"Seed {seed}: baseline run starting...")
        baseline_result, baseline_runtime = _run_experiment(
            data=data,
            gt_adj=gt_adj,
            learner=_make_learner(args),
            expert=_make_expert(
                gt_adj,
                columns,
                gt_weights,
                args,
                error_rate=0.0,
                penalty_coeff=0.0,
            ),
            dataset_name=args.dataset,
            n_rounds=0,
            k=args.k,
            active_penalty_window=args.active_penalty_window,
            filter_satisfied_penalties=args.filter_satisfied_penalties,
            normalize_penalties=args.normalize_penalties,
            quiet=quiet,
        )
        baseline_metrics = baseline_result.final_metrics
        baseline_row = _baseline_row(seed, baseline_runtime, baseline_metrics)
        _print_progress(
            f"Seed {seed}: baseline run finished "
            f"(SHD={baseline_metrics.shd}, F1={baseline_metrics.f1:.3f}, "
            f"runtime={baseline_runtime:.2f}s)"
        )
        return {
            "seed": seed,
            "condition": "baseline",
            "row": baseline_row,
            "baseline_metrics": baseline_metrics.to_dict(),
        }

    if condition != "faulty":
        raise ValueError(f"Unsupported condition: {condition}")
    if lambda_value is None:
        raise ValueError("Faulty jobs require a lambda value.")
    if baseline_metrics_dict is None:
        raise ValueError("Faulty jobs require baseline metrics for the same seed.")

    baseline_metrics = CausalMetrics(**baseline_metrics_dict)
    _print_progress(f"Seed {seed}: lambda {lambda_value:.3f} starting...")
    faulty_result, faulty_runtime = _run_experiment(
        data=data,
        gt_adj=gt_adj,
        learner=_make_learner(args),
        expert=_make_expert(
            gt_adj,
            columns,
            gt_weights,
            args,
            error_rate=args.faulty_error_rate,
            penalty_coeff=lambda_value,
        ),
        dataset_name=args.dataset,
        n_rounds=args.n_rounds,
        k=args.k,
        active_penalty_window=args.active_penalty_window,
        filter_satisfied_penalties=args.filter_satisfied_penalties,
        normalize_penalties=args.normalize_penalties,
        quiet=quiet,
    )
    faulty_row = _condition_row(
        seed=seed,
        lambda_value=lambda_value,
        condition="faulty",
        error_rate=args.faulty_error_rate,
        runtime_seconds=faulty_runtime,
        baseline_metrics=baseline_metrics,
        result=faulty_result,
    )
    _print_progress(
        f"Seed {seed}: lambda {lambda_value:.3f} finished "
        f"(SHD={faulty_row['final_shd']}, gain={float(faulty_row['gain_shd']):.3f}, "
        f"penalties={faulty_row['final_n_penalties']}, runtime={faulty_runtime:.2f}s)"
    )
    return {
        "seed": seed,
        "condition": "faulty",
        "lambda": lambda_value,
        "row": faulty_row,
    }


def _run_jobs_in_stage(
    *,
    job_specs: list[dict[str, Any]],
    args_dict: dict[str, Any],
) -> list[dict[str, Any]]:
    if not job_specs:
        return []

    max_workers = int(args_dict["max_workers"])
    if max_workers == 1:
        return [_run_job(args_dict=args_dict, **job_spec) for job_spec in job_specs]

    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        future_to_job = {
            executor.submit(_run_job, args_dict=args_dict, **job_spec): job_spec
            for job_spec in job_specs
        }
        for future in as_completed(future_to_job):
            results.append(future.result())
    return results


def _sort_raw_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    condition_order = {"baseline": 0, "faulty": 1}

    def _key(row: dict[str, Any]) -> tuple[int, int, float]:
        lambda_value = -1.0 if row["condition"] == "baseline" else float(row["lambda"])
        return (
            int(row["seed"]),
            condition_order.get(str(row["condition"]), 99),
            lambda_value,
        )

    return sorted(rows, key=_key)


def _mean(values: list[float]) -> float:
    return mean(values) if values else float("nan")


def _std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    return stdev(values)


def _safe_ratio(numerator: float, denominator: float) -> float | None:
    if abs(denominator) < 1e-12:
        return None
    return numerator / denominator


def _round_or_none(value: float | None, digits: int = 6) -> float | None:
    if value is None:
        return None
    return round(value, digits)


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _make_batch_dir(base_dir: Path, dataset: str) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    batch_dir = base_dir / f"lambda_sweep_{dataset}_{timestamp}"
    batch_dir.mkdir(parents=True, exist_ok=True)
    return batch_dir


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=_json_default)


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _load_seed_data(
    dataset: str,
    seed: int,
    standardize: bool,
    num_samples: int | None,
) -> tuple[Any, np.ndarray, list[str], np.ndarray | None]:
    load_kwargs: dict[str, Any] = {
        "standardize": standardize,
        "seed": seed,
    }
    if num_samples is not None:
        load_kwargs["num_samples"] = num_samples

    data, ground_truth_dict = load_data(dataset, **load_kwargs)
    columns = list(data.columns)
    gt_adj = ground_truth_to_adjacency(ground_truth_dict, columns)
    gt_weights = ground_truth_dict.get("weight_matrix")
    return data, gt_adj, columns, gt_weights


def _make_learner(args: argparse.Namespace):
    return create_learner(
        "notears",
        variant="linear",
        verbose=args.verbose_learner,
        lambda1=args.lambda1,
        lambda1_feedback=args.lambda1_feedback,
        gamma=args.gamma,
        w_threshold=args.w_threshold,
        lr=args.lr,
        feedback_lr=args.feedback_lr,
        main_iter=args.main_iter,
        h_tol=args.h_tol,
    )


def _make_expert(
    gt_adj: np.ndarray,
    columns: list[str],
    gt_weights: np.ndarray | None,
    args: argparse.Namespace,
    *,
    error_rate: float,
    penalty_coeff: float,
) -> Expert:
    return Expert(
        ground_truth=gt_adj,
        error_rate=error_rate,
        penalty_coeff=penalty_coeff,
        max_path_length=args.max_path_length,
        min_path_length=args.min_path_length,
        allow_no_causal_effect=args.allow_no_causal_effect,
        feedback_mode=args.feedback_mode,
        ground_truth_weights=gt_weights,
        debug=args.expert_debug,
        column_names=columns,
    )


def _run_experiment(
    *,
    data: Any,
    gt_adj: np.ndarray,
    learner: Any,
    expert: Expert,
    dataset_name: str,
    n_rounds: int,
    k: int,
    active_penalty_window: int | None,
    filter_satisfied_penalties: bool,
    normalize_penalties: bool,
    quiet: bool,
) -> tuple[Any, float]:
    started = time.time()
    if quiet:
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            result = explanatory_causal_discovery(
                data=data,
                learner=learner,
                expert=expert,
                ground_truth=gt_adj,
                dataset_name=dataset_name,
                n_rounds=n_rounds,
                k=k,
                active_penalty_window=active_penalty_window,
                filter_satisfied_penalties=filter_satisfied_penalties,
                normalize_penalties=normalize_penalties,
            )
    else:
        result = explanatory_causal_discovery(
            data=data,
            learner=learner,
            expert=expert,
            ground_truth=gt_adj,
            dataset_name=dataset_name,
            n_rounds=n_rounds,
            k=k,
            active_penalty_window=active_penalty_window,
            filter_satisfied_penalties=filter_satisfied_penalties,
            normalize_penalties=normalize_penalties,
        )
    return result, time.time() - started


def _baseline_row(seed: int, runtime_seconds: float, metrics: CausalMetrics) -> dict[str, Any]:
    return {
        "seed": seed,
        "lambda": "",
        "condition": "baseline",
        "error_rate": 0.0,
        "runtime_seconds": round(runtime_seconds, 6),
        "data_only_shd": metrics.shd,
        "data_only_mec_shd": metrics.mec_shd,
        "data_only_f1": round(metrics.f1, 6),
        "final_shd": metrics.shd,
        "final_mec_shd": metrics.mec_shd,
        "final_f1": round(metrics.f1, 6),
        "gain_shd": 0.0,
        "gain_mec_shd": 0.0,
        "regret_shd": 0.0,
        "regret_mec_shd": 0.0,
        "n_rounds_completed": 0,
        "final_n_penalties": 0,
        "final_active_penalties": 0,
        "total_feedback": 0,
        "good_feedback": 0,
        "bad_feedback": 0,
        "good_feedback_accepted": 0,
        "good_feedback_rejected": 0,
        "bad_feedback_accepted": 0,
        "bad_feedback_rejected": 0,
        "good_feedback_accept_rate": None,
        "good_feedback_reject_rate": None,
        "bad_feedback_accept_rate": None,
        "bad_feedback_reject_rate": None,
    }


def _condition_row(
    *,
    seed: int,
    lambda_value: float,
    condition: str,
    error_rate: float,
    runtime_seconds: float,
    baseline_metrics: CausalMetrics,
    result: Any,
) -> dict[str, Any]:
    final_round = result.rounds[-1]
    final_metrics = result.final_metrics
    feedback_summary = getattr(result, "feedback_acceptance_summary", {}) or {}
    gain_shd = baseline_metrics.shd - final_metrics.shd
    regret_shd = final_metrics.shd - baseline_metrics.shd
    baseline_mec_shd = baseline_metrics.mec_shd
    final_mec_shd = final_metrics.mec_shd
    gain_mec_shd = None
    regret_mec_shd = None
    if baseline_mec_shd is not None and final_mec_shd is not None:
        gain_mec_shd = baseline_mec_shd - final_mec_shd
        regret_mec_shd = final_mec_shd - baseline_mec_shd
    return {
        "seed": seed,
        "lambda": lambda_value,
        "condition": condition,
        "error_rate": error_rate,
        "runtime_seconds": round(runtime_seconds, 6),
        "data_only_shd": baseline_metrics.shd,
        "data_only_mec_shd": baseline_mec_shd,
        "data_only_f1": round(baseline_metrics.f1, 6),
        "final_shd": final_metrics.shd,
        "final_mec_shd": final_mec_shd,
        "final_f1": round(final_metrics.f1, 6),
        "gain_shd": gain_shd,
        "gain_mec_shd": gain_mec_shd,
        "regret_shd": regret_shd,
        "regret_mec_shd": regret_mec_shd,
        "n_rounds_completed": len(result.rounds) - 1,
        "final_n_penalties": final_round.cumulative_penalties,
        "final_active_penalties": final_round.active_penalties,
        "total_feedback": feedback_summary.get("total_feedback", 0),
        "good_feedback": feedback_summary.get("good_feedback", 0),
        "bad_feedback": feedback_summary.get("bad_feedback", 0),
        "good_feedback_accepted": feedback_summary.get("good_feedback_accepted", 0),
        "good_feedback_rejected": feedback_summary.get("good_feedback_rejected", 0),
        "bad_feedback_accepted": feedback_summary.get("bad_feedback_accepted", 0),
        "bad_feedback_rejected": feedback_summary.get("bad_feedback_rejected", 0),
        "good_feedback_accept_rate": feedback_summary.get("good_feedback_accept_rate"),
        "good_feedback_reject_rate": feedback_summary.get("good_feedback_reject_rate"),
        "bad_feedback_accept_rate": feedback_summary.get("bad_feedback_accept_rate"),
        "bad_feedback_reject_rate": feedback_summary.get("bad_feedback_reject_rate"),
    }


def _aggregate_lambda(
    lambda_value: float,
    baseline_rows: list[dict[str, Any]],
    faulty_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    baseline_shds = [float(row["final_shd"]) for row in baseline_rows]
    baseline_f1s = [float(row["final_f1"]) for row in baseline_rows]
    faulty_shds = [float(row["final_shd"]) for row in faulty_rows]
    faulty_f1s = [float(row["final_f1"]) for row in faulty_rows]
    faulty_gains = [float(row["gain_shd"]) for row in faulty_rows]
    faulty_runtimes = [float(row["runtime_seconds"]) for row in faulty_rows]
    faulty_good_accept_rates = [
        float(row["good_feedback_accept_rate"])
        for row in faulty_rows
        if row["good_feedback_accept_rate"] is not None
    ]
    faulty_good_reject_rates = [
        float(row["good_feedback_reject_rate"])
        for row in faulty_rows
        if row["good_feedback_reject_rate"] is not None
    ]
    faulty_bad_accept_rates = [
        float(row["bad_feedback_accept_rate"])
        for row in faulty_rows
        if row["bad_feedback_accept_rate"] is not None
    ]
    faulty_bad_reject_rates = [
        float(row["bad_feedback_reject_rate"])
        for row in faulty_rows
        if row["bad_feedback_reject_rate"] is not None
    ]

    mean_baseline_shd = _mean(baseline_shds)
    mean_faulty_shd = _mean(faulty_shds)
    mean_faulty_gain = _mean(faulty_gains)

    return {
        "lambda": lambda_value,
        "n_seeds": len(faulty_rows),
        "baseline_mean_shd": round(mean_baseline_shd, 6),
        "baseline_std_shd": round(_std(baseline_shds), 6),
        "baseline_mean_f1": round(_mean(baseline_f1s), 6),
        "faulty_mean_shd": round(mean_faulty_shd, 6),
        "faulty_std_shd": round(_std(faulty_shds), 6),
        "faulty_mean_f1": round(_mean(faulty_f1s), 6),
        "faulty_gain_mean_shd": round(mean_faulty_gain, 6),
        "faulty_gain_std_shd": round(_std(faulty_gains), 6),
        "faulty_regret_mean_shd": round(mean_faulty_shd - mean_baseline_shd, 6),
        "faulty_mean_good_feedback_accept_rate": _round_or_none(
            _mean(faulty_good_accept_rates) if faulty_good_accept_rates else None
        ),
        "faulty_mean_good_feedback_reject_rate": _round_or_none(
            _mean(faulty_good_reject_rates) if faulty_good_reject_rates else None
        ),
        "faulty_mean_bad_feedback_accept_rate": _round_or_none(
            _mean(faulty_bad_accept_rates) if faulty_bad_accept_rates else None
        ),
        "faulty_mean_bad_feedback_reject_rate": _round_or_none(
            _mean(faulty_bad_reject_rates) if faulty_bad_reject_rates else None
        ),
        "faulty_mean_runtime_seconds": round(_mean(faulty_runtimes), 6),
    }


def _recommend_lambda(summary_rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not summary_rows:
        raise ValueError("Cannot recommend a lambda from an empty summary.")

    ranked = sorted(
        summary_rows,
        key=lambda row: (
            float(row["faulty_mean_shd"]),
            -float(row["faulty_gain_mean_shd"]),
            -float(row["faulty_mean_bad_feedback_reject_rate"] or -1e9),
            -float(row["faulty_mean_good_feedback_accept_rate"] or -1e9),
            float(row["lambda"]),
        ),
    )
    best = ranked[0]
    return {
        "best_lambda": best["lambda"],
        "selection_rule": "min faulty_mean_shd, then max faulty_gain_mean_shd, then max faulty_mean_bad_feedback_reject_rate, then max faulty_mean_good_feedback_accept_rate",
        "best_summary": best,
        "top_candidates": ranked[: min(3, len(ranked))],
    }


def _print_summary_table(summary_rows: list[dict[str, Any]], recommendation: dict[str, Any]) -> None:
    print("\nLambda sweep summary")
    print("=" * 88)
    header = (
        f"{'lambda':>8}  {'base SHD':>9}  {'faulty SHD':>10}  "
        f"{'good acc':>9}  {'bad rej':>9}  {'faulty gain':>11}"
    )
    print(header)
    print("-" * len(header))
    for row in summary_rows:
        good_accept = row["faulty_mean_good_feedback_accept_rate"]
        bad_reject = row["faulty_mean_bad_feedback_reject_rate"]
        good_accept_text = "n/a" if good_accept is None else f"{float(good_accept):.3f}"
        bad_reject_text = "n/a" if bad_reject is None else f"{float(bad_reject):.3f}"
        print(
            f"{float(row['lambda']):8.3f}  "
            f"{float(row['baseline_mean_shd']):9.3f}  "
            f"{float(row['faulty_mean_shd']):10.3f}  "
            f"{good_accept_text:>9}  "
            f"{bad_reject_text:>9}  "
            f"{float(row['faulty_gain_mean_shd']):11.3f}"
        )

    best = recommendation["best_summary"]
    print("-" * len(header))
    print(
        "Recommended lambda: "
        f"{float(best['lambda']):.3f} "
        f"(faulty SHD={float(best['faulty_mean_shd']):.3f}, "
        f"good accept={best['faulty_mean_good_feedback_accept_rate']}, "
        f"bad reject={best['faulty_mean_bad_feedback_reject_rate']}, "
        f"faulty gain={float(best['faulty_gain_mean_shd']):.3f})"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sweep expert-feedback lambda on ER_linear_20 with NOTEARS linear.",
    )
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--lambdas", type=float, nargs="+", default=DEFAULT_LAMBDAS)
    parser.add_argument("--num-samples", type=int, default=5000)
    parser.add_argument("--n-rounds", type=int, default=3)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument(
        "--faulty-error-rate",
        type=float,
        default=0.2,
        help=(
            "Structural mismatch rate for the expert belief graph, measured "
            "as a fraction of off-diagonal directed adjacency entries."
        ),
    )
    parser.add_argument("--output-dir", default="batch_results")
    parser.add_argument("--max-workers", type=int, default=1)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verbose-runs", action="store_true")
    parser.add_argument("--verbose-learner", action="store_true")
    parser.add_argument("--expert-debug", action="store_true")
    parser.add_argument("--no-standardize", action="store_true")
    parser.add_argument("--normalize-penalties", action="store_true")
    parser.add_argument("--filter-satisfied-penalties", action="store_true")
    parser.add_argument("--active-penalty-window", type=int, default=None)

    parser.add_argument("--feedback-mode", default="binary")
    parser.add_argument("--min-path-length", type=int, default=1)
    parser.add_argument("--max-path-length", type=int, default=1)

    parser.add_argument(
        "--disallow-no-causal-effect",
        dest="allow_no_causal_effect",
        action="store_false",
        help="Disable NoCausalEffect feedback so the expert only adds positive constraints.",
    )
    parser.set_defaults(allow_no_causal_effect=True)

    parser.add_argument("--lambda1", type=float, default=0.02)
    parser.add_argument("--lambda1-feedback", type=float, default=0.1)
    parser.add_argument("--gamma", type=float, default=0.8)
    parser.add_argument("--w-threshold", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--feedback-lr", type=float, default=0.001)
    parser.add_argument("--main-iter", type=int, default=100)
    parser.add_argument("--h-tol", type=float, default=1e-8)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.smoke_test:
        if args.seeds == DEFAULT_SEEDS:
            args.seeds = [41, 42]
        if args.lambdas == DEFAULT_LAMBDAS:
            args.lambdas = [0.0, 0.1, 0.5, 1.0]
        if args.n_rounds == 3:
            args.n_rounds = 3
        if args.k == 5:
            args.k = 3

    args.lambdas = sorted(dict.fromkeys(args.lambdas))

    if args.faulty_error_rate < 0.0 or args.faulty_error_rate > 1.0:
        raise ValueError("--faulty-error-rate must be in [0, 1].")
    if args.n_rounds < 0:
        raise ValueError("--n-rounds must be non-negative.")
    if args.k <= 0:
        raise ValueError("--k must be positive.")
    if args.max_workers <= 0:
        raise ValueError("--max-workers must be positive.")
    if not args.lambdas:
        raise ValueError("Provide at least one lambda value.")

    batch_dir = _make_batch_dir(Path(args.output_dir), args.dataset)
    manifest = {
        "created_at": datetime.now().isoformat(),
        "script": Path(__file__).name,
        "dataset": args.dataset,
        "seeds": args.seeds,
        "lambdas": args.lambdas,
        "faulty_error_rate": args.faulty_error_rate,
        "max_workers": args.max_workers,
        "n_rounds": args.n_rounds,
        "k": args.k,
        "feedback_mode": args.feedback_mode,
        "min_path_length": args.min_path_length,
        "max_path_length": args.max_path_length,
        "allow_no_causal_effect": args.allow_no_causal_effect,
        "standardize": not args.no_standardize,
        "normalize_penalties": args.normalize_penalties,
        "filter_satisfied_penalties": args.filter_satisfied_penalties,
        "active_penalty_window": args.active_penalty_window,
        "learner": {
            "name": "notears",
            "variant": "linear",
            "lambda1": args.lambda1,
            "lambda1_feedback": args.lambda1_feedback,
            "gamma": args.gamma,
            "w_threshold": args.w_threshold,
            "lr": args.lr,
            "feedback_lr": args.feedback_lr,
            "main_iter": args.main_iter,
            "h_tol": args.h_tol,
        },
    }
    _write_json(batch_dir / "batch_config.json", manifest)

    print(f"Output folder: {batch_dir}")
    print(
        f"Dataset={args.dataset}, seeds={args.seeds}, lambdas={args.lambdas}, "
        f"faulty_error_rate={args.faulty_error_rate}"
    )
    print(f"Run workers={args.max_workers}")
    print(
        f"Planned work: {len(args.seeds)} seed(s), {len(args.lambdas)} lambda value(s), "
        f"{len(args.seeds) * (1 + len(args.lambdas))} total run(s) including baselines"
    )
    print(
        f"Feedback mode={args.feedback_mode}, direct-range=[{args.min_path_length}, {args.max_path_length}], "
        f"allow_no_causal_effect={args.allow_no_causal_effect}"
    )

    if args.dry_run:
        print("Dry run requested. Configuration saved; no experiments executed.")
        return 0

    raw_rows: list[dict[str, Any]] = []
    baseline_rows: list[dict[str, Any]] = []
    faulty_rows_by_lambda: dict[float, list[dict[str, Any]]] = {value: [] for value in args.lambdas}
    baseline_metrics_by_seed: dict[int, CausalMetrics] = {}

    args_dict = vars(args).copy()
    baseline_job_specs = [
        {
            "seed": seed,
            "condition": "baseline",
        }
        for seed in args.seeds
    ]
    _print_progress(f"Running {len(baseline_job_specs)} baseline job(s)...")
    baseline_job_results = _run_jobs_in_stage(
        job_specs=baseline_job_specs,
        args_dict=args_dict,
    )
    baseline_job_results.sort(key=lambda item: int(item["seed"]))

    for baseline_job_result in baseline_job_results:
        seed = int(baseline_job_result["seed"])
        baseline_row = baseline_job_result["row"]
        baseline_rows.append(baseline_row)
        raw_rows.append(baseline_row)
        baseline_metrics_by_seed[seed] = CausalMetrics(**baseline_job_result["baseline_metrics"])

    faulty_job_specs = [
        {
            "seed": seed,
            "condition": "faulty",
            "lambda_value": lambda_value,
            "baseline_metrics_dict": baseline_metrics_by_seed[seed].to_dict(),
        }
        for seed in args.seeds
        for lambda_value in args.lambdas
    ]
    _print_progress(f"Running {len(faulty_job_specs)} faulty job(s)...")
    faulty_job_results = _run_jobs_in_stage(
        job_specs=faulty_job_specs,
        args_dict=args_dict,
    )

    for faulty_job_result in faulty_job_results:
        faulty_row = faulty_job_result["row"]
        lambda_value = float(faulty_row["lambda"])
        faulty_rows_by_lambda[lambda_value].append(faulty_row)
        raw_rows.append(faulty_row)

    raw_rows = _sort_raw_rows(raw_rows)
    baseline_rows_by_seed = {
        int(row["seed"]): row
        for row in baseline_rows
    }

    for seed in args.seeds:
        baseline_row = baseline_rows_by_seed[seed]

        print(
            f"\nSeed {seed}: baseline SHD={baseline_row['final_shd']}, "
            f"F1={float(baseline_row['final_f1']):.3f}, "
            f"runtime={float(baseline_row['runtime_seconds']):.2f}s"
        )

        faulty_rows = [
            row for row in raw_rows
            if row["condition"] == "faulty" and int(row["seed"]) == seed
        ]
        for faulty_row in faulty_rows:
            print(
                f"  lambda={float(faulty_row['lambda']):.3f}: faulty SHD={faulty_row['final_shd']}, "
                f"faulty gain={float(faulty_row['gain_shd']):.3f}"
            )

    summary_rows = [
        _aggregate_lambda(
            lambda_value=lambda_value,
            baseline_rows=baseline_rows,
            faulty_rows=faulty_rows_by_lambda[lambda_value],
        )
        for lambda_value in args.lambdas
    ]
    summary_rows.sort(key=lambda row: float(row["lambda"]))
    recommendation = _recommend_lambda(summary_rows)

    raw_fieldnames = [
        "seed",
        "lambda",
        "condition",
        "error_rate",
        "runtime_seconds",
        "data_only_shd",
        "data_only_mec_shd",
        "data_only_f1",
        "final_shd",
        "final_mec_shd",
        "final_f1",
        "gain_shd",
        "gain_mec_shd",
        "regret_shd",
        "regret_mec_shd",
        "n_rounds_completed",
        "final_n_penalties",
        "final_active_penalties",
        "total_feedback",
        "good_feedback",
        "bad_feedback",
        "good_feedback_accepted",
        "good_feedback_rejected",
        "bad_feedback_accepted",
        "bad_feedback_rejected",
        "good_feedback_accept_rate",
        "good_feedback_reject_rate",
        "bad_feedback_accept_rate",
        "bad_feedback_reject_rate",
    ]
    summary_fieldnames = [
        "lambda",
        "n_seeds",
        "baseline_mean_shd",
        "baseline_std_shd",
        "baseline_mean_f1",
        "faulty_mean_shd",
        "faulty_std_shd",
        "faulty_mean_f1",
        "faulty_gain_mean_shd",
        "faulty_gain_std_shd",
        "faulty_regret_mean_shd",
        "faulty_mean_good_feedback_accept_rate",
        "faulty_mean_good_feedback_reject_rate",
        "faulty_mean_bad_feedback_accept_rate",
        "faulty_mean_bad_feedback_reject_rate",
        "faulty_mean_runtime_seconds",
    ]

    _write_csv(batch_dir / "raw_rows.csv", raw_rows, raw_fieldnames)
    _write_csv(batch_dir / "aggregated_lambda_summary.csv", summary_rows, summary_fieldnames)
    _write_json(batch_dir / "recommendation.json", recommendation)

    payload = {
        "recommendation": recommendation,
        "summary_rows": summary_rows,
        "baseline_by_seed": {
            str(seed): baseline_metrics_by_seed[seed].to_dict()
            for seed in args.seeds
        },
    }
    _write_json(batch_dir / "summary.json", payload)

    _print_summary_table(summary_rows, recommendation)
    print(f"\nSaved raw rows to {batch_dir / 'raw_rows.csv'}")
    print(f"Saved aggregate summary to {batch_dir / 'aggregated_lambda_summary.csv'}")
    print(f"Saved recommendation to {batch_dir / 'recommendation.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())