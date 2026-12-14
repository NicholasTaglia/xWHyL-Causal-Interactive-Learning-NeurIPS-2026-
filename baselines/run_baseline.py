"""Run one baseline causal-discovery experiment.

This script is the flexible counterpart to ``run_batch_experiments.py`` for
non-explanatory baselines. It uses the same Expert object the main loop uses
to sample N prior edges (at a chosen error rate), then fits a baseline once.

Examples
--------
Run plain PC on the SACHS dataset, no priors:
    python scripts/run_baseline.py --dataset SACHS --baseline pc

Run PC with 10 prior edges sampled from a 10%-noisy expert:
    python scripts/run_baseline.py --dataset ER2_linear_25 --baseline pc_with_constraints \\
        --n-prior-edges 10 --oracle-error-rate 0.1 --seed 1

Pass arbitrary baseline kwargs as JSON:
    python scripts/run_baseline.py --dataset ER2_linear_25 --baseline dagma \\
        --baseline-kwargs '{"lambda1": 0.05, "loss_type": "l2"}'
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from baselines.base import BaselineRegistry  # noqa: E402
from baselines.runner import run_baseline_experiment  # noqa: E402
from baselines import wrappers  # noqa: F401, E402  (populates the registry)


def _parse_kwargs_json(raw: str | None, flag_name: str) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except Exception:
        try:
            parsed = ast.literal_eval(raw)
        except Exception as exc:
            raise ValueError(f"Could not parse {flag_name}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{flag_name} must decode to a JSON object (dict).")
    return parsed


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a single baseline causal-discovery experiment.",
    )

    parser.add_argument("--dataset", required=True, help="Dataset identifier passed to load_data.")
    parser.add_argument(
        "--baseline",
        required=True,
        choices=BaselineRegistry.list_baselines(),
        help="Baseline registry name.",
    )
    parser.add_argument(
        "--baseline-kwargs",
        dest="baseline_kwargs",
        default=None,
        help="JSON dict of constructor kwargs for the baseline.",
    )
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument(
        "--output-dir",
        dest="output_dir",
        default=None,
        help="Output directory. If omitted, defaults to "
             "results/baseline_<dataset>_<baseline>_<timestamp>/seed_<seed>.",
    )

    # Prior knowledge
    prior = parser.add_argument_group("prior knowledge")
    prior.add_argument(
        "--n-prior-edges",
        dest="n_prior_edges",
        type=int,
        default=0,
        help="Number of edge-level priors to sample from the expert (0 = none).",
    )
    prior.add_argument(
        "--oracle-error-rate",
        dest="oracle_error_rate",
        type=float,
        default=0.0,
        help="Belief-graph corruption rate of the expert sampling priors.",
    )
    prior.add_argument(
        "--expert-kwargs",
        dest="expert_kwargs",
        default=None,
        help="JSON dict of additional kwargs forwarded to the Expert constructor.",
    )

    # Data overrides
    data = parser.add_argument_group("data")
    data.add_argument("--synthetic-config", dest="synthetic_config", default=None)
    data.add_argument("--num-samples", dest="num_samples", type=int, default=None)
    data.add_argument(
        "--standardize",
        action="store_true",
        help="Enable per-column standardization (default: off, matches synthetic grid).",
    )
    data.add_argument(
        "--standardize-mode",
        dest="standardize_mode",
        choices=["none", "center", "standardize"],
        default=None,
        help="Explicit preprocessing mode. Overrides --standardize when provided.",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    baseline_kwargs = _parse_kwargs_json(args.baseline_kwargs, "--baseline-kwargs")
    expert_kwargs = _parse_kwargs_json(args.expert_kwargs, "--expert-kwargs")

    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = (
            REPO_ROOT
            / "results"
            / f"baseline_{args.dataset}_{args.baseline}_{timestamp}"
            / f"seed_{args.seed}"
        )

    print(f"Baseline run: {args.baseline} on {args.dataset}")
    print(f"  seed                = {args.seed}")
    print(f"  baseline_kwargs     = {baseline_kwargs}")
    print(f"  accepts_constraints = {BaselineRegistry.accepts_constraints(args.baseline)}")
    print(f"  n_prior_edges       = {args.n_prior_edges}")
    print(f"  oracle_error_rate   = {args.oracle_error_rate}")
    print(f"  standardize         = {args.standardize}")
    print(f"  standardize_mode    = {args.standardize_mode}")
    print(f"  output_dir          = {output_dir}")

    run_baseline_experiment(
        dataset=args.dataset,
        baseline_name=args.baseline,
        baseline_kwargs=baseline_kwargs,
        seed=args.seed,
        n_prior_edges=args.n_prior_edges,
        oracle_error_rate=args.oracle_error_rate,
        expert_kwargs=expert_kwargs,
        output_dir=output_dir,
        synthetic_config=args.synthetic_config,
        num_samples=args.num_samples,
        standardize=args.standardize,
        standardize_mode=args.standardize_mode,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
