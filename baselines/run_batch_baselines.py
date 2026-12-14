"""Batch runner for baseline causal-discovery experiments.

Three operating modes
---------------------
1. **Legacy in-process** (default):
   Runs all (baseline, seed, prior config) combinations sequentially in one
   process. Useful for small grids and local debugging.
   ::

       python scripts/run_batch_baselines.py --dataset ER2_linear_25 \\
           --baselines pc dagma xges --seeds 1 2 3

2. **Single-run worker** (``--single-run``):
   Executes exactly one (seed, baseline, prior config) experiment and writes
   results to ``--output-dir``. Intended to be invoked by cluster jobs.

3. **Grid launcher** (``--grid-config grid.json``):
   Reads a grid JSON, takes the Cartesian product of the ``grid`` block, and
   submits one ``bsub`` job per chunk of (config x seed) combinations.

Grid JSON schema
~~~~~~~~~~~~~~~~
.. code-block:: json

   {
     "batch_dir": "batch_results_baselines",
     "bsub": {"queue": "batch_cpu", "cores": 2, "memory": 40000, "time": "12:00"},
     "configs_per_job": 5,
     "common": {
       "dataset": "ER2_linear_100",
       "num_samples": 10000,
       "seeds": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
     },
     "grid": {
       "baseline": ["pc", "pc_with_constraints", "dagma", "xges"],
       "n_prior_edges": [0, 5, 10, 20],
       "oracle_error_rate": [0, 0.05, 0.1, 0.2, 0.5]
     }
   }

The Cartesian product is taken over ``grid``; ``common`` provides defaults
applied to every config. Baselines that ignore prior knowledge will simply
ignore ``n_prior_edges`` and ``oracle_error_rate`` (they are still recorded
in the output for traceability).
"""

from __future__ import annotations

import argparse
import ast
import itertools
import json
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

SCRIPT_PATH = Path(__file__).resolve()
DEFAULT_SEED = 41

from base import BaselineRegistry  # noqa: E402
from runner import run_baseline_experiment  # noqa: E402
import wrappers  # noqa: F401, E402


# ---------------------------------------------------------------------------
# Helpers shared with run_batch_experiments.py
# ---------------------------------------------------------------------------
def _parse_kwargs_json(raw: Any, flag_name: str) -> dict[str, Any]:
    if raw is None or raw == "":
        return {}
    if isinstance(raw, dict):
        return dict(raw)
    try:
        parsed = json.loads(raw)
    except Exception:
        parsed = ast.literal_eval(raw)
    if not isinstance(parsed, dict):
        raise ValueError(f"{flag_name} must decode to a JSON object (dict).")
    return parsed


def _resolve_seed_list(seeds: list[int] | None) -> list[int]:
    if not seeds:
        return [DEFAULT_SEED]
    return [int(s) for s in seeds]


def _config_label(varying_params: dict[str, Any]) -> str:
    parts = []
    for key, val in sorted(varying_params.items()):
        short_val = "null" if val is None else str(val)
        if len(short_val) > 30:
            short_val = short_val[:27] + "..."
        parts.append(f"{key}={short_val}")
    return "__".join(parts) if parts else "default"


def _shell_join(parts: list[str]) -> str:
    return " ".join(shlex.quote(p) for p in parts)


def _write_job_script(
    script_path: Path,
    repo_root: Path,
    worker_cmds: list[str],
    preamble: str | None = None,
) -> None:
    lines = [
        "#!/usr/bin/env bash",
        "set -eo pipefail",
        f"cd {_shell_join([str(repo_root)])}",
    ]
    if preamble:
        lines.append(preamble)
    lines.append("set -u")
    lines.extend(worker_cmds)
    script_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def _expand_grid(grid_cfg: dict[str, list]) -> tuple[list[dict[str, Any]], list[str]]:
    if not grid_cfg:
        return [{}], []
    keys = sorted(grid_cfg.keys())
    value_lists = [grid_cfg[k] for k in keys]
    configs = [dict(zip(keys, combo)) for combo in itertools.product(*value_lists)]
    return configs, keys


def _chunk_items(items: list[Any], chunk_size: int) -> list[list[Any]]:
    if chunk_size <= 0:
        raise ValueError(f"configs_per_job must be positive, got {chunk_size}.")
    return [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]


# ---------------------------------------------------------------------------
# Single-run worker
# ---------------------------------------------------------------------------
def run_single(args: argparse.Namespace) -> int:
    if not args.output_dir:
        raise SystemExit("--output-dir is required with --single-run")
    if args.baseline is None:
        raise SystemExit("--baseline is required with --single-run")
    if args.dataset is None:
        raise SystemExit("--dataset is required with --single-run")

    baseline_kwargs = _parse_kwargs_json(args.baseline_kwargs, "--baseline-kwargs")
    expert_kwargs = _parse_kwargs_json(args.expert_kwargs, "--expert-kwargs")

    seed = args.seed if args.seed is not None else DEFAULT_SEED
    output_dir = Path(args.output_dir)

    run_baseline_experiment(
        dataset=args.dataset,
        baseline_name=args.baseline,
        baseline_kwargs=baseline_kwargs,
        seed=int(seed),
        n_prior_edges=int(args.n_prior_edges or 0),
        oracle_error_rate=float(args.oracle_error_rate or 0.0),
        expert_kwargs=expert_kwargs,
        output_dir=output_dir,
        synthetic_config=args.synthetic_config,
        num_samples=args.num_samples,
        standardize=bool(args.standardize),
        standardize_mode=args.standardize_mode,
    )
    return 0


# ---------------------------------------------------------------------------
# Argv assembly for cluster workers
# ---------------------------------------------------------------------------
def _worker_argv(
    cfg: dict[str, Any],
    *,
    seed: int,
    common: dict[str, Any],
    output_dir: Path,
) -> list[str]:
    """Build a sys.argv list that reproduces this single (cfg, seed) run."""
    merged = {**common, **cfg}

    argv: list[str] = [
        sys.executable,
        str(SCRIPT_PATH),
        "--single-run",
        "--output-dir",
        str(output_dir),
        "--seed",
        str(int(seed)),
        "--baseline",
        str(merged["baseline"]),
        "--dataset",
        str(merged["dataset"]),
    ]

    if "n_prior_edges" in merged:
        argv += ["--n-prior-edges", str(int(merged["n_prior_edges"]))]
    if "oracle_error_rate" in merged:
        argv += ["--oracle-error-rate", str(float(merged["oracle_error_rate"]))]
    if merged.get("baseline_kwargs"):
        argv += ["--baseline-kwargs", json.dumps(merged["baseline_kwargs"])]
    if merged.get("expert_kwargs"):
        argv += ["--expert-kwargs", json.dumps(merged["expert_kwargs"])]
    if merged.get("synthetic_config"):
        synth = merged["synthetic_config"]
        if isinstance(synth, dict):
            synth = json.dumps(synth)
        argv += ["--synthetic-config", str(synth)]
    if merged.get("num_samples") is not None:
        argv += ["--num-samples", str(int(merged["num_samples"]))]
    if merged.get("standardize"):
        argv += ["--standardize"]
    if merged.get("standardize_mode") is not None:
        argv += ["--standardize-mode", str(merged["standardize_mode"])]

    return argv


# ---------------------------------------------------------------------------
# Grid launcher
# ---------------------------------------------------------------------------
def run_grid(args: argparse.Namespace) -> int:
    grid_path = Path(args.grid_config)
    if not grid_path.is_absolute():
        grid_path = Path.cwd() / grid_path
    with open(grid_path, "r", encoding="utf-8") as f:
        grid_json = json.load(f)

    common: dict[str, Any] = grid_json.get("common", {})
    grid: dict[str, list] = grid_json.get("grid", {})
    bsub_cfg: dict[str, Any] = grid_json.get("bsub", {})
    batch_dir = Path(grid_json.get("batch_dir", args.batch_dir))
    configs_per_job = int(grid_json.get("configs_per_job", 1))

    seeds = common.pop("seeds", None) or grid.pop("seeds", None)
    if seeds is None:
        seeds = args.seeds
    if seeds is not None and not isinstance(seeds, list):
        seeds = list(seeds)
    seeds = _resolve_seed_list(seeds)

    bsub_queue = bsub_cfg.get("queue", args.bsub_queue)
    bsub_cores = bsub_cfg.get("cores", args.bsub_cores)
    bsub_memory = bsub_cfg.get("memory", args.bsub_memory)
    bsub_time = bsub_cfg.get("time", args.bsub_time)
    bsub_preamble = bsub_cfg.get("preamble", args.bsub_preamble)

    config_points, grid_keys = _expand_grid(grid)
    config_chunks = _chunk_items(config_points, configs_per_job)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    batch_folder = batch_dir / f"baselines_grid_{timestamp}"

    n_jobs = len(config_chunks) * len(seeds)
    print(
        f"Grid: {len(config_points)} config(s) -> {len(config_chunks)} chunk(s) "
        f"x {len(seeds)} seed(s) = {n_jobs} job(s)"
    )
    print(f"Batch folder: {batch_folder}")
    print(f"Grid keys: {grid_keys}")
    print(f"Configs per job: {configs_per_job}")

    if args.dry_run:
        for chunk_idx, chunk in enumerate(config_chunks, start=1):
            for seed in seeds:
                label = f"chunk_{chunk_idx:04d}/seed_{seed}"
                print(f"  [dry-run] {label} ({len(chunk)} config(s))")
                for cfg in chunk:
                    cfg_label = _config_label({k: cfg.get(k) for k in grid_keys})
                    print(f"             - {cfg_label}")
        print(f"\nDry run -- {n_jobs} job(s) would be submitted.")
        return 0

    batch_folder.mkdir(parents=True, exist_ok=True)
    with open(batch_folder / "batch_config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "grid_config_path": str(grid_path),
                "launcher_script_path": str(SCRIPT_PATH),
                "common": common,
                "grid": grid,
                "seeds": seeds,
                "configs_per_job": configs_per_job,
                "bsub": {
                    "queue": bsub_queue,
                    "cores": bsub_cores,
                    "memory": bsub_memory,
                    "time": bsub_time,
                },
                "n_jobs": n_jobs,
                "created_at": datetime.now().isoformat(),
            },
            f,
            indent=2,
            default=str,
        )

    submitted = 0
    submitted_commands: list[str] = []
    submitted_records: list[dict[str, Any]] = []

    for chunk_idx, chunk in enumerate(config_chunks, start=1):
        chunk_label = f"chunk_{chunk_idx:04d}"
        chunk_dir = batch_folder / chunk_label
        chunk_dir.mkdir(parents=True, exist_ok=True)

        for seed in seeds:
            if args.local:
                print(f"\n--- {chunk_label} / seed {seed} ---")
                for cfg in chunk:
                    merged = {**common, **cfg}
                    cfg_label = _config_label({k: cfg.get(k) for k in grid_keys})
                    trial_output = chunk_dir / cfg_label / f"seed_{seed}"
                    print(f"  Running {cfg_label}")
                    run_baseline_experiment(
                        dataset=str(merged["dataset"]),
                        baseline_name=str(merged["baseline"]),
                        baseline_kwargs=_parse_kwargs_json(
                            merged.get("baseline_kwargs"), "baseline_kwargs"
                        ),
                        seed=int(seed),
                        n_prior_edges=int(merged.get("n_prior_edges", 0)),
                        oracle_error_rate=float(merged.get("oracle_error_rate", 0.0)),
                        expert_kwargs=_parse_kwargs_json(
                            merged.get("expert_kwargs"), "expert_kwargs"
                        ),
                        output_dir=trial_output,
                        synthetic_config=merged.get("synthetic_config"),
                        num_samples=merged.get("num_samples"),
                        standardize=bool(merged.get("standardize", False)),
                        standardize_mode=merged.get("standardize_mode"),
                    )
            else:
                worker_cmds: list[str] = []
                for cfg in chunk:
                    cfg_label = _config_label({k: cfg.get(k) for k in grid_keys})
                    trial_output = chunk_dir / cfg_label / f"seed_{seed}"
                    argv = _worker_argv(
                        cfg, seed=seed, common=common, output_dir=trial_output
                    )
                    worker_cmd = _shell_join(argv)
                    worker_cmds.append(worker_cmd)
                    submitted_commands.append(worker_cmd)
                    submitted_records.append(
                        {
                            "kind": "worker",
                            "chunk": chunk_label,
                            "seed": seed,
                            "config_label": cfg_label,
                            "argv": argv,
                            "shell": worker_cmd,
                        }
                    )

                job_name = (
                    f"baseline_{common.get('dataset', 'dataset')}_{chunk_label}_s{seed}"[:200]
                )
                job_script_path = chunk_dir / f"{job_name}.sh"
                _write_job_script(
                    job_script_path,
                    REPO_ROOT,
                    worker_cmds,
                    preamble=bsub_preamble,
                )
                cluster_parts = [
                    "bsub",
                    "-q", str(bsub_queue),
                    "-J", job_name,
                    "-n", str(bsub_cores),
                    "-M", str(bsub_memory),
                    "-W", str(bsub_time),
                    "bash", str(job_script_path),
                ]
                cluster_cmd = _shell_join(cluster_parts)
                submitted_commands.append(cluster_cmd)
                submitted_records.append(
                    {
                        "kind": "cluster",
                        "chunk": chunk_label,
                        "seed": seed,
                        "job_name": job_name,
                        "script_path": str(job_script_path),
                        "argv": cluster_parts,
                        "shell": cluster_cmd,
                    }
                )
                print(f"  Submitting: {job_name}")
                subprocess.Popen(cluster_parts)

            submitted += 1

    if submitted_commands:
        with open(batch_folder / "submitted_commands.sh", "w", encoding="utf-8") as f:
            f.write("\n".join(submitted_commands) + "\n")
    if submitted_records:
        with open(batch_folder / "submitted_commands.jsonl", "w", encoding="utf-8") as f:
            for rec in submitted_records:
                f.write(json.dumps(rec, default=str) + "\n")

    print(f"\n{'Ran' if args.local else 'Submitted'} {submitted} job(s) -> {batch_folder}")
    return 0


# ---------------------------------------------------------------------------
# Legacy in-process loop
# ---------------------------------------------------------------------------
def run_inprocess(args: argparse.Namespace) -> int:
    seeds = _resolve_seed_list(args.seeds)
    baselines = args.baselines or [args.baseline]
    if not baselines or baselines == [None]:
        raise SystemExit("Specify at least one baseline via --baselines or --baseline.")

    n_prior_grid = args.n_prior_edges_grid or [int(args.n_prior_edges or 0)]
    err_grid = args.oracle_error_rate_grid or [float(args.oracle_error_rate or 0.0)]

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    batch_folder = Path(args.batch_dir) / f"baselines_{args.dataset}_{timestamp}"
    batch_folder.mkdir(parents=True, exist_ok=True)

    baseline_kwargs = _parse_kwargs_json(args.baseline_kwargs, "--baseline-kwargs")
    expert_kwargs = _parse_kwargs_json(args.expert_kwargs, "--expert-kwargs")

    print(f"In-process batch: {batch_folder}")
    print(f"  baselines        = {baselines}")
    print(f"  seeds            = {seeds}")
    print(f"  n_prior_edges    = {n_prior_grid}")
    print(f"  oracle_error_rate= {err_grid}")

    if args.dry_run:
        n = len(baselines) * len(seeds) * len(n_prior_grid) * len(err_grid)
        print(f"\nDry run -- {n} run(s) would be executed.")
        return 0

    for baseline_name in baselines:
        for n_prior in n_prior_grid:
            for err in err_grid:
                cfg_label = _config_label(
                    {
                        "baseline": baseline_name,
                        "n_prior_edges": n_prior,
                        "oracle_error_rate": err,
                    }
                )
                for seed in seeds:
                    output_dir = batch_folder / cfg_label / f"seed_{seed}"
                    print(f"\n--- {cfg_label} / seed {seed} ---")
                    try:
                        run_baseline_experiment(
                            dataset=args.dataset,
                            baseline_name=baseline_name,
                            baseline_kwargs=baseline_kwargs,
                            seed=int(seed),
                            n_prior_edges=int(n_prior),
                            oracle_error_rate=float(err),
                            expert_kwargs=expert_kwargs,
                            output_dir=output_dir,
                            synthetic_config=args.synthetic_config,
                            num_samples=args.num_samples,
                            standardize=bool(args.standardize),
                            standardize_mode=args.standardize_mode,
                        )
                    except Exception as exc:  # noqa: BLE001
                        print(f"  Run failed: {exc}")

    print(f"\nAll runs saved to {batch_folder}")
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Batch runner for baseline causal-discovery experiments.",
    )

    mode = parser.add_argument_group("operating mode")
    mode.add_argument("--single-run", dest="single_run", action="store_true")
    mode.add_argument("--output-dir", dest="output_dir", default=None)
    mode.add_argument("--grid-config", dest="grid_config", default=None)
    mode.add_argument("--local", action="store_true")

    exp = parser.add_argument_group("experiment")
    exp.add_argument("--dataset", default=None)
    exp.add_argument(
        "--baseline",
        default=None,
        choices=BaselineRegistry.list_baselines(),
    )
    exp.add_argument(
        "--baselines",
        nargs="+",
        default=None,
        choices=BaselineRegistry.list_baselines(),
        help="In-process mode: run multiple baselines.",
    )
    exp.add_argument("--baseline-kwargs", dest="baseline_kwargs", default=None)
    exp.add_argument("--seed", type=int, default=None)
    exp.add_argument("--seeds", type=int, nargs="+", default=None)

    prior = parser.add_argument_group("prior knowledge")
    prior.add_argument("--n-prior-edges", dest="n_prior_edges", type=int, default=0)
    prior.add_argument(
        "--n-prior-edges-grid",
        dest="n_prior_edges_grid",
        type=int,
        nargs="+",
        default=None,
        help="In-process mode: sweep over these prior-edge counts.",
    )
    prior.add_argument(
        "--oracle-error-rate", dest="oracle_error_rate", type=float, default=0.0
    )
    prior.add_argument(
        "--oracle-error-rate-grid",
        dest="oracle_error_rate_grid",
        type=float,
        nargs="+",
        default=None,
    )
    prior.add_argument("--expert-kwargs", dest="expert_kwargs", default=None)

    data = parser.add_argument_group("data")
    data.add_argument("--synthetic-config", dest="synthetic_config", default=None)
    data.add_argument("--num-samples", dest="num_samples", type=int, default=None)
    data.add_argument("--standardize", action="store_true")
    data.add_argument(
        "--standardize-mode",
        dest="standardize_mode",
        choices=["none", "center", "standardize"],
        default=None,
    )

    batch = parser.add_argument_group("batch / cluster")
    batch.add_argument(
        "--batch-dir",
        dest="batch_dir",
        default="batch_results_baselines",
    )
    batch.add_argument("--bsub-queue", dest="bsub_queue", default="batch_cpu")
    batch.add_argument("--bsub-cores", dest="bsub_cores", type=int, default=2)
    batch.add_argument("--bsub-memory", dest="bsub_memory", type=int, default=40000)
    batch.add_argument("--bsub-time", dest="bsub_time", default="12:00")
    batch.add_argument("--bsub-preamble", dest="bsub_preamble", default=None)

    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.grid_config:
        return run_grid(args)
    if args.single_run:
        return run_single(args)

    if args.dataset is None:
        parser.error("--dataset is required for in-process mode.")
    return run_inprocess(args)


if __name__ == "__main__":
    raise SystemExit(main())
