"""Batch runner for explanatory causal discovery experiments.

Three operating modes
---------------------
1. **Legacy in-process** (default):
   Runs seeds sequentially in one process.  Same behaviour as before.
   ::

       python scripts/run_batch_experiments.py --dataset ASIA --seeds 1 2 3

2. **Single-run worker** (``--single-run``):
   Executes exactly one (seed, config) experiment and saves results to
   ``--output-dir``.  Intended to be called by cluster jobs.
   ::

       python scripts/run_batch_experiments.py --single-run \\
           --output-dir batch_results/grid_.../cfg_label/seed_1 \\
           --seed 1 --dataset ER2_linear_20 ...

3. **Grid launcher** (``--grid-config grid.json``):
   Reads an experiment-grid JSON, takes the Cartesian product of the
   ``grid`` parameters, and submits each (config x seed) combination as a
   separate ``bsub`` job on the cluster.  Use ``--local`` to run
   sequentially in-process instead.
   ::

       python scripts/run_batch_experiments.py \\
           --grid-config configs/grid_example.json --dry-run

Grid JSON schema
~~~~~~~~~~~~~~~~
.. code-block:: json

   {
     "batch_dir": "batch_results",
     "bsub": {"queue": "batch_cpu", "cores": 2, "memory": 40000, "time": "36:00"},
     "common": {"n_rounds": 20, "k": 5, "seeds": [1, 2, 3]},
ACTIVITY_MODE_CHOICES = ["legacy", "family_conflict_aware", "cumulative_acceptance"]


     "grid": {"dataset": ["ER2_linear_20", "ER3_linear_20"]}
   }

``common`` provides defaults; ``grid`` maps parameter names to lists of
values (Cartesian product).  ``seeds`` is expanded per-job.  Keys use
underscores (matching argparse dest names).
"""
from __future__ import annotations

import argparse
import ast
import itertools
import json
import random
import shlex
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = Path(__file__).resolve()
DEFAULT_SEED = 41
FEEDBACK_MODE_CHOICES = (
    "binary",
    "binary_edge",
    "ig",
    "both",
    "cluster",
    "cluster+binary",
    "path",
    "path+binary",
)
ACTIVATION_MODE_CHOICES = (
    "legacy",
    "family_conflict_aware",
    "cumulative_acceptance",
)


def _resolve_standardize_mode(
    no_standardize: bool,
    standardize_mode: str | None,
) -> str:
    if standardize_mode is None:
        return "none" if no_standardize else "standardize"

    resolved = standardize_mode.strip().lower()
    if resolved not in {"none", "center", "standardize"}:
        raise ValueError(
            "standardize_mode must be one of {'none', 'center', 'standardize'}"
        )
    return resolved

# Map (argparse dest) -> (create_learner kwarg name) for every learner-side
# knob exposed via dedicated CLI flags. Anything that is None on the parsed
# Namespace is skipped so the learner factory's own defaults remain intact.
LEARNER_KWARG_FORWARDING: Dict[str, str] = {
    # Feedback-time learner knobs (legacy)
    "feedback_lr": "feedback_lr",
    "lambda1_feedback": "lambda1_feedback",
    # NOTEARS warm-start / shape / main-iter
    "notears_warmstart_iter": "warmstart_iter",
    "notears_warmstart_lr": "warmstart_lr",
    "notears_warmstart_lambda1": "warmstart_lambda1",
    "notears_gamma": "gamma",
    "notears_use_cosine_weighting": "use_cosine_weighting",
    "notears_main_iter_data_only": "main_iter_data_only",
    "notears_main_iter_feedback": "main_iter_feedback",
    "notears_eps_loss": "eps_loss",
    # NOTEARS LOGLL continuation
    "notears_logll_continuation_enabled": "logll_continuation_enabled",
    "notears_logll_continuation_shrink": "logll_continuation_shrink",
    "notears_logll_continuation_max_steps": "logll_continuation_max_steps",
    "notears_logll_continuation_min_lambda1": "logll_continuation_min_lambda1",
    "notears_logll_continuation_min_gamma": "logll_continuation_min_gamma",
    # DAGMA_NLL stage / continuation
    "dagma_t_data_only": "T_data_only",
    "dagma_t_feedback": "T_feedback",
    "dagma_s": "s",
    "dagma_s_feedback": "s_feedback",
    "dagma_mu_init": "mu_init",
    "dagma_mu_factor": "mu_factor",
    "dagma_warm_iter": "warm_iter",
    "dagma_max_iter": "max_iter",
    "dagma_warm_iter_feedback": "warm_iter_feedback",
    "dagma_max_iter_feedback": "max_iter_feedback",
    "dagma_checkpoint": "checkpoint",
    "dagma_beta_1": "beta_1",
    "dagma_beta_2": "beta_2",
    # Feedback-ALM dynamics
    "feedback_alm_init_rho": "feedback_alm_init_rho",
    "feedback_alm_rho_scale": "feedback_alm_rho_scale",
    "feedback_alm_rho_max": "feedback_alm_rho_max",
    "feedback_alm_warmup": "feedback_alm_warmup",
    "feedback_alm_reject_patience": "feedback_alm_reject_patience",
    "feedback_alm_min_improvement": "feedback_alm_min_improvement",
    "feedback_alm_residual_tol": "feedback_alm_residual_tol",
    "feedback_alm_dual_cap": "feedback_alm_dual_cap",
}

# Boolean Namespace dests that have BOTH ``--flag`` and ``--no-flag`` forms
# (default None). For these the ``False`` value must be forwarded explicitly
# so subprocess invocations preserve the user's intent.
TRISTATE_BOOL_DESTS = {
    "path_forbid_direct_edge",
    "notears_use_cosine_weighting",
    "notears_logll_continuation_enabled",
}


def _prepare_sys_path():
    """Ensure the repository ``src/`` directory is importable."""
    src_dir = REPO_ROOT / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))


def _set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except Exception:
        pass


def _resolve_learner_kwargs(args: argparse.Namespace) -> dict:
    learner_kwargs: dict = {}
    if args.learner_variant:
        learner_kwargs["variant"] = args.learner_variant
    learner_kwargs["verbose"] = args.verbose
    if args.learner_kwargs:
        try:
            raw_kwargs = args.learner_kwargs
            if isinstance(raw_kwargs, dict):
                user_kwargs = raw_kwargs
            else:
                try:
                    user_kwargs = json.loads(raw_kwargs)
                except Exception:
                    user_kwargs = ast.literal_eval(raw_kwargs)
            if isinstance(user_kwargs, dict):
                learner_kwargs.update(user_kwargs)
            else:
                raise ValueError("--learner-kwargs must decode to a dict")
        except Exception:
            print("  Warning: failed to parse --learner-kwargs JSON; ignoring")

    # Dedicated CLI flags override anything the JSON blob put in. Any flag
    # left at its default (None) is omitted entirely so the learner factory
    # keeps its own default.
    for cli_dest, ctor_name in LEARNER_KWARG_FORWARDING.items():
        value = getattr(args, cli_dest, None)
        if value is not None:
            learner_kwargs[ctor_name] = value
    return learner_kwargs


def _resolve_single_seed(seeds: List[int] | None) -> int:
    """Return the canonical seed for single-run mode.

    Accepts duplicate repeated values defensively, but rejects genuinely
    different seeds because ``--single-run`` is defined to execute exactly
    one seeded run.
    """
    if not seeds:
        return DEFAULT_SEED

    unique_seeds = list(dict.fromkeys(int(seed) for seed in seeds))
    if len(unique_seeds) != 1:
        raise ValueError(
            "--single-run expects exactly one worker seed via --seed or a single-value --seeds"
        )
    return unique_seeds[0]


def _resolve_worker_seed(args: argparse.Namespace) -> int:
    """Resolve the seed for worker execution.

    ``--seed`` is the canonical worker-only form. ``--seeds`` is retained for
    backward compatibility with older invocations.
    """
    singular_seed = getattr(args, "seed", None)
    plural_seeds = getattr(args, "seeds", None)

    if singular_seed is not None and plural_seeds:
        canonical_plural = _resolve_single_seed(plural_seeds)
        if int(singular_seed) != canonical_plural:
            raise ValueError(
                "--seed and --seeds disagree; supply only one seed value for --single-run"
            )

    if singular_seed is not None:
        return int(singular_seed)

    return _resolve_single_seed(plural_seeds)


def _resolve_seed_list(seeds: List[int] | None) -> List[int]:
    """Return a non-empty seed list, defaulting to the repository fallback seed."""
    if not seeds:
        return [DEFAULT_SEED]
    return [int(seed) for seed in seeds]


# ---------------------------------------------------------------------------
# Single-run logic
# ---------------------------------------------------------------------------
def run_single(seed: int, output_dir: Path, args: argparse.Namespace) -> None:
    """Run one experiment with *seed* and save results into *output_dir*."""
    _prepare_sys_path()

    from causal_explanatory_learning import explanatory_causal_discovery
    from data.load_data import load_data
    from utils.graph import ground_truth_to_adjacency
    from expert import Expert, ConfigurableExpert
    from factories.LearnerFactory import create_learner

    if (
        args.expert_type == "oracle"
        and args.dataset == "neuropathic_pain"
        and args.feedback_mode in ("ig", "both")
    ):
        raise ValueError(
            "Dataset 'neuropathic_pain' is configured for static loading without "
            "ground-truth weights. Use feedback_mode 'binary', 'cluster', "
            "or 'cluster+binary'."
        )

    _set_seeds(seed)

    # -- Load data ---------------------------------------------------------
    synthetic_config = None
    if args.synthetic_config:
        synthetic_config = json.loads(args.synthetic_config)

    data, ground_truth_dict = load_data(
        args.dataset,
        synthetic_config=synthetic_config,
        num_samples=args.num_samples,
        seed=seed,
        standardize=not args.no_standardize,
        standardize_mode=args.standardize_mode,
    )
    effective_standardize_mode = _resolve_standardize_mode(
        no_standardize=args.no_standardize,
        standardize_mode=args.standardize_mode,
    )
    print(f"  data_preprocess = {effective_standardize_mode}")
    columns = list(data.columns)
    gt_adj = ground_truth_to_adjacency(ground_truth_dict, columns)

    # -- Build learner -----------------------------------------------------
    learner_kwargs = _resolve_learner_kwargs(args)
    learner = create_learner(name=args.learner_name, **learner_kwargs)

    # -- Build expert ------------------------------------------------------
    if args.expert_type == "oracle":
        # Resolve tri-state path_forbid_direct_edge
        path_forbid = getattr(args, "path_forbid_direct_edge", None)

        expert = Expert(
            ground_truth=gt_adj,
            error_rate=args.oracle_error_rate,
            penalty_coeff=args.penalty_coeff,
            debug=False,
            column_names=columns,
            max_path_length=args.max_path_length,
            min_path_length=args.min_path_length,
            allow_no_causal_effect=not args.no_no_causal_effect,
            feedback_mode=args.feedback_mode,
            ground_truth_weights=ground_truth_dict.get("weight_matrix"),
            max_mediators=args.max_mediators,
            positive_tau=args.positive_tau,
            positive_alpha=args.positive_alpha,
            no_effect_tau=args.no_effect_tau,
            no_effect_alpha=args.no_effect_alpha,
            path_tau=args.path_tau,
            path_min_segment_length=args.path_min_segment_length,
            path_max_segment_length=args.path_max_segment_length,
            path_forbid_direct_edge=path_forbid,
            path_direct_edge_beta=args.path_direct_edge_beta,
        )
    else:
        if not args.feedback_plan:
            raise ValueError(
                "--feedback-plan is required when --expert-type configurable"
            )
        feedback_path = Path(args.feedback_plan)
        if not feedback_path.is_absolute():
            feedback_path = Path.cwd() / feedback_path
        if not feedback_path.exists():
            raise FileNotFoundError(
                f"Feedback plan file not found: {feedback_path}"
            )
        with open(feedback_path, "r") as fp:
            feedback_plan = json.load(fp)
        if not isinstance(feedback_plan, list):
            raise ValueError("Feedback plan JSON must be a list of feedback items.")
        expert = ConfigurableExpert(
            feedback_plan=feedback_plan,
            loop=args.feedback_plan_loop,
            debug=False,
            column_names=columns,
            penalty_coeff=args.penalty_coeff,
        )

    # -- Run experiment ----------------------------------------------------
    start = time.time()
    result = explanatory_causal_discovery(
        data,
        learner,
        expert,
        ground_truth=gt_adj,
        dataset_name=args.dataset,
        n_rounds=args.n_rounds,
        k=args.k,
        active_penalty_window=args.active_penalty_window,
        filter_satisfied_penalties=args.filter_satisfied_penalties,
        activation_mode=args.activation_mode,
        normalize_penalties=args.normalize_penalties,
    )
    end = time.time()
    runtime = end - start

    # -- Save results ------------------------------------------------------
    trial_dir = output_dir / f"seed_{seed}"
    trial_dir.mkdir(parents=True, exist_ok=True)

    with open(trial_dir / "results.json", "w") as f:
        json.dump(result.to_dict(), f, indent=2)

    if result.ground_truth_adj is not None:
        np.save(trial_dir / "ground_truth.npy", result.ground_truth_adj)
    if result.final_graph is not None:
        np.save(trial_dir / "final_graph.npy", result.final_graph)

    for r in result.rounds:
        if r.graph is not None:
            label = "data_only" if r.round == 0 else f"round_{r.round}"
            np.save(trial_dir / f"graph_{label}.npy", r.graph)

    graphs_dir = trial_dir / "graphs"
    result.save_graph_plots(graphs_dir, column_names=columns)
    result.save_csv(trial_dir / "results.csv")

    run_meta = _build_run_meta(
        seed,
        args,
        learner_kwargs,
        start,
        end,
        runtime,
        effective_standardize_mode,
    )
    with open(trial_dir / "run_config.json", "w") as f:
        json.dump(run_meta, f, indent=2)

    print(f"  Saved trial (seed={seed}) to {trial_dir}")


def _build_run_meta(
    seed: int,
    args: argparse.Namespace,
    learner_kwargs: dict,
    start: float,
    end: float,
    runtime: float,
    effective_standardize_mode: str,
) -> dict:
    """Assemble the per-run metadata dict.

    The full set of resolved learner kwargs is captured under
    ``learner_kwargs`` so any combination of dedicated CLI flag, JSON blob,
    and learner default is reproducible from this single record.
    """
    return {
        "seed": seed,
        "dataset": args.dataset,
        "n_rounds": args.n_rounds,
        "k": args.k,
        "normalize_penalties": args.normalize_penalties,
        "active_penalty_window": args.active_penalty_window,
        "filter_satisfied_penalties": args.filter_satisfied_penalties,
        "learner_name": args.learner_name,
        "learner_kwargs": learner_kwargs,
        "learner_variant": args.learner_variant,
        "penalty_coeff": args.penalty_coeff,
        "oracle_error_rate": args.oracle_error_rate,
        "positive_tau": args.positive_tau,
        "positive_alpha": args.positive_alpha,
        "no_effect_tau": args.no_effect_tau,
        "no_effect_alpha": args.no_effect_alpha,
        "max_path_length": args.max_path_length,
        "min_path_length": args.min_path_length,
        "standardize": not args.no_standardize,
        "standardize_mode": args.standardize_mode,
        "effective_standardize_mode": effective_standardize_mode,
        "allow_no_causal_effect": not args.no_no_causal_effect,
        "feedback_mode": args.feedback_mode,
        "activation_mode": args.activation_mode,
        "synthetic_config": args.synthetic_config,
        "num_samples": args.num_samples,
        "max_mediators": args.max_mediators,
        "path_tau": args.path_tau,
        "path_min_segment_length": args.path_min_segment_length,
        "path_max_segment_length": args.path_max_segment_length,
        "path_forbid_direct_edge": getattr(args, "path_forbid_direct_edge", None),
        "path_direct_edge_beta": args.path_direct_edge_beta,
        "start_time": datetime.fromtimestamp(start).isoformat(),
        "end_time": datetime.fromtimestamp(end).isoformat(),
        "runtime_seconds": runtime,
        "python_executable": sys.executable,
    }


# ---------------------------------------------------------------------------
# Grid launcher helpers
# ---------------------------------------------------------------------------
def _config_label(varying_params: Dict[str, Any]) -> str:
    """Build a short folder name from the varying grid parameters."""
    parts = []
    for key, val in sorted(varying_params.items()):
        short_val = "null" if val is None else str(val)
        # Truncate long values
        if len(short_val) > 30:
            short_val = short_val[:27] + "..."
        parts.append(f"{key}={short_val}")
    return "__".join(parts) if parts else "default"


def _args_to_cli_tokens(ns: argparse.Namespace, skip: set[str] | None = None) -> List[str]:
    """Convert a Namespace back to CLI tokens for subprocess invocation.

    Tri-state booleans (entries in ``TRISTATE_BOOL_DESTS``) emit the
    ``--no-flag`` form when ``False``; one-sided ``store_true`` flags simply
    omit the token at their default-False state.
    """
    skip = skip or set()
    tokens: List[str] = []
    for key, val in sorted(vars(ns).items()):
        if key in skip or val is None:
            continue
        cli_flag = "--" + key.replace("_", "-")
        if isinstance(val, bool):
            if val:
                tokens.append(cli_flag)
            elif key in TRISTATE_BOOL_DESTS:
                tokens.append("--no-" + key.replace("_", "-"))
            # else: store_true flag at default-False, nothing to forward
        elif isinstance(val, dict):
            tokens.extend([cli_flag, json.dumps(val)])
        elif isinstance(val, list):
            tokens.append(cli_flag)
            tokens.extend(str(v) for v in val)
        else:
            tokens.extend([cli_flag, str(val)])
    return tokens


def _shell_join(parts: List[str]) -> str:
    """Quote shell command parts into a single safe command string."""
    return " ".join(shlex.quote(part) for part in parts)


def _write_job_script(
    script_path: Path,
    repo_root: Path,
    worker_cmds: List[str],
    preamble: str | None = None,
) -> None:
    """Write a cluster job script that runs one or more worker commands safely."""
    script_lines = [
        "#!/usr/bin/env bash",
        # Delay nounset until after shell init to avoid breaking cluster bashrc files.
        "set -eo pipefail",
        f"cd {_shell_join([str(repo_root)])}",
    ]
    if preamble:
        script_lines.append(preamble)
    script_lines.append("set -u")
    script_lines.extend(worker_cmds)
    script_path.write_text("\n".join(script_lines) + "\n", encoding="utf-8", newline="\n")


def _expand_grid(grid_cfg: Dict) -> tuple[List[Dict[str, Any]], List[str]]:
    """Return (list-of-config-dicts, list-of-grid-param-names) from ``grid``."""
    if not grid_cfg:
        return [{}], []
    keys = sorted(grid_cfg.keys())
    value_lists = [grid_cfg[k] for k in keys]
    configs = [dict(zip(keys, combo)) for combo in itertools.product(*value_lists)]
    return configs, keys


def _chunk_items(items: List[Dict[str, Any]], chunk_size: int) -> List[List[Dict[str, Any]]]:
    if chunk_size <= 0:
        raise ValueError(f"configs_per_job must be positive, got {chunk_size}.")
    return [items[idx:idx + chunk_size] for idx in range(0, len(items), chunk_size)]


def run_grid(args: argparse.Namespace) -> int:
    """Parse a grid JSON, create batch folder, and launch jobs."""
    grid_path = Path(args.grid_config)
    if not grid_path.is_absolute():
        grid_path = Path.cwd() / grid_path
    with open(grid_path, "r") as f:
        grid_json = json.load(f)

    common: Dict[str, Any] = grid_json.get("common", {})
    grid: Dict[str, list] = grid_json.get("grid", {})
    bsub_cfg: Dict[str, Any] = grid_json.get("bsub", {})
    batch_dir = Path(grid_json.get("batch_dir", args.batch_dir))
    configs_per_job = int(grid_json.get("configs_per_job", 1))

    # Seeds come from common or grid; always expanded per-job
    seeds = common.pop("seeds", None) or grid.pop("seeds", None)
    if seeds is None:
        seeds = args.seeds
    if not isinstance(seeds, list) and seeds is not None:
        seeds = list(seeds)
    seeds = _resolve_seed_list(seeds)

    # bsub resource defaults (overridable in JSON or CLI)
    bsub_queue = bsub_cfg.get("queue", args.bsub_queue)
    bsub_cores = bsub_cfg.get("cores", args.bsub_cores)
    bsub_memory = bsub_cfg.get("memory", args.bsub_memory)
    bsub_time = bsub_cfg.get("time", args.bsub_time)
    bsub_preamble = bsub_cfg.get("preamble", args.bsub_preamble)

    config_points, grid_keys = _expand_grid(grid)
    config_chunks = _chunk_items(config_points, configs_per_job)

    # Create batch folder
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    batch_folder = batch_dir / f"grid_{timestamp}"

    n_jobs = len(config_chunks) * len(seeds)
    print(
        f"Grid: {len(config_points)} config(s) grouped into {len(config_chunks)} chunk(s) "
        f"x {len(seeds)} seed(s) = {n_jobs} job(s)"
    )
    print(f"Batch folder: {batch_folder}")
    print(f"Grid keys: {grid_keys}")
    print(f"Configs per job: {configs_per_job}")

    if args.dry_run:
        for chunk_idx, cfg_chunk in enumerate(config_chunks, start=1):
            label = f"chunk_{chunk_idx:04d}"
            for seed in seeds:
                print(f"  [dry-run] {label} ({len(cfg_chunk)} config(s)) / seed_{seed}")
                for cfg in cfg_chunk:
                    cfg_label = _config_label({k: cfg.get(k) for k in grid_keys})
                    print(f"             - {cfg_label}")
        print(f"\nDry run -- {n_jobs} job(s) would be submitted.")
        return 0

    batch_folder.mkdir(parents=True, exist_ok=True)
    batch_meta = {
        "grid_config_path": str(grid_path),
        "launcher_script_path": str(SCRIPT_PATH),
        "common": common,
        "grid": grid,
        "seeds": seeds,
        "configs_per_job": configs_per_job,
        "bsub": {"queue": bsub_queue, "cores": bsub_cores,
                 "memory": bsub_memory, "time": bsub_time},
        "n_jobs": n_jobs,
        "created_at": datetime.now().isoformat(),
    }
    with open(batch_folder / "batch_config.json", "w") as f:
        json.dump(batch_meta, f, indent=2)

    # Build default Namespace from common params (applied as base for each config point)
    base_ns = argparse.Namespace(**vars(args))
    for key, val in common.items():
        setattr(base_ns, key, val)

    submitted = 0
    submitted_commands: List[str] = []
    submitted_command_records: List[Dict[str, Any]] = []
    for chunk_idx, cfg_chunk in enumerate(config_chunks, start=1):
        chunk_label = f"chunk_{chunk_idx:04d}"
        chunk_dir = batch_folder / chunk_label

        for seed in seeds:
            chunk_dir.mkdir(parents=True, exist_ok=True)

            if args.local:
                print(f"\n--- {chunk_label} / seed {seed} ---")
                for cfg in cfg_chunk:
                    cfg_label = _config_label({k: cfg.get(k) for k in grid_keys})
                    print(f"  Running {cfg_label}")
                    run_ns = argparse.Namespace(**vars(base_ns))
                    for key, val in cfg.items():
                        setattr(run_ns, key, val)
                    run_ns.seed = seed
                    run_ns.seeds = [seed]
                    run_single(seed, chunk_dir / cfg_label, run_ns)
            else:
                job_name = f"cel_{getattr(base_ns, 'dataset', 'dataset')}_{chunk_label}_s{seed}"[:200]
                worker_cmds: List[str] = []
                for cfg in cfg_chunk:
                    run_ns = argparse.Namespace(**vars(base_ns))
                    for key, val in cfg.items():
                        setattr(run_ns, key, val)
                    run_ns.seed = seed
                    run_ns.seeds = None
                    cfg_label = _config_label({k: cfg.get(k) for k in grid_keys})
                    trial_output = chunk_dir / cfg_label
                    skip_keys = {
                        "grid_config", "local", "dry_run", "single_run", "output_dir",
                        "bsub_queue", "bsub_cores", "bsub_memory", "bsub_time",
                        "bsub_preamble",
                    }
                    cli_tokens = _args_to_cli_tokens(run_ns, skip=skip_keys)
                    python_parts = [
                        sys.executable,
                        str(SCRIPT_PATH),
                        "--single-run",
                        "--output-dir",
                        str(trial_output),
                        *cli_tokens,
                    ]
                    worker_cmd = _shell_join(python_parts)
                    submitted_commands.append(worker_cmd)
                    submitted_command_records.append({
                        "kind": "worker",
                        "chunk": chunk_label,
                        "seed": seed,
                        "config_label": cfg_label,
                        "argv": python_parts,
                        "shell": worker_cmd,
                    })
                    worker_cmds.append(worker_cmd)

                job_script_path = chunk_dir / f"{job_name}.sh"
                _write_job_script(
                    job_script_path,
                    REPO_ROOT,
                    worker_cmds,
                    preamble=bsub_preamble,
                )
                cluster_parts = [
                    "bsub",
                    "-q",
                    str(bsub_queue),
                    "-J",
                    job_name,
                    "-n",
                    str(bsub_cores),
                    "-M",
                    str(bsub_memory),
                    "-W",
                    str(bsub_time),
                    "bash",
                    str(job_script_path),
                ]
                cluster_cmd = _shell_join(cluster_parts)
                print(f"  Submitting: {job_name}")
                submitted_commands.append(cluster_cmd)
                submitted_command_records.append({
                    "kind": "cluster",
                    "chunk": chunk_label,
                    "seed": seed,
                    "job_name": job_name,
                    "script_path": str(job_script_path),
                    "argv": cluster_parts,
                    "shell": cluster_cmd,
                })
                subprocess.Popen(cluster_parts)

            submitted += 1

    if submitted_commands:
        with open(batch_folder / "submitted_commands.sh", "w", encoding="utf-8") as cmd_file:
            cmd_file.write("\n".join(submitted_commands) + "\n")
    if submitted_command_records:
        with open(batch_folder / "submitted_commands.jsonl", "w", encoding="utf-8") as cmd_file:
            for record in submitted_command_records:
                cmd_file.write(json.dumps(record) + "\n")

    print(f"\n{'Ran' if args.local else 'Submitted'} {submitted} job(s) -> {batch_folder}")
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a batch of seeded causal-discovery experiments.",
    )

    # -- Mode selection ----------------------------------------------------
    mode = parser.add_argument_group("operating mode")
    mode.add_argument(
        "--single-run", dest="single_run", action="store_true",
        help="Execute exactly one (seed, config) experiment and exit.",
    )
    mode.add_argument(
        "--output-dir", dest="output_dir", default=None,
        help="Output directory for --single-run mode.",
    )
    mode.add_argument(
        "--grid-config", dest="grid_config", default=None,
        help="Path to a grid JSON file.  Launches one bsub job per "
             "(config x seed) combination.",
    )
    mode.add_argument(
        "--local", action="store_true",
        help="With --grid-config: run jobs in-process instead of bsub.",
    )

    # -- Experiment parameters ---------------------------------------------
    exp = parser.add_argument_group("experiment")
    exp.add_argument("--dataset", default="ASIA")
    exp.add_argument(
        "--seed", type=int, default=None,
        help="Singular seed used by --single-run worker invocations.",
    )
    exp.add_argument("--seeds", type=int, nargs="+", default=None)
    exp.add_argument("--n-rounds", dest="n_rounds", type=int, default=2)
    exp.add_argument("--k", type=int, default=3)

    # -- Data parameters ---------------------------------------------------
    data = parser.add_argument_group("data")
    data.add_argument(
        "--synthetic-config", dest="synthetic_config", default=None,
        help="JSON string with custom SCM config (passed to load_data).",
    )
    data.add_argument(
        "--num-samples", dest="num_samples", type=int, default=None,
        help="Override the number of data samples.",
    )
    data.add_argument(
        "--no-standardize", dest="no_standardize", action="store_true",
        help="Disable per-column standardization (default: standardize).",
    )
    data.add_argument(
        "--standardize-mode",
        dest="standardize_mode",
        choices=["none", "center", "standardize"],
        default=None,
        help="Explicit preprocessing mode. Overrides --no-standardize when provided.",
    )

    # -- Learner: core -----------------------------------------------------
    lrn = parser.add_argument_group("learner: core")
    lrn.add_argument(
        "--learner-name", dest="learner_name", default="dagma",
        help="Learner identifier passed to LearnerFactory.create_learner.",
    )
    lrn.add_argument(
        "--learner-variant", dest="learner_variant", default="linear",
        help="Learner variant (e.g. linear/nonlinear for DAGMA).",
    )
    lrn.add_argument(
        "--learner-kwargs", dest="learner_kwargs", default=None,
        help="JSON string of extra kwargs for the learner constructor. "
             "Dedicated CLI flags below override matching keys.",
    )
    lrn.add_argument(
        "--feedback-lr", dest="feedback_lr", type=float, default=None,
        help="Learning rate used during feedback-constrained learner refits.",
    )
    lrn.add_argument(
        "--lambda1-feedback", dest="lambda1_feedback", type=float, default=None,
        help="Sparsity penalty used during feedback-constrained learner refits.",
    )
    lrn.add_argument("--normalize-penalties", dest="normalize_penalties",
                     action="store_true")
    lrn.add_argument(
        "--active-penalty-window", dest="active_penalty_window",
        type=int, default=None,
        help="Keep only the N most recent penalties per round (None = all).",
    )
    lrn.add_argument(
        "--filter-satisfied-penalties", dest="filter_satisfied_penalties",
        action="store_true",
        help="Remove penalties already satisfied before re-training.",
    )
    lrn.add_argument(
        "--activation-mode", dest="activation_mode", default="legacy",
        choices=ACTIVATION_MODE_CHOICES,
        help="Penalty activation policy used by explanatory_causal_discovery.",
    )

    # -- Learner: NOTEARS warm-start / shape / continuation ---------------
    nt = parser.add_argument_group("learner: notears")
    nt.add_argument("--notears-warmstart-iter", dest="notears_warmstart_iter",
                    type=int, default=None,
                    help="LS+L1 NOTEARS warm-start outer iterations before the NLL+MCP fit.")
    nt.add_argument("--notears-warmstart-lr", dest="notears_warmstart_lr",
                    type=float, default=None,
                    help="Learning rate used by the LS+L1 NOTEARS warm-start stage.")
    nt.add_argument("--notears-warmstart-lambda1", dest="notears_warmstart_lambda1",
                    type=float, default=None,
                    help="L1 sparsity weight used by the LS+L1 NOTEARS warm-start stage.")
    nt.add_argument("--notears-gamma", dest="notears_gamma",
                    type=float, default=None,
                    help="Shape parameter for the quasi-MCP sparsity penalty used by NOTEARS.")
    nt.add_argument("--notears-main-iter-data-only", dest="notears_main_iter_data_only",
                    type=int, default=None,
                    help="Legacy alias for the data-only main-iter budget.")
    nt.add_argument("--notears-main-iter-feedback", dest="notears_main_iter_feedback",
                    type=int, default=None,
                    help="Legacy alias for the feedback main-iter budget.")
    nt.add_argument("--notears-eps-loss", dest="notears_eps_loss",
                    type=float, default=None,
                    help="Early-stopping tolerance for NOTEARS outer-loop loss changes.")

    cw_grp = nt.add_mutually_exclusive_group()
    cw_grp.add_argument("--notears-use-cosine-weighting",
                        dest="notears_use_cosine_weighting",
                        action="store_true", default=None,
                        help="Enable cosine-based penalty coefficient rescaling.")
    cw_grp.add_argument("--no-notears-use-cosine-weighting",
                        dest="notears_use_cosine_weighting",
                        action="store_false",
                        help="Disable cosine-based penalty coefficient rescaling.")

    lc_grp = nt.add_mutually_exclusive_group()
    lc_grp.add_argument("--notears-logll-continuation-enabled",
                        dest="notears_logll_continuation_enabled",
                        action="store_true", default=None,
                        help="Enable repeated LOGLL solves with shrinking lambda1/gamma.")
    lc_grp.add_argument("--no-notears-logll-continuation-enabled",
                        dest="notears_logll_continuation_enabled",
                        action="store_false",
                        help="Disable LOGLL continuation after warm-start.")

    nt.add_argument("--notears-logll-continuation-shrink",
                    dest="notears_logll_continuation_shrink",
                    type=float, default=None,
                    help="Multiplicative shrink factor applied to lambda1/gamma each step.")
    nt.add_argument("--notears-logll-continuation-max-steps",
                    dest="notears_logll_continuation_max_steps",
                    type=int, default=None,
                    help="Maximum number of repeated main LOGLL solves after warm-start.")
    nt.add_argument("--notears-logll-continuation-min-lambda1",
                    dest="notears_logll_continuation_min_lambda1",
                    type=float, default=None,
                    help="Optional lower bound for the continuation schedule on lambda1.")
    nt.add_argument("--notears-logll-continuation-min-gamma",
                    dest="notears_logll_continuation_min_gamma",
                    type=float, default=None,
                    help="Optional lower bound for the continuation schedule on MCP gamma.")

    # -- Learner: DAGMA_NLL stage / continuation --------------------------
    dg = parser.add_argument_group("learner: dagma_nll")
    dg.add_argument("--dagma-t-data-only", dest="dagma_t_data_only",
                    type=int, default=None,
                    help="Number of DAGMA continuation stages for data-only NLL fitting.")
    dg.add_argument("--dagma-t-feedback", dest="dagma_t_feedback",
                    type=int, default=None,
                    help="Number of DAGMA continuation stages for feedback-constrained refits.")
    dg.add_argument("--dagma-s", dest="dagma_s",
                    type=float, nargs="+", default=None,
                    help="DAGMA M-matrix schedule (space-separated floats).")
    dg.add_argument("--dagma-s-feedback", dest="dagma_s_feedback",
                    type=float, nargs="+", default=None,
                    help="Optional feedback-specific DAGMA M-matrix schedule.")
    dg.add_argument("--dagma-mu-init", dest="dagma_mu_init",
                    type=float, default=None,
                    help="Initial DAGMA continuation weight.")
    dg.add_argument("--dagma-mu-factor", dest="dagma_mu_factor",
                    type=float, default=None,
                    help="Multiplicative decay applied to mu after each DAGMA stage.")
    dg.add_argument("--dagma-warm-iter", dest="dagma_warm_iter",
                    type=int, default=None,
                    help="Inner optimization budget for non-final DAGMA stages.")
    dg.add_argument("--dagma-max-iter", dest="dagma_max_iter",
                    type=int, default=None,
                    help="Inner optimization budget for the final DAGMA stage.")
    dg.add_argument("--dagma-warm-iter-feedback", dest="dagma_warm_iter_feedback",
                    type=int, default=None,
                    help="Optional feedback-specific warm-stage inner budget.")
    dg.add_argument("--dagma-max-iter-feedback", dest="dagma_max_iter_feedback",
                    type=int, default=None,
                    help="Optional feedback-specific final-stage inner budget.")
    dg.add_argument("--dagma-checkpoint", dest="dagma_checkpoint",
                    type=int, default=None,
                    help="Logging / convergence checkpoint interval.")
    dg.add_argument("--dagma-beta-1", dest="dagma_beta_1",
                    type=float, default=None,
                    help="Adam beta_1 for the DAGMA inner optimizer.")
    dg.add_argument("--dagma-beta-2", dest="dagma_beta_2",
                    type=float, default=None,
                    help="Adam beta_2 for the DAGMA inner optimizer.")

    # -- Learner: feedback ALM dynamics -----------------------------------
    alm = parser.add_argument_group("learner: feedback ALM")
    alm.add_argument("--feedback-alm-init-rho", dest="feedback_alm_init_rho",
                     type=float, default=None,
                     help="Initial feedback ALM penalty weight.")
    alm.add_argument("--feedback-alm-rho-scale", dest="feedback_alm_rho_scale",
                     type=float, default=None,
                     help="Multiplicative growth factor for feedback ALM rho.")
    alm.add_argument("--feedback-alm-rho-max", dest="feedback_alm_rho_max",
                     type=float, default=None,
                     help="Upper cap for feedback ALM rho escalation.")
    alm.add_argument("--feedback-alm-warmup", dest="feedback_alm_warmup",
                     type=int, default=None,
                     help="Outer iterations before ALM rejection is allowed.")
    alm.add_argument("--feedback-alm-reject-patience", dest="feedback_alm_reject_patience",
                     type=int, default=None,
                     help="Consecutive stagnation iterations before rejection.")
    alm.add_argument("--feedback-alm-min-improvement", dest="feedback_alm_min_improvement",
                     type=float, default=None,
                     help="Minimum relative residual improvement to avoid stagnation.")
    alm.add_argument("--feedback-alm-residual-tol", dest="feedback_alm_residual_tol",
                     type=float, default=None,
                     help="Residual threshold treated as satisfied in the ALM learner.")
    alm.add_argument("--feedback-alm-dual-cap", dest="feedback_alm_dual_cap",
                     type=float, default=None,
                     help="Dual threshold above which persistent infeasibility can trigger rejection.")

    # -- Expert parameters -------------------------------------------------
    exp_grp = parser.add_argument_group("expert")
    exp_grp.add_argument(
        "--expert-type", dest="expert_type", default="oracle",
        choices=["oracle", "configurable"],
    )
    exp_grp.add_argument(
        "--feedback-plan", dest="feedback_plan", default=None,
        help="Path to JSON feedback plan for configurable expert.",
    )
    exp_grp.add_argument(
        "--feedback-plan-loop", dest="feedback_plan_loop",
        action="store_true",
    )
    exp_grp.add_argument(
        "--feedback-mode", dest="feedback_mode", default="binary",
        choices=FEEDBACK_MODE_CHOICES,
    )
    exp_grp.add_argument(
        "--oracle-error-rate", dest="oracle_error_rate", type=float, default=0.0,
        help="Belief-graph mismatch rate used by the oracle expert.",
    )
    exp_grp.add_argument(
        "--penalty-coeff", dest="penalty_coeff", type=float, default=5.0,
    )
    exp_grp.add_argument(
        "--positive-tau", dest="positive_tau", type=float, default=0.5,
        help="Minimum total-effect magnitude required by positive binary feedback.",
    )
    exp_grp.add_argument(
        "--positive-alpha", dest="positive_alpha", type=float, default=10.0,
        help="Softplus sharpness for positive total-effect binary feedback.",
    )
    exp_grp.add_argument(
        "--no-effect-tau", dest="no_effect_tau", type=float, default=0.2,
        help="Maximum tolerated total-effect magnitude for negative binary feedback.",
    )
    exp_grp.add_argument(
        "--no-effect-alpha", dest="no_effect_alpha", type=float, default=20.0,
        help="Softplus sharpness for negative total-effect binary feedback.",
    )
    exp_grp.add_argument(
        "--max-path-length", dest="max_path_length", type=int, default=1,
    )
    exp_grp.add_argument(
        "--min-path-length", dest="min_path_length", type=int, default=None,
    )
    exp_grp.add_argument(
        "--no-no-causal-effect", dest="no_no_causal_effect",
        action="store_true",
        help="Disable NoCausalEffect feedback.",
    )

    # -- Path-mode expert parameters ---------------------------------------
    path_grp = parser.add_argument_group("path-mode expert")
    path_grp.add_argument(
        "--max-mediators", dest="max_mediators", type=int, default=2,
    )
    path_grp.add_argument(
        "--path-tau", dest="path_tau", type=float, default=0.1,
    )
    path_grp.add_argument(
        "--path-min-segment-length", dest="path_min_segment_length",
        type=int, default=1,
    )
    path_grp.add_argument(
        "--path-max-segment-length", dest="path_max_segment_length",
        type=int, default=None,
    )
    # Tri-state: None (auto), True, or False
    path_forbid = path_grp.add_mutually_exclusive_group()
    path_forbid.add_argument(
        "--path-forbid-direct-edge", dest="path_forbid_direct_edge",
        action="store_true", default=None,
    )
    path_forbid.add_argument(
        "--no-path-forbid-direct-edge", dest="path_forbid_direct_edge",
        action="store_false",
    )
    path_grp.add_argument(
        "--path-direct-edge-beta", dest="path_direct_edge_beta",
        type=float, default=1.0,
    )

    # -- Batch / cluster parameters ----------------------------------------
    batch = parser.add_argument_group("batch / cluster")
    batch.add_argument(
        "--batch-dir", dest="batch_dir", default="batch_results",
        help="Root directory for batch output folders.",
    )
    batch.add_argument(
        "--bsub-queue", dest="bsub_queue", default="batch_cpu",
    )
    batch.add_argument(
        "--bsub-cores", dest="bsub_cores", type=int, default=2,
    )
    batch.add_argument(
        "--bsub-memory", dest="bsub_memory", type=int, default=40000,
    )
    batch.add_argument(
        "--bsub-time", dest="bsub_time", default="36:00",
    )
    batch.add_argument(
        "--bsub-preamble", dest="bsub_preamble", default=None,
        help="Shell preamble prepended to each bsub command "
             "(e.g. 'source ~/miniconda3/etc/profile.d/conda.sh && conda activate myenv').",
    )

    # -- Misc --------------------------------------------------------------
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Show planned runs without executing.",
    )
    return parser


def main(argv: List[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    # ----- Mode 1: grid launcher -----------------------------------------
    if args.grid_config:
        return run_grid(args)

    # ----- Mode 2: single-run worker -------------------------------------
    if args.single_run:
        if not args.output_dir:
            parser.error("--output-dir is required with --single-run")
        try:
            seed = _resolve_worker_seed(args)
        except ValueError as exc:
            parser.error(str(exc))
        output_dir = Path(args.output_dir)
        run_single(seed, output_dir, args)
        return 0

    # ----- Mode 3: legacy in-process batch --------------------------------
    args.seeds = _resolve_seed_list(args.seeds)

    batch_root = Path(args.batch_dir)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    batch_folder = batch_root / f"batch_{args.dataset}_{timestamp}"

    # Resolve learner kwargs once for printout + metadata reproducibility.
    resolved_learner_kwargs = _resolve_learner_kwargs(args)

    print(f"Batch: {batch_folder}")
    print(f"  dataset       = {args.dataset}")
    print(f"  seeds         = {args.seeds}")
    print(f"  expert_type   = {args.expert_type}")
    if args.expert_type == "configurable":
        print(f"  feedback_plan = {args.feedback_plan}")
        print(f"  plan_loop     = {args.feedback_plan_loop}")
    print(f"  n_rounds      = {args.n_rounds}")
    print(f"  k             = {args.k}")
    print(f"  learner       = {args.learner_name} ({args.learner_variant})")
    print(f"  feedback_lr   = {args.feedback_lr}")
    print(f"  lambda1_fb    = {args.lambda1_feedback}")
    print(f"  penalty_coeff = {args.penalty_coeff}")
    print(f"  oracle_err    = {args.oracle_error_rate}")
    print(f"  positive_tau  = {args.positive_tau}")
    print(f"  positive_alpha= {args.positive_alpha}")
    print(f"  no_effect_tau = {args.no_effect_tau}")
    print(f"  no_effect_alpha = {args.no_effect_alpha}")
    print(f"  max_path_len  = {args.max_path_length}")
    print(f"  min_path_len  = {args.min_path_length}")
    print(f"  standardize   = {not args.no_standardize}")
    print(f"  std_mode      = {_resolve_standardize_mode(args.no_standardize, args.standardize_mode)}")
    print(f"  allow_NoCE    = {not args.no_no_causal_effect}")
    print(f"  feedback_mode = {args.feedback_mode}")
    print(f"  activation    = {args.activation_mode}")
    print(f"  active_win    = {args.active_penalty_window}")
    print(f"  filter_sat    = {args.filter_satisfied_penalties}")
    # Show only learner kwargs the user actually overrode (skip defaults).
    overridden_learner_kwargs = {
        k: v for k, v in resolved_learner_kwargs.items()
        if k not in ("variant", "verbose")
    }
    if overridden_learner_kwargs:
        print(f"  learner_kwargs= {overridden_learner_kwargs}")

    if args.dry_run:
        print("\nDry run -- no experiments will be executed.")
        return 0

    batch_folder.mkdir(parents=True, exist_ok=True)
    batch_meta = {
        "dataset": args.dataset,
        "seeds": args.seeds,
        "expert_type": args.expert_type,
        "feedback_plan": args.feedback_plan,
        "feedback_plan_loop": args.feedback_plan_loop,
        "n_rounds": args.n_rounds,
        "k": args.k,
        "learner_name": args.learner_name,
        "learner_variant": args.learner_variant,
        "learner_kwargs_raw": args.learner_kwargs,
        "learner_kwargs_resolved": resolved_learner_kwargs,
        "penalty_coeff": args.penalty_coeff,
        "oracle_error_rate": args.oracle_error_rate,
        "positive_tau": args.positive_tau,
        "positive_alpha": args.positive_alpha,
        "no_effect_tau": args.no_effect_tau,
        "no_effect_alpha": args.no_effect_alpha,
        "max_path_length": args.max_path_length,
        "min_path_length": args.min_path_length,
        "normalize_penalties": args.normalize_penalties,
        "active_penalty_window": args.active_penalty_window,
        "filter_satisfied_penalties": args.filter_satisfied_penalties,
        "activation_mode": args.activation_mode,
        "standardize": not args.no_standardize,
        "standardize_mode": args.standardize_mode,
        "effective_standardize_mode": _resolve_standardize_mode(
            args.no_standardize,
            args.standardize_mode,
        ),
        "allow_no_causal_effect": not args.no_no_causal_effect,
        "feedback_mode": args.feedback_mode,
        "synthetic_config": args.synthetic_config,
        "num_samples": args.num_samples,
        "max_mediators": args.max_mediators,
        "path_tau": args.path_tau,
        "path_min_segment_length": args.path_min_segment_length,
        "path_max_segment_length": args.path_max_segment_length,
        "path_forbid_direct_edge": getattr(args, "path_forbid_direct_edge", None),
        "path_direct_edge_beta": args.path_direct_edge_beta,
        "created_at": datetime.now().isoformat(),
        "python_executable": sys.executable,
    }
    with open(batch_folder / "batch_config.json", "w") as bf:
        json.dump(batch_meta, bf, indent=2)

    for seed in args.seeds:
        print(f"\n--- seed {seed} ---")
        try:
            run_single(seed, batch_folder, args)
        except Exception as e:
            print(f"  Run for seed {seed} failed: {e}")

    print(f"\nAll runs saved to {batch_folder}")
    print(f"Aggregate with:  python scripts/aggregate_results.py {batch_folder}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
