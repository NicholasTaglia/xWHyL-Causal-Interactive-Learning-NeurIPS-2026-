"""Aggregate baseline experiment results for one folder or for each child folder.

Two modes are supported:

1. Single-folder mode: the provided folder directly contains seeded run
   directories with ``results.json`` files somewhere below it. The script
   writes these files into that folder:

   - ``aggregated_mean_std.csv``  - per-config mean/std across seeds.
   - ``aggregated_describe.json`` - pandas ``describe()`` per group.
   - ``raw_rows.csv``             - one row per seed.

2. Parent-folder mode: the provided folder contains one experiment folder per
   immediate child. Split chunked grid roots are also supported: when the root
   contains ``chunk_*`` folders, the script aggregates each per-config folder
   beneath those chunks. In this mode, the script aggregates each target folder
   separately and also writes a combined root-level report:

   - ``combined_report.csv`` - one row per child folder.

Usage::

    python scripts/aggregate_baseline_results.py batch_results_baselines/baselines_grid_20260502_122435
    python scripts/aggregate_baseline_results.py batch_results_baselines/baselines_grid_20260502_122435 --dry-run
"""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import re
import sys
from typing import Any, List

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

compute_metrics = importlib.import_module("metrics").compute_metrics


METRIC_COLS = [
    "shd",
    "mec_shd",
    "sid",
    "normalized_shd",
    "f1",
    "precision",
    "recall",
    "true_positives",
    "false_positives",
    "false_negatives",
    "reversed_edges",
    "required_satisfaction_rate",
    "forbidden_satisfaction_rate",
    "total_satisfaction_rate",
    "required_satisfied",
    "forbidden_satisfied",
    "total_satisfied",
    "n_required",
    "n_forbidden",
    "n_total",
    "runtime_seconds",
]

GROUP_KEYS = [
    "baseline_name",
    "dataset",
    "n_prior_edges_requested",
    "oracle_error_rate",
]

EXCLUDED_METADATA_COLS = set(
    GROUP_KEYS
    + METRIC_COLS
    + [
        "seed",
        "start_time",
        "end_time",
        "prior_edges",
        "columns",
        "baseline_kwargs",
        "expert_kwargs",
    ]
)


def find_result_dirs(batch_folder: Path) -> List[Path]:
    """Return every sub-directory of *batch_folder* that contains a
    ``results.json`` file (non-recursive into nested batches)."""
    dirs = {p.parent for p in batch_folder.rglob("results.json")}
    return sorted(dirs)


def _collect_immediate_result_children(folder: Path) -> List[Path]:
    """Return immediate child directories that contain results somewhere below."""
    children = []
    for child in sorted(folder.iterdir()):
        if child.is_dir() and find_result_dirs(child):
            children.append(child)
    return children


def _collect_chunked_grid_targets(root_folder: Path, chunk_folders: List[Path]) -> List[Path]:
    """Return per-config folders inside ``chunk_*`` directories for split grids."""
    targets: List[Path] = []
    for chunk_folder in chunk_folders:
        targets.extend(_collect_immediate_result_children(chunk_folder))
    return targets


def infer_mode_and_targets(root_folder: Path) -> tuple[str, List[Path]]:
    """Infer whether *root_folder* is a single experiment folder or a parent."""
    result_dirs = find_result_dirs(root_folder)
    if not result_dirs:
        return "empty", []

    min_depth = min(len(dir_path.relative_to(root_folder).parts) for dir_path in result_dirs)
    if min_depth <= 1:
        return "single", [root_folder]

    child_targets = _collect_immediate_result_children(root_folder)

    if child_targets and all(re.fullmatch(r"chunk_\d+", child.name) for child in child_targets):
        nested_targets = _collect_chunked_grid_targets(root_folder, child_targets)
        if nested_targets:
            return "multi", nested_targets

    if child_targets:
        return "multi", child_targets
    return "single", [root_folder]


def recompute_run_metrics(dir_path: Path) -> dict[str, Any]:
    """Recompute metrics for one baseline run from saved graph artifacts."""
    learned_graph_path = dir_path / "learned_graph.npy"
    ground_truth_path = dir_path / "ground_truth.npy"

    if not learned_graph_path.exists():
        raise FileNotFoundError(
            f"Missing learned graph artifact for metric reevaluation: {learned_graph_path}"
        )
    if not ground_truth_path.exists():
        raise FileNotFoundError(
            f"Missing ground-truth artifact for metric reevaluation: {ground_truth_path}"
        )

    learned_graph = np.load(learned_graph_path)
    ground_truth = np.load(ground_truth_path)
    return compute_metrics(learned_graph, ground_truth).to_dict()


def load_run(dir_path: Path, *, recompute_metrics_first: bool = True) -> dict[str, Any] | None:
    """Load one baseline run ``results.json`` and return a flat row."""
    res_file = dir_path / "results.json"
    if not res_file.exists():
        return None

    with open(res_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    metrics = (
        recompute_run_metrics(dir_path)
        if recompute_metrics_first
        else (data.get("metrics") or {})
    )
    prior_satisfaction = data.get("prior_satisfaction") or {}

    row: dict[str, Any] = {
        "baseline_name": data.get("baseline_name"),
        "dataset": data.get("dataset"),
        "seed": data.get("seed"),
        "n_prior_edges_requested": data.get("n_prior_edges_requested"),
        "oracle_error_rate": data.get("oracle_error_rate"),
        "accepts_constraints": data.get("accepts_constraints"),
        "synthetic_config": data.get("synthetic_config"),
        "num_samples": data.get("num_samples"),
        "standardize": data.get("standardize"),
        "standardize_mode": data.get("standardize_mode"),
        "effective_standardize_mode": data.get("effective_standardize_mode"),
        "n_nodes": data.get("n_nodes"),
        "runtime_seconds": data.get("runtime_seconds"),
        "start_time": data.get("start_time"),
        "end_time": data.get("end_time"),
    }

    for key in (
        "shd",
        "mec_shd",
        "sid",
        "normalized_shd",
        "f1",
        "precision",
        "recall",
        "true_positives",
        "false_positives",
        "false_negatives",
        "reversed_edges",
    ):
        row[key] = metrics.get(key)

    for key in (
        "n_required",
        "n_forbidden",
        "n_total",
        "required_satisfied",
        "forbidden_satisfied",
        "total_satisfied",
        "required_satisfaction_rate",
        "forbidden_satisfaction_rate",
        "total_satisfaction_rate",
    ):
        row[key] = prior_satisfaction.get(key)

    return row


def load_folder_rows(folder: Path, *, recompute_metrics_first: bool = True) -> pd.DataFrame:
    """Load all rows from every run contained in *folder*."""
    all_rows: list[dict[str, Any]] = []
    for run_dir in find_result_dirs(folder):
        row = load_run(run_dir, recompute_metrics_first=recompute_metrics_first)
        if row is not None:
            all_rows.append(row)

    if not all_rows:
        return pd.DataFrame()

    df = pd.DataFrame(all_rows)
    if "seed" in df.columns:
        df["seed"] = df["seed"].astype(str)
    return df


def flatten_columns(columns: pd.Index) -> List[str]:
    """Flatten MultiIndex columns into a single header row."""
    flat = []
    for col in columns:
        if isinstance(col, tuple):
            parts = [str(part) for part in col if part != ""]
            flat.append("_".join(parts))
        else:
            flat.append(str(col))
    return flat


def aggregate_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Aggregate a raw baseline result DataFrame by config keys."""
    grouped = df.groupby(GROUP_KEYS, dropna=False)
    agg = grouped[METRIC_COLS].agg(["mean", "std"]).reset_index()

    descriptive = {}
    for name, group in grouped:
        key = "__".join(map(str, name))
        descriptive[key] = group[METRIC_COLS].describe().to_dict()
    return agg, descriptive


def write_folder_outputs(folder: Path, df: pd.DataFrame, agg: pd.DataFrame, descriptive: dict[str, Any]) -> None:
    """Write the standard aggregation artifacts into *folder*."""
    agg.to_csv(folder / "aggregated_mean_std.csv", index=False)
    print(f"  Saved {folder / 'aggregated_mean_std.csv'}")

    with open(folder / "aggregated_describe.json", "w", encoding="utf-8") as f:
        json.dump(descriptive, f, indent=2)
    print(f"  Saved {folder / 'aggregated_describe.json'}")

    df.to_csv(folder / "raw_rows.csv", index=False)
    print(f"  Saved {folder / 'raw_rows.csv'}")


def is_scalar_value(value: Any) -> bool:
    return value is None or isinstance(value, (str, int, float, bool))


def extract_constant_metadata(df: pd.DataFrame) -> dict[str, Any]:
    """Extract scalar columns that are constant within one aggregated folder."""
    metadata: dict[str, Any] = {}
    for col in df.columns:
        if col in EXCLUDED_METADATA_COLS:
            continue
        if not df[col].map(is_scalar_value).all():
            continue
        if df[col].nunique(dropna=False) == 1:
            metadata[col] = df[col].iloc[0]
    return metadata


def build_combined_report(folder_reports: list[tuple[str, pd.DataFrame, dict[str, Any]]]) -> pd.DataFrame:
    """Combine per-folder aggregated tables into one summary report."""
    frames = []
    metadata_keys = sorted({key for _, _, metadata in folder_reports for key in metadata})

    for source_label, agg, metadata in folder_reports:
        flat_agg = agg.copy()
        flat_agg.columns = flatten_columns(flat_agg.columns)
        flat_agg.insert(0, "source_folder", source_label)

        for key in metadata_keys:
            flat_agg[key] = metadata.get(key)

        ordered_columns = [
            "source_folder",
            *metadata_keys,
            *[col for col in flat_agg.columns if col not in {"source_folder", *metadata_keys}],
        ]
        flat_agg = flat_agg[ordered_columns]
        frames.append(flat_agg)

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True, sort=False)


def aggregate_single_folder(
    folder: Path,
    *,
    recompute_metrics_first: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]] | None:
    """Aggregate one baseline experiment folder and write its outputs."""
    df = load_folder_rows(folder, recompute_metrics_first=recompute_metrics_first)
    print(f"Found {len(find_result_dirs(folder))} run(s) in {folder}")

    if df.empty:
        print("No results found to aggregate.")
        return None

    agg, descriptive = aggregate_dataframe(df)
    write_folder_outputs(folder, df, agg, descriptive)
    return df, agg, descriptive


def aggregate_root_folder(
    root_folder: Path,
    child_folders: List[Path],
    *,
    recompute_metrics_first: bool = True,
) -> None:
    """Aggregate each target folder and write one combined report."""
    print(f"Aggregating {len(child_folders)} folder(s) under {root_folder}")

    folder_reports: list[tuple[str, pd.DataFrame, dict[str, Any]]] = []
    for child_folder in child_folders:
        source_label = child_folder.relative_to(root_folder).as_posix()
        print(f"\n[{source_label}]")
        result = aggregate_single_folder(
            child_folder,
            recompute_metrics_first=recompute_metrics_first,
        )
        if result is None:
            continue
        df, agg, _ = result
        folder_reports.append((source_label, agg, extract_constant_metadata(df)))

    if not folder_reports:
        print("No child folders contained results to aggregate.")
        return

    combined = build_combined_report(folder_reports)
    combined_path = root_folder / "combined_report.csv"
    combined.to_csv(combined_path, index=False)
    print(f"\nSaved {combined_path}")


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Aggregate baseline results from one experiment folder or each child folder of a results root.",
    )
    parser.add_argument(
        "batch_folder",
        help="Path to a baseline experiment folder or to a parent folder containing baseline experiment subfolders",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be aggregated and exit without writing files",
    )
    parser.add_argument(
        "--reuse-stored-metrics",
        action="store_true",
        help="Use metrics stored in results.json instead of reevaluating learned_graph.npy and ground_truth.npy",
    )
    args = parser.parse_args(argv)

    batch_folder = Path(args.batch_folder)
    if not batch_folder.is_dir():
        print(f"Error: {batch_folder} is not a directory.")
        return 1

    mode, targets = infer_mode_and_targets(batch_folder)

    if mode == "empty":
        print(f"No results found under {batch_folder}.")
        return 1

    if args.dry_run:
        if mode == "single":
            dirs = find_result_dirs(batch_folder)
            print(f"Dry run: {len(dirs)} run(s) would be aggregated in {batch_folder}:")
            for d in dirs:
                print(f"  - {d}")
        else:
            print(f"Dry run: {len(targets)} target folder(s) would be aggregated under {batch_folder}:")
            for target in targets:
                print(f"  - {target}")
        return 0

    recompute_metrics_first = not args.reuse_stored_metrics
    if recompute_metrics_first:
        print("Reevaluating baseline metrics from learned_graph.npy and ground_truth.npy before aggregation.")
    else:
        print("Using stored metrics from results.json without reevaluation.")

    if mode == "single":
        aggregate_single_folder(
            batch_folder,
            recompute_metrics_first=recompute_metrics_first,
        )
    else:
        aggregate_root_folder(
            batch_folder,
            targets,
            recompute_metrics_first=recompute_metrics_first,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())