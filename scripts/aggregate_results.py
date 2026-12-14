"""Aggregate experiment results for one folder or for each child folder.

Two modes are supported:

1. Single-folder mode: the provided folder directly contains seeded run
   directories with ``results.json`` files somewhere below it. The script
   writes these files into that folder:

   - ``aggregated_mean_std.csv``  – per-round mean/std across seeds.
   - ``aggregated_describe.json`` – pandas ``describe()`` per group.
   - ``raw_rows.csv``             – one row per round per seed.

2. Parent-folder mode: the provided folder contains one experiment folder per
    immediate child (for example, a lambda sweep root whose children are
    ``penalty_coeff=...`` folders). Split chunked grid roots are also
    supported: when the root contains ``chunk_*`` folders, the script
    aggregates each per-config folder beneath those chunks. In this mode, the
    script aggregates each target folder separately and also writes a combined
    root-level report:

   - ``combined_report_per_round.csv`` – one row per child folder per round.

Usage::

    python scripts/aggregate_results.py batch_results/ASIA_20260214_181020
    python scripts/aggregate_results.py batch_results/grid_20260417_172339
    python scripts/aggregate_results.py batch_results/grid_20260422_132759
    python scripts/aggregate_results.py batch_results/grid_20260417_172339 --dry-run
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from typing import Any, List

import pandas as pd


FEEDBACK_RATE_COLS = [
    "good_feedback_accept_rate",
    "good_feedback_reject_rate",
    "bad_feedback_accept_rate",
    "bad_feedback_reject_rate",
]

IMPROVEMENT_METRIC_DIRECTIONS = {
    "shd": "lower",
    "mec_shd": "lower",
    "normalized_shd": "lower",
    "sid": "lower",
    "f1": "higher",
    "precision": "higher",
    "recall": "higher",
}


def improvement_fieldnames() -> List[str]:
    fields: List[str] = []
    for metric_name in IMPROVEMENT_METRIC_DIRECTIONS:
        fields.append(f"pct_improvement_vs_prev_{metric_name}")
        fields.append(f"pct_improvement_vs_data_only_{metric_name}")
    return fields


IMPROVEMENT_COLS = improvement_fieldnames()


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
] + IMPROVEMENT_COLS + FEEDBACK_RATE_COLS

GROUP_KEYS = ["dataset", "learner_class", "expert_class", "round"]

EXCLUDED_METADATA_COLS = set(
    GROUP_KEYS
    + METRIC_COLS
    + [
        "timestamp",
        "seed",
        "n_explanations",
        "n_penalties",
        "reversed_edges",
        "start_time",
        "end_time",
        "runtime_seconds",
        "python_executable",
        "learner_kwargs",
    ]
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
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
    """Infer whether *root_folder* is a single experiment folder or a parent.

    If the nearest result folders are one level below *root_folder*, treat it as
    a single experiment folder. Otherwise, aggregate each immediate child that
    contains results somewhere underneath it.
    """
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


def _safe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if pd.isna(numeric):
        return None
    return numeric


def _pct_improvement(reference: Any, current: Any, direction: str) -> float | None:
    reference_value = _safe_float(reference)
    current_value = _safe_float(current)
    if reference_value is None or current_value is None:
        return None
    if reference_value == 0.0:
        return None
    if direction == "lower":
        delta = reference_value - current_value
    elif direction == "higher":
        delta = current_value - reference_value
    else:
        raise ValueError(f"Unknown improvement direction: {direction!r}")
    return float(100.0 * delta / abs(reference_value))


def _fallback_improvement_rows(rounds: list[dict[str, Any]]) -> list[dict[str, float | None]]:
    if not rounds:
        return []

    data_only_round = rounds[0]
    improvement_rows: list[dict[str, float | None]] = []
    for index, round_result in enumerate(rounds):
        previous_round = rounds[index - 1] if index > 0 else None
        fields: dict[str, float | None] = {}
        for metric_name, direction in IMPROVEMENT_METRIC_DIRECTIONS.items():
            current_value = round_result.get(metric_name)
            previous_value = previous_round.get(metric_name) if previous_round is not None else None
            data_only_value = data_only_round.get(metric_name)
            fields[f"pct_improvement_vs_prev_{metric_name}"] = (
                None
                if previous_round is None
                else _pct_improvement(previous_value, current_value, direction)
            )
            fields[f"pct_improvement_vs_data_only_{metric_name}"] = (
                None
                if index == 0
                else _pct_improvement(data_only_value, current_value, direction)
            )
        improvement_rows.append(fields)
    return improvement_rows


def load_run(dir_path: Path) -> List[dict]:
    """Load a single run's ``results.json`` (and optional ``run_config.json``)
    and return one dict per round."""
    res_file = dir_path / "results.json"
    if not res_file.exists():
        return []
    with open(res_file, "r") as f:
        data = json.load(f)

    # Optional run_config.json for runtime and seed
    run_meta: dict = {}
    run_file = dir_path / "run_config.json"
    if run_file.exists():
        with open(run_file, "r") as f:
            run_meta = json.load(f)
    else:
        extra = data.get("extra_kwargs", {})
        run_meta = {"seed": extra.get("seed")}

    feedback_summary = data.get("feedback_acceptance_summary") or {}
    feedback_rates = {
        key: feedback_summary.get(key)
        for key in FEEDBACK_RATE_COLS
    }

    rounds = data.get("rounds", [])
    fallback_improvements = _fallback_improvement_rows(rounds)

    rows = []
    for index, r in enumerate(rounds):
        improvement_values = fallback_improvements[index] if index < len(fallback_improvements) else {}
        row = {
            "dataset": data.get("dataset"),
            "learner_class": data.get("learner_class"),
            "expert_class": data.get("expert_class"),
            "timestamp": data.get("timestamp"),
            "round": r.get("round"),
            "n_explanations": r.get("n_explanations"),
            "n_penalties": r.get("n_penalties"),
            # metrics
            "shd": r.get("shd"),
            "mec_shd": r.get("mec_shd"),
            "sid": r.get("sid"),
            "normalized_shd": r.get("normalized_shd"),
            "f1": r.get("f1"),
            "precision": r.get("precision"),
            "recall": r.get("recall"),
            "true_positives": r.get("true_positives"),
            "false_positives": r.get("false_positives"),
            "false_negatives": r.get("false_negatives"),
            "reversed_edges": r.get("reversed_edges"),
        }
        for field_name in IMPROVEMENT_COLS:
            row[field_name] = r[field_name] if field_name in r else improvement_values.get(field_name)
        row.update(feedback_rates)
        row.update(run_meta)
        rows.append(row)
    return rows


def load_folder_rows(folder: Path) -> pd.DataFrame:
    """Load all rows from every run contained in *folder*."""
    all_rows: list[dict[str, Any]] = []
    for run_dir in find_result_dirs(folder):
        all_rows.extend(load_run(run_dir))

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
    """Aggregate a raw result DataFrame by round and summary keys."""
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

    with open(folder / "aggregated_describe.json", "w") as f:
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
    """Combine per-folder aggregated tables into one per-round report."""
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


def aggregate_single_folder(folder: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]] | None:
    """Aggregate one experiment folder and write its standard outputs."""
    df = load_folder_rows(folder)
    print(f"Found {len(find_result_dirs(folder))} run(s) in {folder}")

    if df.empty:
        print("No results found to aggregate.")
        return None

    agg, descriptive = aggregate_dataframe(df)
    write_folder_outputs(folder, df, agg, descriptive)
    return df, agg, descriptive



def aggregate_root_folder(root_folder: Path, child_folders: List[Path]) -> None:
    """Aggregate each target folder and write one combined report."""
    print(f"Aggregating {len(child_folders)} folder(s) under {root_folder}")

    folder_reports: list[tuple[str, pd.DataFrame, dict[str, Any]]] = []
    for child_folder in child_folders:
        source_label = child_folder.relative_to(root_folder).as_posix()
        print(f"\n[{source_label}]")
        result = aggregate_single_folder(child_folder)
        if result is None:
            continue
        df, agg, _ = result
        folder_reports.append((source_label, agg, extract_constant_metadata(df)))

    if not folder_reports:
        print("No child folders contained results to aggregate.")
        return

    combined = build_combined_report(folder_reports)
    combined_path = root_folder / "combined_report_per_round.csv"
    combined.to_csv(combined_path, index=False)
    print(f"\nSaved {combined_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Aggregate results from one experiment folder or each child folder of a results root.",
    )
    parser.add_argument(
        "batch_folder",
        help="Path to an experiment folder or to a parent folder containing experiment subfolders",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Show what would be aggregated and exit without writing files",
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

    if mode == "single":
        aggregate_single_folder(batch_folder)
    else:
        aggregate_root_folder(batch_folder, targets)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
