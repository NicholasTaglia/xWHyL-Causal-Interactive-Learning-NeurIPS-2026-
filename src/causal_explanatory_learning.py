from penalties import (
    PathThroughMediatorPenalty,
    HasCausalEffectPenalty,
    NoCausalEffectPenalty,
    IntegratedGradientsPenalty,
    NoClusterCausalEffectPenalty,
    HasClusterCausalEffectPenalty,
)


from pathlib import Path
import json
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence

from pandas import DataFrame
import numpy as np

from data.load_data import load_data
from expert import BaseExpert, Expert, ConfigurableExpert
from metrics import (
    compute_metrics, print_metrics,
    RoundResult, ExperimentResult,
)
from plotting import plot_loss_history
from structure_learners.structure_learners import StructureLearner
from utils.graph import ground_truth_to_adjacency
import os


VALID_ACTIVATION_MODES = {"legacy", "family_conflict_aware", "cumulative_acceptance"}


def _semantic_penalty_family(penalty: Any) -> str:
    semantic_family = getattr(penalty, "_semantic_family", None)
    if isinstance(semantic_family, str) and semantic_family:
        return semantic_family

    if isinstance(penalty, (HasCausalEffectPenalty, HasClusterCausalEffectPenalty, PathThroughMediatorPenalty)):
        return "Existence"
    if isinstance(penalty, (NoCausalEffectPenalty, NoClusterCausalEffectPenalty)):
        return "Exclusion"
    if isinstance(penalty, IntegratedGradientsPenalty):
        return "QuantitativeEffect"
    return "Other"


def _semantic_scope(penalty: Any) -> tuple[tuple[int, ...], tuple[int, ...], Optional[tuple[Any, ...]]]:
    semantic_scope = getattr(penalty, "_semantic_scope", None)
    if isinstance(semantic_scope, tuple) and len(semantic_scope) == 3:
        src, tgt, ctx = semantic_scope
        return tuple(sorted(int(v) for v in src)), tuple(sorted(int(v) for v in tgt)), ctx

    pairs = getattr(penalty, "pairs", None)
    if pairs:
        sources = tuple(sorted({int(source) for source, _ in pairs}))
        targets = tuple(sorted({int(target) for _, target in pairs}))
        return sources, targets, None

    source_cluster = getattr(penalty, "source_cluster", None)
    target_cluster = getattr(penalty, "target_cluster", None)
    if source_cluster is not None and target_cluster is not None:
        return (
            tuple(sorted(int(v) for v in source_cluster)),
            tuple(sorted(int(v) for v in target_cluster)),
            None,
        )

    mediators = getattr(penalty, "mediators", None)
    source = getattr(penalty, "source", None)
    target = getattr(penalty, "target", None)
    if mediators is not None and source is not None and target is not None:
        return (
            (int(source),),
            (int(target),),
            ("path", tuple(int(v) for v in mediators)),
        )

    return (), (), None


def _scope_overlaps(penalty_a: Any, penalty_b: Any) -> bool:
    src_a, tgt_a, ctx_a = _semantic_scope(penalty_a)
    src_b, tgt_b, ctx_b = _semantic_scope(penalty_b)
    if not src_a or not src_b or not tgt_a or not tgt_b:
        return False
    if ctx_a is not None and ctx_b is not None and ctx_a != ctx_b:
        return False
    return bool(set(src_a) & set(src_b)) and bool(set(tgt_a) & set(tgt_b))


def _penalties_conflict(penalty_a: Any, penalty_b: Any) -> bool:
    family_a = _semantic_penalty_family(penalty_a)
    family_b = _semantic_penalty_family(penalty_b)
    pair = {family_a, family_b}
    if pair == {"Existence", "Exclusion"}:
        return _scope_overlaps(penalty_a, penalty_b)
    return False


def _mark_penalty_state(penalty: Any, state: str) -> None:
    penalty._activation_state = state


def _get_penalty_state(penalty: Any) -> str:
    return str(getattr(penalty, "_activation_state", "proposed"))


def _is_rejected_state(state: str) -> bool:
    return state in {"rejected", "rejected_by_data"}


def _is_accepted_state(state: str) -> bool:
    return state in {"accepted", "accepted_active", "accepted_satisfied"}


def _is_historically_rejected_penalty(penalty: Any) -> bool:
    round_decision = getattr(penalty, "_round_decision", None)
    if round_decision == "rejected_by_data":
        return True
    return _is_rejected_state(_get_penalty_state(penalty))


def _is_historically_accepted_penalty(penalty: Any) -> bool:
    round_decision = getattr(penalty, "_round_decision", None)
    if round_decision == "accepted":
        return True
    return _is_accepted_state(_get_penalty_state(penalty))


def _summarize_penalty_states(penalties: List[Any]) -> dict[str, Any]:
    state_counts: dict[str, int] = {}
    family_counts: dict[str, dict[str, int]] = {}
    for penalty in penalties:
        state = _get_penalty_state(penalty)
        family = _semantic_penalty_family(penalty)
        state_counts[state] = state_counts.get(state, 0) + 1
        family_bucket = family_counts.setdefault(family, {})
        family_bucket[state] = family_bucket.get(state, 0) + 1
    return {
        "states": state_counts,
        "by_family": family_counts,
    }


def _select_legacy_active_penalties(
    penalties: List[Any],
    current_graph: np.ndarray | None,
    current_round: int,
    active_penalty_window: int | None,
    filter_satisfied_penalties: bool,
) -> tuple[List[Any], dict[str, Any]]:
    active_penalties = list(penalties)
    n_satisfied_skipped = 0

    if filter_satisfied_penalties and current_graph is not None:
        new_round_set = {
            id(penalty)
            for penalty in penalties
            if getattr(penalty, "_round", None) == current_round
        }
        filtered = []
        for penalty in active_penalties:
            if id(penalty) in new_round_set:
                filtered.append(penalty)
            elif penalty.is_satisfied(current_graph):
                n_satisfied_skipped += 1
            else:
                filtered.append(penalty)
        active_penalties = filtered

    if active_penalty_window is not None:
        if active_penalty_window <= 0:
            raise ValueError(
                "active_penalty_window must be positive or None, "
                f"got {active_penalty_window}."
            )
        if len(active_penalties) > active_penalty_window:
            active_penalties = active_penalties[-active_penalty_window:]

    for penalty in penalties:
        if penalty in active_penalties:
            _mark_penalty_state(penalty, "active")
        elif current_graph is not None and penalty.is_satisfied(current_graph):
            _mark_penalty_state(penalty, "accepted_satisfied")
        else:
            _mark_penalty_state(penalty, "deferred")

    return active_penalties, {
        "mode": "legacy",
        "n_satisfied_filtered": n_satisfied_skipped,
        "window_applied": active_penalty_window,
        "state_summary": _summarize_penalty_states(penalties),
    }


def _select_conflict_aware_active_penalties(
    penalties: List[Any],
    current_graph: np.ndarray | None,
    current_round: int,
    filter_satisfied_penalties: bool,
) -> tuple[List[Any], dict[str, Any]]:
    del current_round
    if current_graph is None:
        for penalty in penalties:
            _mark_penalty_state(penalty, "active")
        return list(penalties), {
            "mode": "family_conflict_aware",
            "n_satisfied_filtered": 0,
            "window_applied": None,
            "state_summary": _summarize_penalty_states(penalties),
        }

    active_penalties: List[Any] = []
    n_satisfied_filtered = 0

    for penalty in penalties:
        if _is_rejected_state(_get_penalty_state(penalty)):
            continue
        if penalty.is_satisfied(current_graph):
            _mark_penalty_state(penalty, "accepted_satisfied")
            penalty._blocked_rounds = 0
            penalty._unsupported_rounds = 0
            penalty._data_rejection_streak = 0
            if filter_satisfied_penalties:
                n_satisfied_filtered += 1
            else:
                active_penalties.append(penalty)

    candidates = [
        penalty
        for penalty in penalties
        if not _is_rejected_state(_get_penalty_state(penalty))
        and not penalty.is_satisfied(current_graph)
    ]

    existence_candidates = [
        penalty for penalty in candidates if _semantic_penalty_family(penalty) == "Existence"
    ]
    exclusion_candidates = [
        penalty for penalty in candidates if _semantic_penalty_family(penalty) == "Exclusion"
    ]
    quantitative_candidates = [
        penalty for penalty in candidates if _semantic_penalty_family(penalty) == "QuantitativeEffect"
    ]
    other_candidates = [
        penalty for penalty in candidates if _semantic_penalty_family(penalty) == "Other"
    ]

    trusted_positive = [
        penalty
        for penalty in penalties
        if _semantic_penalty_family(penalty) == "Existence"
        and _get_penalty_state(penalty) in {"accepted_satisfied", "accepted_active"}
    ]

    for penalty in existence_candidates:
        _mark_penalty_state(penalty, "active")
        penalty._activation_count = int(getattr(penalty, "_activation_count", 0)) + 1
        penalty._unsupported_rounds = int(getattr(penalty, "_unsupported_rounds", 0)) + 1
        if penalty._activation_count >= 2:
            _mark_penalty_state(penalty, "accepted_active")
        active_penalties.append(penalty)

    trusted_positive.extend(existence_candidates)

    for penalty in exclusion_candidates:
        conflicting_positive = [
            other
            for other in trusted_positive
            if _penalties_conflict(penalty, other)
        ]
        if conflicting_positive:
            penalty._blocked_rounds = int(getattr(penalty, "_blocked_rounds", 0)) + 1
            should_reject = any(
                _get_penalty_state(other) in {"accepted_satisfied", "accepted_active"}
                for other in conflicting_positive
            ) and penalty._blocked_rounds >= 2
            if should_reject:
                _mark_penalty_state(penalty, "rejected")
            else:
                _mark_penalty_state(penalty, "deferred")
            continue

        penalty._blocked_rounds = 0
        _mark_penalty_state(penalty, "active")
        penalty._activation_count = int(getattr(penalty, "_activation_count", 0)) + 1
        penalty._unsupported_rounds = int(getattr(penalty, "_unsupported_rounds", 0)) + 1
        if penalty._activation_count >= 2:
            _mark_penalty_state(penalty, "accepted_active")
        active_penalties.append(penalty)

    structural_support = [
        penalty
        for penalty in penalties
        if _semantic_penalty_family(penalty) == "Existence"
        and _get_penalty_state(penalty) in {"active", "accepted_active", "accepted_satisfied"}
    ]
    active_exclusions = [
        penalty
        for penalty in penalties
        if _semantic_penalty_family(penalty) == "Exclusion"
        and _get_penalty_state(penalty) in {"active", "accepted_active", "accepted_satisfied"}
    ]

    for penalty in quantitative_candidates:
        has_support = any(_scope_overlaps(penalty, other) for other in structural_support)
        conflicts_with_exclusion = any(_scope_overlaps(penalty, other) for other in active_exclusions)
        if has_support and not conflicts_with_exclusion:
            _mark_penalty_state(penalty, "active")
            penalty._activation_count = int(getattr(penalty, "_activation_count", 0)) + 1
            if penalty._activation_count >= 2:
                _mark_penalty_state(penalty, "accepted_active")
            active_penalties.append(penalty)
        else:
            _mark_penalty_state(penalty, "deferred")

    for penalty in other_candidates:
        _mark_penalty_state(penalty, "active")
        penalty._activation_count = int(getattr(penalty, "_activation_count", 0)) + 1
        active_penalties.append(penalty)

    return active_penalties, {
        "mode": "family_conflict_aware",
        "n_satisfied_filtered": n_satisfied_filtered if filter_satisfied_penalties else 0,
        "window_applied": None,
        "state_summary": _summarize_penalty_states(penalties),
    }


def _select_cumulative_acceptance_active_penalties(
    penalties: List[Any],
    current_graph: np.ndarray | None,
    current_round: int,
    filter_satisfied_penalties: bool,
) -> tuple[List[Any], dict[str, Any]]:
    active_penalties: List[Any] = []
    n_satisfied_skipped = 0
    n_history_accepted = 0
    n_history_rejected = 0
    n_new = 0
    n_deferred_history = 0

    for penalty in penalties:
        is_new = getattr(penalty, "_round", None) == current_round
        if is_new:
            n_new += 1
        elif _is_historically_rejected_penalty(penalty):
            n_history_rejected += 1
            _mark_penalty_state(penalty, "rejected")
            continue
        elif _is_historically_accepted_penalty(penalty):
            n_history_accepted += 1
        else:
            n_deferred_history += 1
            _mark_penalty_state(penalty, "deferred")
            continue

        is_satisfied = current_graph is not None and penalty.is_satisfied(current_graph)
        if is_satisfied and filter_satisfied_penalties:
            _mark_penalty_state(penalty, "accepted_satisfied")
            n_satisfied_skipped += 1
            continue

        _mark_penalty_state(penalty, "active")
        active_penalties.append(penalty)

    return active_penalties, {
        "mode": "cumulative_acceptance",
        "n_satisfied_filtered": n_satisfied_skipped,
        "window_applied": None,
        "n_history_accepted": n_history_accepted,
        "n_history_rejected": n_history_rejected,
        "n_new": n_new,
        "n_deferred_history": n_deferred_history,
        "state_summary": _summarize_penalty_states(penalties),
    }


def _select_active_penalties(
    penalties: List[Any],
    current_graph: np.ndarray | None,
    current_round: int,
    active_penalty_window: int | None,
    filter_satisfied_penalties: bool,
    activation_mode: str,
) -> tuple[List[Any], dict[str, Any]]:
    if activation_mode == "legacy":
        return _select_legacy_active_penalties(
            penalties=penalties,
            current_graph=current_graph,
            current_round=current_round,
            active_penalty_window=active_penalty_window,
            filter_satisfied_penalties=filter_satisfied_penalties,
        )
    if activation_mode == "family_conflict_aware":
        return _select_conflict_aware_active_penalties(
            penalties=penalties,
            current_graph=current_graph,
            current_round=current_round,
            filter_satisfied_penalties=filter_satisfied_penalties,
        )
    if activation_mode == "cumulative_acceptance":
        return _select_cumulative_acceptance_active_penalties(
            penalties=penalties,
            current_graph=current_graph,
            current_round=current_round,
            filter_satisfied_penalties=filter_satisfied_penalties,
        )
    raise ValueError(
        f"activation_mode must be one of {sorted(VALID_ACTIVATION_MODES)}, got {activation_mode!r}."
    )


def _safe_fraction(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


def _penalty_family(penalty: Any) -> str:
    if isinstance(penalty, HasCausalEffectPenalty):
        return "HasCausalEffect"
    if isinstance(penalty, NoCausalEffectPenalty):
        return "NoCausalEffect"
    if isinstance(penalty, HasClusterCausalEffectPenalty):
        return "HasClusterCausalEffect"
    if isinstance(penalty, NoClusterCausalEffectPenalty):
        return "NoClusterCausalEffect"
    if isinstance(penalty, PathThroughMediatorPenalty):
        return "PathThroughMediator"
    if isinstance(penalty, IntegratedGradientsPenalty):
        return "IntegratedGradients"
    return type(penalty).__name__


def _summarize_feedback_acceptance(
    penalties: List[Any],
    ground_truth: np.ndarray,
    candidate_graph: np.ndarray,
) -> dict[str, Any]:
    total_feedback = len(penalties)
    good_feedback = 0
    bad_feedback = 0
    good_feedback_accepted = 0
    good_feedback_rejected = 0
    bad_feedback_accepted = 0
    bad_feedback_rejected = 0
    by_family: dict[str, dict[str, int]] = {}

    for penalty in penalties:
        family = _penalty_family(penalty)
        family_counts = by_family.setdefault(
            family,
            {
                "total_feedback": 0,
                "good_feedback": 0,
                "bad_feedback": 0,
                "good_feedback_accepted": 0,
                "good_feedback_rejected": 0,
                "bad_feedback_accepted": 0,
                "bad_feedback_rejected": 0,
            },
        )

        family_counts["total_feedback"] += 1
        is_good = bool(penalty.is_satisfied(ground_truth))
        is_accepted = bool(penalty.is_satisfied(candidate_graph))

        if is_good:
            good_feedback += 1
            family_counts["good_feedback"] += 1
            if is_accepted:
                good_feedback_accepted += 1
                family_counts["good_feedback_accepted"] += 1
            else:
                good_feedback_rejected += 1
                family_counts["good_feedback_rejected"] += 1
        else:
            bad_feedback += 1
            family_counts["bad_feedback"] += 1
            if is_accepted:
                bad_feedback_accepted += 1
                family_counts["bad_feedback_accepted"] += 1
            else:
                bad_feedback_rejected += 1
                family_counts["bad_feedback_rejected"] += 1

    summary: dict[str, Any] = {
        "total_feedback": total_feedback,
        "good_feedback": good_feedback,
        "bad_feedback": bad_feedback,
        "good_feedback_accepted": good_feedback_accepted,
        "good_feedback_rejected": good_feedback_rejected,
        "bad_feedback_accepted": bad_feedback_accepted,
        "bad_feedback_rejected": bad_feedback_rejected,
        "good_feedback_accept_rate": _safe_fraction(
            good_feedback_accepted, good_feedback
        ),
        "good_feedback_reject_rate": _safe_fraction(
            good_feedback_rejected, good_feedback
        ),
        "bad_feedback_accept_rate": _safe_fraction(
            bad_feedback_accepted, bad_feedback
        ),
        "bad_feedback_reject_rate": _safe_fraction(
            bad_feedback_rejected, bad_feedback
        ),
        "by_family": {},
    }

    for family, counts in by_family.items():
        summary["by_family"][family] = {
            **counts,
            "good_feedback_accept_rate": _safe_fraction(
                counts["good_feedback_accepted"], counts["good_feedback"]
            ),
            "good_feedback_reject_rate": _safe_fraction(
                counts["good_feedback_rejected"], counts["good_feedback"]
            ),
            "bad_feedback_accept_rate": _safe_fraction(
                counts["bad_feedback_accepted"], counts["bad_feedback"]
            ),
            "bad_feedback_reject_rate": _safe_fraction(
                counts["bad_feedback_rejected"], counts["bad_feedback"]
            ),
        }

    return summary


def _compute_round_nlls(
    learner_obj: StructureLearner,
    data: DataFrame,
) -> tuple[float | None, float | None]:
    evaluate_nll = getattr(learner_obj, "evaluate_nll", None)
    if not callable(evaluate_nll):
        return None, None

    X = data.values.astype(np.float64)
    thresholded_nll = evaluate_nll(X, getattr(learner_obj, "W_est", None))
    raw_nll = evaluate_nll(X, getattr(learner_obj, "W_est_raw", None))
    return thresholded_nll, raw_nll


def _build_likelihood_summary(rounds: List[RoundResult]) -> dict[str, Any]:
    if not rounds:
        return {}

    data_only = rounds[0]
    final_round = rounds[-1]
    return {
        "data_only_thresholded_nll": data_only.thresholded_nll,
        "data_only_raw_nll": data_only.raw_nll,
        "final_thresholded_nll": final_round.thresholded_nll,
        "final_raw_nll": final_round.raw_nll,
        "thresholded_nll_delta_from_data_only": (
            None
            if data_only.thresholded_nll is None or final_round.thresholded_nll is None
            else final_round.thresholded_nll - data_only.thresholded_nll
        ),
        "raw_nll_delta_from_data_only": (
            None
            if data_only.raw_nll is None or final_round.raw_nll is None
            else final_round.raw_nll - data_only.raw_nll
        ),
    }


def _mean_optional(values: Sequence[float | None]) -> float | None:
    present = [value for value in values if value is not None]
    if not present:
        return None
    return float(sum(present) / len(present))


def _build_gradient_alignment_summary(loss_history: List[dict[str, Any]]) -> dict[str, Any]:
    phase_order: List[str] = []
    phase_records: dict[str, List[dict[str, Any]]] = {}
    for record in loss_history:
        diag = record.get("gradient_alignment")
        if not isinstance(diag, dict):
            continue
        phase = str(record.get("phase", "unknown"))
        if phase not in phase_records:
            phase_order.append(phase)
            phase_records[phase] = []
        phase_records[phase].append(diag)

    if not phase_order:
        return {}

    phase_summary: dict[str, Any] = {}
    for phase in phase_order:
        diags = phase_records[phase]
        last_diag = diags[-1]
        family_names = sorted(
            {
                family
                for diag in diags
                for family in diag.get("families", {}).keys()
            }
        )
        families: dict[str, Any] = {}
        for family in family_names:
            family_diags = [
                diag.get("families", {}).get(family)
                for diag in diags
                if isinstance(diag.get("families", {}).get(family), dict)
            ]
            if not family_diags:
                continue
            families[family] = {
                "mean_cosine": _mean_optional([
                    family_diag.get("cosine_with_data") for family_diag in family_diags
                ]),
                "last_cosine": family_diags[-1].get("cosine_with_data"),
                "mean_grad_norm": _mean_optional([
                    family_diag.get("grad_norm") for family_diag in family_diags
                ]),
                "last_grad_norm": family_diags[-1].get("grad_norm"),
                "mean_penalty_value": _mean_optional([
                    family_diag.get("penalty_value") for family_diag in family_diags
                ]),
                "last_penalty_value": family_diags[-1].get("penalty_value"),
            }

        phase_summary[phase] = {
            "n_checkpoints": len(diags),
            "mean_total_cosine": _mean_optional([
                diag.get("data_vs_total_penalty_cosine") for diag in diags
            ]),
            "last_total_cosine": last_diag.get("data_vs_total_penalty_cosine"),
            "mean_data_grad_norm": _mean_optional([
                diag.get("data_grad_norm") for diag in diags
            ]),
            "last_data_grad_norm": last_diag.get("data_grad_norm"),
            "mean_total_penalty_grad_norm": _mean_optional([
                diag.get("total_penalty_grad_norm") for diag in diags
            ]),
            "last_total_penalty_grad_norm": last_diag.get("total_penalty_grad_norm"),
            "families": families,
            "last_items": last_diag.get("items", []),
        }

    final_phase = phase_order[-1]
    return {
        "phases": phase_summary,
        "final_phase": final_phase,
        "final": phase_summary.get(final_phase),
    }


def _print_feedback_acceptance_diagnostics(summary: dict[str, Any]) -> None:
    if not summary:
        print("No feedback acceptance diagnostics available.")
        return

    def _fmt(value: Any) -> str:
        if value is None:
            return "n/a"
        if isinstance(value, (int, float)):
            return f"{float(value):.3f}"
        return str(value)

    print("\nFeedback acceptance diagnostics")
    print("=" * 50)
    good_total = int(summary.get("good_feedback", 0) or 0)
    bad_total = int(summary.get("bad_feedback", 0) or 0)
    good_acc = int(summary.get("good_feedback_accepted", 0) or 0)
    good_rej = int(summary.get("good_feedback_rejected", 0) or 0)
    bad_acc = int(summary.get("bad_feedback_accepted", 0) or 0)
    bad_rej = int(summary.get("bad_feedback_rejected", 0) or 0)
    print(
        f"  Good feedback: accepted={good_acc}/{good_total} ({_fmt(summary.get('good_feedback_accept_rate'))}), "
        f"rejected={good_rej}/{good_total} ({_fmt(summary.get('good_feedback_reject_rate'))})"
    )
    print(
        f"  Bad feedback : accepted={bad_acc}/{bad_total} ({_fmt(summary.get('bad_feedback_accept_rate'))}), "
        f"rejected={bad_rej}/{bad_total} ({_fmt(summary.get('bad_feedback_reject_rate'))})"
    )

    gradient_alignment = summary.get("gradient_alignment", {})
    if isinstance(gradient_alignment, dict):
        final_alignment = gradient_alignment.get("final", {})
        if isinstance(final_alignment, dict):
            families = final_alignment.get("families", {})
            if not isinstance(families, dict):
                families = {}
            has_summary = families.get("HasCausalEffect", {})
            no_summary = families.get("NoCausalEffect", {})
            print(
                "  Gradient cosine similarity: "
                f"total={_fmt(final_alignment.get('last_total_cosine'))}, "
                f"has={_fmt(has_summary.get('last_cosine') if isinstance(has_summary, dict) else None)}, "
                f"no={_fmt(no_summary.get('last_cosine') if isinstance(no_summary, dict) else None)}"
            )

    representations = summary.get("representations", {})
    if isinstance(representations, dict) and representations:
        print("\n  By graph representation:")
        for name, rep_summary in representations.items():
            if not isinstance(rep_summary, dict):
                continue
            rep_good_total = int(rep_summary.get("good_feedback", 0) or 0)
            rep_bad_total = int(rep_summary.get("bad_feedback", 0) or 0)
            rep_good_acc = int(rep_summary.get("good_feedback_accepted", 0) or 0)
            rep_good_rej = int(rep_summary.get("good_feedback_rejected", 0) or 0)
            rep_bad_acc = int(rep_summary.get("bad_feedback_accepted", 0) or 0)
            rep_bad_rej = int(rep_summary.get("bad_feedback_rejected", 0) or 0)
            print(
                f"    {name}: "
                f"good accepted={rep_good_acc}/{rep_good_total} ({_fmt(rep_summary.get('good_feedback_accept_rate'))}), "
                f"good rejected={rep_good_rej}/{rep_good_total} ({_fmt(rep_summary.get('good_feedback_reject_rate'))}), "
                f"bad accepted={rep_bad_acc}/{rep_bad_total} ({_fmt(rep_summary.get('bad_feedback_accept_rate'))}), "
                f"bad rejected={rep_bad_rej}/{rep_bad_total} ({_fmt(rep_summary.get('bad_feedback_reject_rate'))})"
            )
    print("=" * 50)


def compute_feedback_acceptance_summary(
    penalties: List[Any],
    ground_truth: np.ndarray,
    final_graph: np.ndarray,
    thresholded_graph: np.ndarray | None = None,
    raw_graph: np.ndarray | None = None,
) -> dict[str, Any]:
    legacy_summary = _summarize_feedback_acceptance(
        penalties=penalties,
        ground_truth=ground_truth,
        candidate_graph=final_graph,
    )
    legacy_summary["representations"] = {
        "binary_graph": legacy_summary.copy(),
    }

    if thresholded_graph is not None:
        legacy_summary["representations"]["thresholded_weighted"] = (
            _summarize_feedback_acceptance(
                penalties=penalties,
                ground_truth=ground_truth,
                candidate_graph=thresholded_graph,
            )
        )
    if raw_graph is not None:
        legacy_summary["representations"]["raw_weighted"] = (
            _summarize_feedback_acceptance(
                penalties=penalties,
                ground_truth=ground_truth,
                candidate_graph=raw_graph,
            )
        )

    return legacy_summary


@dataclass(frozen=True, order=True)
class NodePair:
    source: int
    target: int

    @classmethod
    def from_any(cls, pair: Any) -> "NodePair":
        source, target = pair
        return cls(source=int(source), target=int(target))

    def as_tuple(self) -> tuple[int, int]:
        return (self.source, self.target)


@dataclass(frozen=True)
class ClusterPair:
    source_cluster: tuple[int, ...]
    target_cluster: tuple[int, ...]

    @classmethod
    def from_any(cls, source_cluster: Any, target_cluster: Any) -> "ClusterPair":
        return cls(
            source_cluster=tuple(sorted(int(v) for v in source_cluster)),
            target_cluster=tuple(sorted(int(v) for v in target_cluster)),
        )

    def as_tuple(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        return (self.source_cluster, self.target_cluster)


@dataclass(frozen=True)
class PathChain:
    source: int
    mediators: tuple[int, ...]
    target: int

    @classmethod
    def from_any(
        cls,
        source: Any,
        mediators: Any,
        target: Any,
    ) -> "PathChain":
        return cls(
            source=int(source),
            mediators=tuple(int(v) for v in mediators),
            target=int(target),
        )

    def as_tuple(self) -> tuple[int, tuple[int, ...], int]:
        return (self.source, self.mediators, self.target)


@dataclass(frozen=True)
class PenaltyKey:
    penalty_type: str
    pair_bundle: tuple[NodePair, ...] = ()
    cluster_pair: ClusterPair | None = None
    path_chain: PathChain | None = None
    fallback_identity: str | None = None

    @staticmethod
    def _canonicalize_value(value: Any) -> Any:
        if isinstance(value, np.ndarray):
            return tuple(tuple(row) for row in value.tolist())
        if isinstance(value, dict):
            return tuple(
                sorted(
                    (
                        str(key),
                        PenaltyKey._canonicalize_value(val),
                    )
                    for key, val in value.items()
                )
            )
        if isinstance(value, (list, tuple, set)):
            return tuple(PenaltyKey._canonicalize_value(v) for v in value)
        if isinstance(value, (str, int, float, bool, type(None))):
            return value
        return repr(value)

    @classmethod
    def _fallback_payload(cls, penalty: Any) -> str:
        raw_fields = getattr(penalty, "__dict__", {})
        canonical_fields = tuple(
            sorted(
                (
                    str(field),
                    cls._canonicalize_value(val),
                )
                for field, val in raw_fields.items()
                if not str(field).startswith("_") and str(field) != "coeff"
            )
        )
        return repr(canonical_fields)

    @classmethod
    def from_penalty(cls, penalty: Any) -> "PenaltyKey":
        penalty_type = type(penalty).__name__

        pairs = getattr(penalty, "pairs", None)
        if pairs:
            pair_bundle = tuple(sorted(NodePair.from_any(pair) for pair in pairs))
            return cls(penalty_type=penalty_type, pair_bundle=pair_bundle)

        source_cluster = getattr(penalty, "source_cluster", None)
        target_cluster = getattr(penalty, "target_cluster", None)
        if source_cluster is not None and target_cluster is not None:
            cluster_pair = ClusterPair.from_any(source_cluster, target_cluster)
            return cls(penalty_type=penalty_type, cluster_pair=cluster_pair)

        # Path-through-mediator: key on (source, target, mediators)
        mediators = getattr(penalty, "mediators", None)
        source = getattr(penalty, "source", None)
        target = getattr(penalty, "target", None)
        if mediators is not None and source is not None and target is not None:
            return cls(
                penalty_type=penalty_type,
                path_chain=PathChain.from_any(source, mediators, target),
            )

        return cls(
            penalty_type=penalty_type,
            fallback_identity=cls._fallback_payload(penalty),
        )

    def as_stable_id(self) -> str:
        return repr(self)


def _extract_latest_penalty_optimizer_diagnostics(
    learner_obj: StructureLearner,
) -> dict[str, dict[str, Any]]:
    history = getattr(learner_obj, "loss_history", [])
    if not history:
        return {}
    latest_record = history[-1]
    gradient_alignment = latest_record.get("gradient_alignment")
    if not isinstance(gradient_alignment, dict):
        return {}
    items = gradient_alignment.get("items", [])
    if not isinstance(items, list):
        return {}

    diagnostics: dict[str, dict[str, Any]] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        penalty_id = item.get("penalty_id")
        if isinstance(penalty_id, str) and penalty_id:
            diagnostics[penalty_id] = item
    return diagnostics


def _extract_round_penalty_optimizer_traces(
    learner_obj: StructureLearner,
    round_num: int,
) -> dict[str, dict[str, Any]]:
    history = getattr(learner_obj, "loss_history", [])
    if not history:
        return {}

    phase_name = f"round_{round_num}"
    traces: dict[str, dict[str, Any]] = {}
    for record in history:
        if str(record.get("phase", "")) != phase_name:
            continue
        step_feedback_alm = record.get("step_feedback_alm")
        if isinstance(step_feedback_alm, list) and step_feedback_alm:
            for step_record in step_feedback_alm:
                if not isinstance(step_record, dict):
                    continue
                items = step_record.get("items", [])
                if not isinstance(items, list):
                    continue
                for item in items:
                    if not isinstance(item, dict):
                        continue
                    penalty_id = item.get("penalty_id")
                    if not isinstance(penalty_id, str) or not penalty_id:
                        continue
                    trace = traces.setdefault(
                        penalty_id,
                        {
                            "cosines": [],
                            "cosine_emas": [],
                            "penalty_values": [],
                            "coeffs": [],
                            "next_coeffs": [],
                            "scale_multipliers": [],
                            "residuals": [],
                            "duals": [],
                            "feedback_rhos": [],
                            "decisions": [],
                            "decision_reasons": [],
                            "relative_improvements": [],
                            "last_item": None,
                        },
                    )
                    trace["residuals"].append(item.get("residual"))
                    trace["duals"].append(item.get("dual"))
                    trace["feedback_rhos"].append(item.get("feedback_rho"))
                    trace["decisions"].append(item.get("decision"))
                    trace["decision_reasons"].append(item.get("decision_reason"))
                    trace["relative_improvements"].append(item.get("relative_improvement"))
                    trace["coeffs"].append(item.get("coeff"))
                    trace["last_item"] = item
            continue
        step_records = record.get("step_gradient_alignment")
        if isinstance(step_records, list) and step_records:
            for step_record in step_records:
                if not isinstance(step_record, dict):
                    continue
                items = step_record.get("items", [])
                if not isinstance(items, list):
                    continue
                for item in items:
                    if not isinstance(item, dict):
                        continue
                    penalty_id = item.get("penalty_id")
                    if not isinstance(penalty_id, str) or not penalty_id:
                        continue
                    trace = traces.setdefault(
                        penalty_id,
                        {
                            "cosines": [],
                            "cosine_emas": [],
                            "penalty_values": [],
                            "coeffs": [],
                            "next_coeffs": [],
                            "scale_multipliers": [],
                            "last_item": None,
                        },
                    )
                    trace["cosines"].append(item.get("cosine_with_data"))
                    trace["cosine_emas"].append(item.get("cosine_ema"))
                    trace["penalty_values"].append(item.get("penalty_value"))
                    trace["coeffs"].append(item.get("coeff"))
                    trace["next_coeffs"].append(item.get("next_coeff"))
                    trace["scale_multipliers"].append(item.get("scale_multiplier"))
                    trace["last_item"] = item
            continue

        gradient_alignment = record.get("gradient_alignment")
        if not isinstance(gradient_alignment, dict):
            feedback_alm = record.get("feedback_alm")
            if not isinstance(feedback_alm, dict):
                continue
            items = feedback_alm.get("items", [])
            if not isinstance(items, list):
                continue
            for item in items:
                if not isinstance(item, dict):
                    continue
                penalty_id = item.get("penalty_id")
                if not isinstance(penalty_id, str) or not penalty_id:
                    continue
                trace = traces.setdefault(
                    penalty_id,
                    {
                        "cosines": [],
                        "cosine_emas": [],
                        "penalty_values": [],
                        "coeffs": [],
                        "next_coeffs": [],
                        "scale_multipliers": [],
                        "residuals": [],
                        "duals": [],
                        "feedback_rhos": [],
                        "decisions": [],
                        "decision_reasons": [],
                        "relative_improvements": [],
                        "last_item": None,
                    },
                )
                trace["residuals"].append(item.get("residual"))
                trace["duals"].append(item.get("dual"))
                trace["feedback_rhos"].append(item.get("feedback_rho"))
                trace["decisions"].append(item.get("decision"))
                trace["decision_reasons"].append(item.get("decision_reason"))
                trace["relative_improvements"].append(item.get("relative_improvement"))
                trace["coeffs"].append(item.get("coeff"))
                trace["last_item"] = item
            continue
        items = gradient_alignment.get("items", [])
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            penalty_id = item.get("penalty_id")
            if not isinstance(penalty_id, str) or not penalty_id:
                continue
            trace = traces.setdefault(
                penalty_id,
                {
                    "cosines": [],
                    "cosine_emas": [],
                    "penalty_values": [],
                    "coeffs": [],
                    "next_coeffs": [],
                    "scale_multipliers": [],
                    "last_item": None,
                },
            )
            trace["cosines"].append(item.get("cosine_with_data"))
            trace["penalty_values"].append(item.get("penalty_value"))
            trace["coeffs"].append(item.get("coeff"))
            trace["last_item"] = item
    return traces


def _finalize_round_penalty_decisions(
    penalty: Any,
    *,
    candidate_graph: np.ndarray,
    round_trace: dict[str, Any] | None,
    is_good: bool,
    negative_cosine_threshold: float = -0.2,
    mean_cosine_threshold: float = -0.15,
    required_negative_fraction: float = 0.6,
    min_trace_length: int = 2,
) -> dict[str, Any]:
    trace = round_trace if isinstance(round_trace, dict) else {}
    residual_trace = trace.get("residuals", []) if isinstance(trace.get("residuals", []), list) else []
    observed_residuals = [float(value) for value in residual_trace if value is not None]
    dual_trace = trace.get("duals", []) if isinstance(trace.get("duals", []), list) else []
    observed_duals = [float(value) for value in dual_trace if value is not None]
    feedback_rho_trace = trace.get("feedback_rhos", []) if isinstance(trace.get("feedback_rhos", []), list) else []
    observed_feedback_rhos = [float(value) for value in feedback_rho_trace if value is not None]
    decisions_trace = trace.get("decisions", []) if isinstance(trace.get("decisions", []), list) else []
    observed_decisions = [str(value) for value in decisions_trace if isinstance(value, str) and value]
    decision_reasons_trace = trace.get("decision_reasons", []) if isinstance(trace.get("decision_reasons", []), list) else []
    observed_decision_reasons = [
        str(value) for value in decision_reasons_trace if isinstance(value, str) and value
    ]
    relative_improvement_trace = trace.get("relative_improvements", []) if isinstance(trace.get("relative_improvements", []), list) else []
    observed_relative_improvements = [
        float(value) for value in relative_improvement_trace if value is not None
    ]
    cosine_trace = trace.get("cosines", []) if isinstance(trace.get("cosines", []), list) else []
    observed_cosines = [float(value) for value in cosine_trace if value is not None]
    cosine_ema_trace = trace.get("cosine_emas", []) if isinstance(trace.get("cosine_emas", []), list) else []
    observed_cosine_emas = [float(value) for value in cosine_ema_trace if value is not None]
    penalty_values = trace.get("penalty_values", []) if isinstance(trace.get("penalty_values", []), list) else []
    observed_penalty_values = [float(value) for value in penalty_values if value is not None]
    coeff_trace = trace.get("coeffs", []) if isinstance(trace.get("coeffs", []), list) else []
    observed_coeffs = [float(value) for value in coeff_trace if value is not None]
    next_coeff_trace = trace.get("next_coeffs", []) if isinstance(trace.get("next_coeffs", []), list) else []
    observed_next_coeffs = [float(value) for value in next_coeff_trace if value is not None]
    scale_trace = trace.get("scale_multipliers", []) if isinstance(trace.get("scale_multipliers", []), list) else []
    observed_scales = [float(value) for value in scale_trace if value is not None]
    trace_length = max(len(observed_cosines), len(observed_residuals))

    final_satisfied = bool(penalty.is_satisfied(candidate_graph))
    mean_residual = _mean_optional([*observed_residuals])
    mean_cosine = _mean_optional([*observed_cosines])
    mean_cosine_ema = _mean_optional([*observed_cosine_emas])
    negative_fraction = (
        None
        if not observed_cosines
        else float(
            sum(value <= negative_cosine_threshold for value in observed_cosines)
            / len(observed_cosines)
        )
    )
    consistent_opposition = bool(
        not final_satisfied
        and len(observed_cosines) >= min_trace_length
        and mean_cosine is not None
        and mean_cosine <= mean_cosine_threshold
        and negative_fraction is not None
        and negative_fraction >= required_negative_fraction
    )
    if observed_decisions:
        decision = observed_decisions[-1]
        reason = (
            observed_decision_reasons[-1]
            if observed_decision_reasons
            else ("satisfied_in_round" if decision == "accepted" else "learner_recorded_decision")
        )
        if decision != "accepted":
            if reason in {"residual_still_active", "insufficient_within_round_opposition"}:
                reason = "not_accepted_in_round"
            decision = "rejected_by_data"
    elif final_satisfied:
        decision = "accepted"
        reason = "satisfied_in_round"
    else:
        decision = "rejected_by_data"
        reason = "consistent_negative_cosine" if consistent_opposition else "not_accepted_in_round"

    penalty._activation_state = decision
    penalty._round_decision = decision
    penalty._round_decision_reason = reason
    penalty._round_mean_cosine = mean_cosine
    penalty._round_negative_fraction = negative_fraction
    penalty._round_trace_length = trace_length
    penalty._round_mean_residual = mean_residual
    penalty._latest_residual = observed_residuals[-1] if observed_residuals else None
    penalty._latest_dual = observed_duals[-1] if observed_duals else None
    penalty._latest_feedback_rho = observed_feedback_rhos[-1] if observed_feedback_rhos else None
    penalty._latest_cosine = observed_cosines[-1] if observed_cosines else None
    penalty._latest_penalty_value = (
        observed_penalty_values[-1] if observed_penalty_values else None
    )
    penalty._latest_effective_coeff = (
        observed_next_coeffs[-1]
        if observed_next_coeffs
        else (observed_coeffs[-1] if observed_coeffs else getattr(penalty, "_base_coeff", None))
    )
    penalty._latest_scale_multiplier = observed_scales[-1] if observed_scales else None
    penalty._final_satisfied = final_satisfied

    return {
        "penalty_id": getattr(penalty, "_penalty_id", None),
        "description": penalty.describe(getattr(penalty, "column_names", None)),
        "family": _penalty_family(penalty),
        "semantic_family": _semantic_penalty_family(penalty),
        "state": _get_penalty_state(penalty),
        "decision": decision,
        "decision_reason": reason,
        "is_good": is_good,
        "is_accepted": final_satisfied,
        "final_satisfied": final_satisfied,
        "mean_residual": mean_residual,
        "mean_cosine": mean_cosine,
        "mean_cosine_ema": mean_cosine_ema,
        "negative_cosine_fraction": negative_fraction,
        "trace_length": trace_length,
        "latest_residual": getattr(penalty, "_latest_residual", None),
        "latest_dual": getattr(penalty, "_latest_dual", None),
        "latest_feedback_rho": getattr(penalty, "_latest_feedback_rho", None),
        "mean_relative_improvement": _mean_optional([*observed_relative_improvements]),
        "latest_cosine": getattr(penalty, "_latest_cosine", None),
        "penalty_value": getattr(penalty, "_latest_penalty_value", None),
        "mean_effective_coeff": _mean_optional([*(observed_next_coeffs or observed_coeffs)]),
        "latest_effective_coeff": getattr(penalty, "_latest_effective_coeff", None),
        "latest_scale_multiplier": getattr(penalty, "_latest_scale_multiplier", None),
    }


def _summarize_round_penalty_outcomes(
    penalties: List[Any],
    ground_truth: np.ndarray,
    candidate_graph: np.ndarray,
    learner_obj: StructureLearner,
    round_num: int,
) -> dict[str, Any]:
    traces = _extract_round_penalty_optimizer_traces(learner_obj, round_num)
    groups: dict[str, list[dict[str, Any]]] = {
        "good_accepted": [],
        "good_rejected_by_data": [],
        "bad_accepted": [],
        "bad_rejected_by_data": [],
    }
    for penalty in penalties:
        is_good = bool(penalty.is_satisfied(ground_truth))
        raw_penalty_id = getattr(penalty, "_penalty_id", None)
        penalty_id = raw_penalty_id if isinstance(raw_penalty_id, str) else None
        entry = _finalize_round_penalty_decisions(
            penalty,
            candidate_graph=candidate_graph,
            round_trace=traces.get(penalty_id) if penalty_id is not None else None,
            is_good=is_good,
        )

        decision = entry["decision"]
        if is_good and decision == "accepted":
            bucket = "good_accepted"
        elif is_good:
            bucket = "good_rejected_by_data"
        elif decision == "accepted":
            bucket = "bad_accepted"
        else:
            bucket = "bad_rejected_by_data"
        groups[bucket].append(entry)

    return {
        "n_round_penalties": len(penalties),
        "decision_counts": {
            "accepted": sum(len(groups[key]) for key in ("good_accepted", "bad_accepted")),
            "rejected_by_data": sum(
                len(groups[key]) for key in ("good_rejected_by_data", "bad_rejected_by_data")
            ),
        },
        "counts": {key: len(value) for key, value in groups.items()},
        "trace_lengths": {
            str(getattr(penalty, "_penalty_id", "")): getattr(penalty, "_round_trace_length", 0)
            for penalty in penalties
            if getattr(penalty, "_penalty_id", None) is not None
        },
        **groups,
    }


def _summarize_historical_round_decisions(
    penalties: List[Any],
    ground_truth: np.ndarray,
) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = {
        "good_accepted": [],
        "good_rejected_by_data": [],
        "bad_accepted": [],
        "bad_rejected_by_data": [],
    }
    for penalty in penalties:
        decision = getattr(penalty, "_round_decision", None)
        if decision not in {"accepted", "rejected_by_data"}:
            continue
        is_good = bool(penalty.is_satisfied(ground_truth))
        entry = {
            "penalty_id": getattr(penalty, "_penalty_id", None),
            "description": penalty.describe(getattr(penalty, "column_names", None)),
            "family": _penalty_family(penalty),
            "semantic_family": _semantic_penalty_family(penalty),
            "state": _get_penalty_state(penalty),
            "decision": decision,
            "decision_reason": getattr(penalty, "_round_decision_reason", None),
            "is_good": is_good,
            "is_accepted": bool(getattr(penalty, "_final_satisfied", False)),
            "final_satisfied": getattr(penalty, "_final_satisfied", None),
            "mean_residual": getattr(penalty, "_round_mean_residual", None),
            "mean_cosine": getattr(penalty, "_round_mean_cosine", None),
            "negative_cosine_fraction": getattr(penalty, "_round_negative_fraction", None),
            "trace_length": getattr(penalty, "_round_trace_length", 0),
            "latest_residual": getattr(penalty, "_latest_residual", None),
            "latest_dual": getattr(penalty, "_latest_dual", None),
            "latest_feedback_rho": getattr(penalty, "_latest_feedback_rho", None),
            "latest_cosine": getattr(penalty, "_latest_cosine", None),
            "penalty_value": getattr(penalty, "_latest_penalty_value", None),
            "latest_effective_coeff": getattr(penalty, "_latest_effective_coeff", None),
            "latest_scale_multiplier": getattr(penalty, "_latest_scale_multiplier", None),
        }
        if is_good and decision == "accepted":
            bucket = "good_accepted"
        elif is_good:
            bucket = "good_rejected_by_data"
        elif decision == "accepted":
            bucket = "bad_accepted"
        else:
            bucket = "bad_rejected_by_data"
        groups[bucket].append(entry)

    return {
        "decision_counts": {
            "accepted": sum(len(groups[key]) for key in ("good_accepted", "bad_accepted")),
            "rejected_by_data": sum(
                len(groups[key]) for key in ("good_rejected_by_data", "bad_rejected_by_data")
            ),
        },
        "counts": {key: len(value) for key, value in groups.items()},
        **groups,
    }


def _print_round_penalty_outcomes(label: str, summary: dict[str, Any]) -> None:
    counts = summary.get("counts", {}) if isinstance(summary, dict) else {}
    if not isinstance(counts, dict):
        counts = {}
    decisions = summary.get("decision_counts", {}) if isinstance(summary, dict) else {}
    if not isinstance(decisions, dict):
        decisions = {}
    print(
        f"  {label}: "
        f"accepted={decisions.get('accepted', 0)}, "
        f"rejected_by_data={decisions.get('rejected_by_data', 0)}, "
        f"good_accept={counts.get('good_accepted', 0)}, "
        f"good_reject={counts.get('good_rejected_by_data', 0)}, "
        f"bad_accept={counts.get('bad_accepted', 0)}, "
        f"bad_reject={counts.get('bad_rejected_by_data', 0)}"
    )
    for bucket in (
        "good_rejected_by_data",
        "bad_accepted",
        "good_accepted",
        "bad_rejected_by_data",
    ):
        items = summary.get(bucket, []) if isinstance(summary, dict) else []
        if not isinstance(items, list) or not items:
            continue
        print(f"    {bucket}:")
        for item in items[:5]:
            if not isinstance(item, dict):
                continue
            print(
                "      - "
                f"{item.get('description')} "
                f"[state={item.get('state')}, "
                f"decision={item.get('decision')}, "
                f"mean_res={item.get('mean_residual')}, "
                f"mean_cos={item.get('mean_cosine')}, "
                f"neg_frac={item.get('negative_cosine_fraction')}]"
            )


class FeedbackAccumulator:
    def __init__(self, expert: BaseExpert):
        self._expert = expert
        self.explanations: List[Any] = []
        self.penalties: List[Any] = []
        self.feedback_descriptions: List[str] = []
        self._seen_penalty_keys: set[PenaltyKey] = set()
        self._reviewed_pairs: set[NodePair] = set()
        self._reviewed_cluster_pairs: set[ClusterPair] = set()
        self._reviewed_path_chains: set[PathChain] = set()

    def snapshot_review_state(
        self,
    ) -> tuple[set[NodePair], set[ClusterPair], set[PathChain]]:
        return (
            set(self._reviewed_pairs),
            set(self._reviewed_cluster_pairs),
            set(self._reviewed_path_chains),
        )

    @staticmethod
    def _pairs_as_tuples(pairs: set[NodePair]) -> set[tuple[int, int]]:
        return {pair.as_tuple() for pair in pairs}

    @staticmethod
    def _cluster_pairs_as_tuples(
        cluster_pairs: set[ClusterPair],
    ) -> set[tuple[tuple[int, ...], tuple[int, ...]]]:
        return {cluster_pair.as_tuple() for cluster_pair in cluster_pairs}

    @staticmethod
    def _path_chains_as_tuples(
        path_chains: set[PathChain],
    ) -> set[tuple[int, tuple[int, ...], int]]:
        return {path_chain.as_tuple() for path_chain in path_chains}

    def build_excluded_pairs(
        self,
        reviewed_pairs: set[NodePair],
    ) -> set[tuple[int, int]]:
        return self._pairs_as_tuples(reviewed_pairs)

    def build_excluded_cluster_pairs(
        self,
        reviewed_cluster_pairs: set[ClusterPair],
    ) -> set[tuple[tuple[int, ...], tuple[int, ...]]]:
        return self._cluster_pairs_as_tuples(reviewed_cluster_pairs)

    def build_excluded_path_chains(
        self,
        reviewed_path_chains: set[PathChain],
    ) -> set[tuple[int, tuple[int, ...], int]]:
        return self._path_chains_as_tuples(reviewed_path_chains)

    @staticmethod
    def mark_reviewed(
        penalties: List[Any],
        reviewed_pairs: set[NodePair],
        reviewed_cluster_pairs: set[ClusterPair],
        reviewed_path_chains: set[PathChain],
    ) -> None:
        for penalty in penalties:
            pairs = getattr(penalty, "pairs", None)
            if pairs:
                reviewed_pairs.update(NodePair.from_any(pair) for pair in pairs)

            source_cluster = getattr(penalty, "source_cluster", None)
            target_cluster = getattr(penalty, "target_cluster", None)
            if source_cluster is not None and target_cluster is not None:
                reviewed_cluster_pairs.add(
                    ClusterPair.from_any(source_cluster, target_cluster)
                )

            mediators = getattr(penalty, "mediators", None)
            source = getattr(penalty, "source", None)
            target = getattr(penalty, "target", None)
            if mediators is not None and source is not None and target is not None:
                reviewed_path_chains.add(
                    PathChain.from_any(source, mediators, target)
                )

    def commit_review_state(
        self,
        reviewed_pairs: set[NodePair],
        reviewed_cluster_pairs: set[ClusterPair],
        reviewed_path_chains: set[PathChain],
    ) -> None:
        self._reviewed_pairs.update(reviewed_pairs)
        self._reviewed_cluster_pairs.update(reviewed_cluster_pairs)
        self._reviewed_path_chains.update(reviewed_path_chains)

    def add_round_feedback(
        self,
        new_explanations: List[Any],
        new_penalties: List[Any],
        round_num: int,
    ) -> tuple[List[Any], int, int]:
        self.explanations.extend(new_explanations)

        added_penalties: List[Any] = []
        n_added = 0
        col_names = getattr(self._expert, "column_names", None)
        for penalty in new_penalties:
            key = PenaltyKey.from_penalty(penalty)
            if key in self._seen_penalty_keys:
                continue

            self._seen_penalty_keys.add(key)
            penalty._penalty_id = key.as_stable_id()
            penalty._round = round_num
            penalty._activation_state = "proposed"
            penalty._activation_count = 0
            penalty._blocked_rounds = 0
            penalty._unsupported_rounds = 0
            penalty._latest_cosine = None
            penalty._latest_penalty_value = None
            penalty._latest_effective_coeff = penalty.coeff
            penalty._latest_scale_multiplier = 1.0
            penalty._cosine_ema = None
            penalty._base_coeff = penalty.coeff
            penalty._round_mean_cosine = None
            penalty._round_negative_fraction = None
            penalty._round_trace_length = 0
            penalty._round_mean_residual = None
            penalty._round_decision = None
            penalty._round_decision_reason = None
            penalty._final_satisfied = None
            penalty._latest_residual = None
            penalty._latest_dual = None
            penalty._latest_feedback_rho = None
            self.penalties.append(penalty)
            added_penalties.append(penalty)
            self.feedback_descriptions.append(penalty.describe(col_names))
            n_added += 1

        n_skipped = len(new_penalties) - n_added
        return added_penalties, n_added, n_skipped

def explanatory_causal_discovery(
    data: DataFrame,
    learner: StructureLearner,
    expert: BaseExpert,
    ground_truth: np.ndarray,
    dataset_name: str = "",
    n_rounds: int = 5,
    k: int = 3,
    active_penalty_window: int | None = None,
    filter_satisfied_penalties: bool = False,
    activation_mode: str = "legacy",
    **kwargs,
) -> ExperimentResult:
    """Causal discovery with iterative expert feedback and evaluation.

    1. Learn an initial graph from data alone (``learner.fit``) and
       evaluate against the ground truth.
     2. In a loop for *n_rounds* iterations:
       a. Query the expert *k* times, each time receiving a single
          piece of feedback.
         b. Record the new explanations and penalties for reporting.
         c. Re-train with only that round's fresh explanations and penalties.
       d. Evaluate the updated graph against the ground truth.

    Parameters
    ----------
    data : DataFrame
        Observational dataset.
    learner : StructureLearner
        Structure-learning algorithm (e.g. DAGMA).
    expert : Expert
        Domain expert (or simulated oracle) that reviews graphs.
    ground_truth : np.ndarray
        Binary adjacency matrix of the true causal graph.
    dataset_name : str
        Human-readable dataset identifier (stored in results).
    n_rounds : int
        Number of expert-interaction rounds (default 5).
    k : int
        Number of queries to the expert per round (default 3).
    active_penalty_window : int or None
        If set, only the most recent ``active_penalty_window`` penalties
        from the current round are passed into the learner. ``None`` means
        use all newly added penalties from that round. Applied **after**
        satisfied-penalty filtering when ``filter_satisfied_penalties`` is
        enabled.
    filter_satisfied_penalties : bool
        When ``True``, penalties that are already satisfied on the
        current graph are removed before injection.  New penalties
        from the current round are always included regardless.
        The sliding window (if any) is applied **after** filtering,
        so the window budget is spent entirely on unsatisfied
        constraints.  Default ``False``.
    activation_mode : {"legacy", "family_conflict_aware", "cumulative_acceptance"}
        Strategy used to choose which newly introduced penalties are active
        in each round. ``"legacy"`` preserves filter / optional-window
        behavior. ``"family_conflict_aware"`` applies the same semantic
        conflict checks, but only within the current round's penalties.
        ``"cumulative_acceptance"`` carries forward all historically
        accepted penalties, excludes historically rejected penalties, and
        can optionally filter already satisfied penalties out of active
        optimization while keeping them in tracked history.
    **kwargs
        Extra keyword arguments forwarded to
        ``learner.fit_with_explanations`` (e.g. ``normalize_penalties``).

    Returns
    -------
    ExperimentResult
        Full experiment results including per-round metrics.
    """
    # Allow passing a learner factory (callable) or an instantiated learner.
    if callable(learner):
        learner_obj = learner()
    else:
        learner_obj = learner

    if activation_mode not in VALID_ACTIVATION_MODES:
        raise ValueError(
            f"activation_mode must be one of {sorted(VALID_ACTIVATION_MODES)}, got {activation_mode!r}."
        )

    result = ExperimentResult(
        dataset=dataset_name,
        learner_class=type(learner_obj).__name__,
        expert_class=type(expert).__name__,
        n_rounds=n_rounds,
        k=k,
        ground_truth_adj=ground_truth,
        extra_kwargs={
            "active_penalty_window": str(active_penalty_window),
            "filter_satisfied_penalties": str(filter_satisfied_penalties),
            "activation_mode": activation_mode,
            **{k_: str(v) for k_, v in kwargs.items()},
        },
    )

    # ---- Step 1: data-driven structure learning --------------------------
    print("Step 1: Learning initial graph from data...")
    learner_obj.fit(data)

    m0 = compute_metrics(learner_obj.graph, ground_truth)
    thresholded_nll, raw_nll = _compute_round_nlls(learner_obj, data)
    result.rounds.append(RoundResult(round=0, metrics=m0,
                                     graph=learner_obj.graph.copy(),
                                     thresholded_nll=thresholded_nll,
                                     raw_nll=raw_nll))
    print("\n  Data-only evaluation:")
    print_metrics(learner_obj.graph, ground_truth)

    # ---- Step 2: iterative expert refinement -----------------------------
    # Keep historical feedback for reporting, but optimize only the current
    # round's newly introduced explanations and penalties.
    feedback_state = FeedbackAccumulator(expert=expert)


    for i in range(1, n_rounds + 1):
        print(f"\n--- Expert round {i}/{n_rounds} ---")

        new_explanations = []
        new_penalties = []
        # In the following loop, we query the expert. If it has no explanation
        # or penalty left to say, we exit the loop.
        reviewed_pairs, reviewed_cluster_pairs, reviewed_path_chains = (
            feedback_state.snapshot_review_state()
        )
        received = 0
        attempts = 0
        max_attempts = max(k * 10, 10)
        while received < k and attempts < max_attempts:
            attempts += 1
            feedback = expert.review(
                learner_obj.graph,
                excluded_pairs=feedback_state.build_excluded_pairs(reviewed_pairs),
                excluded_cluster_pairs=feedback_state.build_excluded_cluster_pairs(
                    reviewed_cluster_pairs
                ),
                excluded_path_chains=feedback_state.build_excluded_path_chains(
                    reviewed_path_chains
                ),
            )
            if not feedback.penalties and not feedback.explanations:
                # The expert has no unseen feedback left to provide.
                break
            new_explanations.extend(feedback.explanations)
            new_penalties.extend(feedback.penalties)
            received += 1
            # Update reviewed_pairs within the round so subsequent
            # queries in the same round also skip freshly reviewed pairs
            feedback_state.mark_reviewed(
                feedback.penalties,
                reviewed_pairs=reviewed_pairs,
                reviewed_cluster_pairs=reviewed_cluster_pairs,
                reviewed_path_chains=reviewed_path_chains,
            )


        # Persist within-round discoveries to cross-round tracking set
        feedback_state.commit_review_state(
            reviewed_pairs,
            reviewed_cluster_pairs,
            reviewed_path_chains,
        )

        added_penalties, n_added, n_skipped = feedback_state.add_round_feedback(
            new_explanations,
            new_penalties,
            round_num=i,
        )
        n_expl = len(feedback_state.explanations)
        n_pen = len(feedback_state.penalties)
        print(f"  Expert provided {len(new_explanations)} new explanation(s) "
              f"and {len(new_penalties)} new penalty/ies "
              f"({n_added} added, {n_skipped} duplicate(s) skipped).")
        print(f"  Cumulative: {n_expl} explanation(s), {n_pen} penalty/ies.")

        if len(new_explanations) == 0 and n_added == 0:
            print("  No new usable feedback this round -- stopping early.")
            break

        penalties_for_activation = (
            feedback_state.penalties
            if activation_mode == "cumulative_acceptance"
            else added_penalties
        )
        active_penalties, activation_summary = _select_active_penalties(
            penalties=penalties_for_activation,
            current_graph=(
                learner_obj.graph if hasattr(learner_obj, 'graph') else None
            ),
            current_round=i,
            active_penalty_window=active_penalty_window,
            filter_satisfied_penalties=filter_satisfied_penalties,
            activation_mode=activation_mode,
        )
        n_satisfied_skipped = int(activation_summary.get("n_satisfied_filtered", 0))
        if filter_satisfied_penalties and n_satisfied_skipped:
            print(
                f"  Satisfaction filter: {n_satisfied_skipped} already "
                f"satisfied -> removed from the active set."
            )
        if activation_mode in {"family_conflict_aware", "cumulative_acceptance"} and active_penalty_window is not None:
            print(f"  {activation_mode} ignores active_penalty_window by design.")

        n_active_pen = len(active_penalties)
        print(
            f"  Active penalties for optimization: {n_active_pen} "
            f"/ {n_added} new ({n_pen} cumulative tracked)."
        )
        print(f"  Activation mode: {activation_mode}")
        print(f"  Activation states: {activation_summary.get('state_summary', {}).get('states', {})}")
        if activation_mode == "cumulative_acceptance":
            print(
                "  Activation history: "
                f"accepted_history={int(activation_summary.get('n_history_accepted', 0))}, "
                f"rejected_history={int(activation_summary.get('n_history_rejected', 0))}, "
                f"new_this_round={int(activation_summary.get('n_new', 0))}, "
                f"deferred_history={int(activation_summary.get('n_deferred_history', 0))}"
            )

        # Here, we fit the model WITH THE EXPLANATIONS AND PENALTIES.
        learner_obj.fit_with_explanations(
            data,
            explanations=new_explanations or None,
            penalties=active_penalties or None,
            **kwargs,
        )

        diagnostic_graph = getattr(learner_obj, "W_est_raw", None)
        diagnostic_representation = "raw_weighted"
        if diagnostic_graph is None:
            diagnostic_graph = learner_obj.graph
            diagnostic_representation = "binary_graph"
        mi = compute_metrics(learner_obj.graph, ground_truth)
        thresholded_nll, raw_nll = _compute_round_nlls(learner_obj, data)

        # -- Penalty satisfaction tracking ---------------------------------
        W_est = learner_obj.graph
        new_round_penalties = list(added_penalties)
        new_sat = sum(p.is_satisfied(W_est) for p in new_round_penalties)
        cum_sat = sum(p.is_satisfied(W_est) for p in feedback_state.penalties)
        n_new = len(new_round_penalties)
        n_cum = len(feedback_state.penalties)
        print(f"  Feedback satisfied: {new_sat}/{n_new} new, "
              f"{cum_sat}/{n_cum} cumulative")

        new_penalty_diagnostics = _summarize_round_penalty_outcomes(
            new_round_penalties,
            ground_truth,
            diagnostic_graph,
            learner_obj,
            i,
        )
        cumulative_penalty_diagnostics = _summarize_historical_round_decisions(
            feedback_state.penalties,
            ground_truth,
        )
        print(f"  Penalty diagnostics ({diagnostic_representation}):")
        _print_round_penalty_outcomes("new", new_penalty_diagnostics)
        _print_round_penalty_outcomes("historical", cumulative_penalty_diagnostics)

        result.rounds.append(
            RoundResult(round=i, metrics=mi,
                        n_explanations=len(new_explanations),
                        n_penalties=n_added,
                        active_penalties=n_active_pen,
                        cumulative_penalties=n_pen,
                        new_penalties_satisfied=new_sat,
                        cumulative_penalties_satisfied=cum_sat,
                        thresholded_nll=thresholded_nll,
                        raw_nll=raw_nll,
                        feedback_diagnostics={
                            "representation": diagnostic_representation,
                            "new": new_penalty_diagnostics,
                            "historical": cumulative_penalty_diagnostics,
                        },
                        graph=learner_obj.graph.copy(),
                        feedback_descriptions=list(feedback_state.feedback_descriptions))
        )
        print(f"\n  Round {i} evaluation:")
        print_metrics(learner_obj.graph, ground_truth)

    result.final_graph = learner_obj.graph
    result.feedback_acceptance_summary = compute_feedback_acceptance_summary(
        penalties=feedback_state.penalties,
        ground_truth=ground_truth,
        final_graph=learner_obj.graph,
        thresholded_graph=getattr(learner_obj, "W_est", None),
        raw_graph=getattr(learner_obj, "W_est_raw", None),
    )
    result.feedback_acceptance_summary["likelihood"] = _build_likelihood_summary(
        result.rounds
    )
    result.feedback_acceptance_summary["gradient_alignment"] = _build_gradient_alignment_summary(
        getattr(learner_obj, "loss_history", [])
    )
    result.feedback_acceptance_summary["round_local_decisions"] = _summarize_historical_round_decisions(
        feedback_state.penalties,
        ground_truth,
    )
    result.feedback_acceptance_summary["activation"] = {
        "mode": activation_mode,
        "final_state_summary": _summarize_penalty_states(feedback_state.penalties),
    }
    return result


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    DATASET = "ER2_mlp_50"
    LEARNER_NAME = "dagma_nll" #"notears_alm"  # Default experiment learner for this script entrypoint.
    LEARNER_VARIANT = "linear"  # The first ALM implementation only supports the linear path.
    EXPERT_TYPE = "oracle"  # "oracle" or "configurable"
    FEEDBACK_PLAN_PATH: str | None = os.path.join(
        Path(__file__).resolve().parent.parent,
        "configs",
        "feedback_plan_neuropathic.json",
    )
    NUM_SAMPLES: int = 1000  # Number of observational samples generated/loaded for this run.
    RANDOM_SEED: int = 34  # Seed controlling synthetic graph generation, noise sampling, and data shuffling.
    EXPLANATIONS_PER_ROUND = 5
    NUM_ROUNDS = 5
    SYNTHETIC_CONFIG = None  # Optional custom synthetic SCM config; None means use the preset named by DATASET.
    ORACLE_ERROR_RATE: float = 0.0 # 0.1  # Structural mismatch rate for the expert's believed graph versus ground truth.
    ORACLE_PENALTY_COEFF: float = 2  # Strength assigned to each feedback-derived penalty constraint.
    ORACLE_MIN_PATH_LENGTH: int = 1  # Minimum path length the oracle is allowed to talk about.
    ORACLE_MAX_PATH_LENGTH: int = 1  # Maximum path length the oracle is allowed to talk about.
    ORACLE_ALLOW_NO_CAUSAL_EFFECT: bool = True  # Whether the oracle may answer that no causal effect/path exists.
    ORACLE_FEEDBACK_MODE: str = "binary"  # Type of oracle feedback: binary edge/path feedback versus richer modes.
    ORACLE_MAX_MEDIATORS: int = 0  # Maximum number of mediators considered in mediator/path-style feedback.
    ORACLE_POSITIVE_TAU: float = 0.4  # Minimum total-effect magnitude required for missing-effect binary feedback.
    ORACLE_POSITIVE_ALPHA = 0.5
    ORACLE_NO_EFFECT_TAU: float = 0.0  # Maximum tolerated total-effect magnitude for spurious-effect binary feedback.
    ORACLE_NO_EFFECT_ALPHA: float = 0.5 #40.0  # Softplus sharpness for no-effect hinge penalties.
    ORACLE_PATH_MIN_SEGMENT_LENGTH: int = 1  # Minimum length allowed for each segment in decomposed path feedback.
    ORACLE_PATH_MAX_SEGMENT_LENGTH: int = 1  # Maximum length allowed for each segment in decomposed path feedback.
    ORACLE_PATH_TAU: float = 0.8  # Satisfaction threshold used by path-style penalties.
    ORACLE_PATH_FORBID_DIRECT_EDGE: bool | None = False  # If True, path feedback excludes direct edges; False allows them.
    ORACLE_PATH_DIRECT_EDGE_BETA: float = 3.0  # Extra weight/shape parameter for direct-edge handling in path feedback.
    NOTEARS_USE_COSINE_WEIGHTING: bool = False  # Disable cosine-based penalty coefficient rescaling in the base NOTEARS feedback path.
    ACTIVE_PENALTY_WINDOW: int | None = None  # Use only the most recent N penalties; None means use all accumulated penalties.
    FILTER_SATISFIED_PENALTIES: bool = False  # Drop penalties already satisfied by the current graph before optimization.
    ACTIVATION_MODE: str = "legacy" #"cumulative_acceptance" #"legacy"  # Optional penalty-activation policy: legacy, conflict-aware, or cumulative accepted-history activation.
    DAGMA_NLL_LAMBDA1: float = 0.4  # Base sparsity weight; also the initial lambda1 used by the LOGLL continuation schedule.
    NOTEARS_WARMSTART_ITER: int = 30  # Optional LS+L1 NOTEARS warm-start outer iterations before the NLL+MCP data-only fit.
    NOTEARS_WARMSTART_LR: float | None = 0.01  # Learning rate used by the LS+L1 NOTEARS warm-start stage.
    NOTEARS_WARMSTART_LAMBDA1: float = 0.05  # L1 sparsity weight used by the LS+L1 NOTEARS warm-start stage.
    NOTEARS_GAMMA: float = 0.2  # Shape parameter for the quasi-MCP sparsity penalty used by NOTEARS.
    LOGLL_CONTINUATION_ENABLED: bool = True  # Whether to repeat main LOGLL solves with shrinking lambda1 and gamma after warm-start.
    NOTEARS_LOGLL_CONTINUATION_SHRINK: float = 0.8  # Multiplicative shrink factor applied to lambda1 and gamma after each improving LOGLL solve.
    LOGLL_CONTINUATION_MAX_STEPS: int | None = 25  # Maximum number of repeated main LOGLL solves after warm-start.
    NOTEARS_LOGLL_CONTINUATION_MIN_LAMBDA1: float | None = None  # Optional lower bound for the continuation schedule on lambda1.
    NOTEARS_LOGLL_CONTINUATION_MIN_GAMMA: float | None = None  # Optional lower bound for the continuation schedule on MCP gamma.
    NOTEARS_MAIN_ITER_DATA_ONLY: int = 5  # Legacy alias currently mapped to DAGMA_NLL's T_data_only.
    NOTEARS_MAIN_ITER_FEEDBACK: int = 5  # Legacy alias currently mapped to DAGMA_NLL's T_feedback.
    DAGMA_NLL_T_DATA_ONLY: int = 5  # Number of DAGMA continuation stages for data-only NLL fitting.
    DAGMA_NLL_T_FEEDBACK: int = 5  # Number of DAGMA continuation stages for feedback-constrained refits.
    DAGMA_NLL_S: list[float] = [1.0, 0.9, 0.8, 0.7, 0.6]  # DAGMA M-matrix schedule.
    DAGMA_NLL_S_FEEDBACK: list[float] | None = None #[1.0, 1, 1, 1, 1]  # Optional feedback-specific DAGMA M-matrix schedule.
    DAGMA_NLL_MU_INIT: float = 1.0  # Initial DAGMA continuation weight.
    DAGMA_NLL_MU_FACTOR: float = 0.1  # Multiplicative decay applied to mu after each DAGMA stage.
    DAGMA_NLL_WARM_ITER: int = int(3e4)  # Inner optimization budget for non-final DAGMA stages.
    DAGMA_NLL_MAX_ITER: int = int(6e4)  # Inner optimization budget for the final DAGMA stage.
    DAGMA_NLL_WARM_ITER_FEEDBACK: int | None = int(1000)  # Optional feedback-specific warm-stage inner budget.
    DAGMA_NLL_MAX_ITER_FEEDBACK: int | None = int(1000)  # Optional feedback-specific final-stage inner budget.
    DAGMA_NLL_CHECKPOINT: int = 1000  # Logging / convergence checkpoint interval for DAGMA_NLL inner optimization.
    DAGMA_NLL_BETA_1: float = 0.99  # Adam beta_1 copied from the base DAGMA optimizer.
    DAGMA_NLL_BETA_2: float = 0.999  # Adam beta_2 copied from the base DAGMA optimizer.
    NOTEARS_EPS_LOSS: float = 1e-5  # Early-stopping tolerance for NOTEARS outer-loop loss changes.
    FEEDBACK_LR: float | None = 0.001 # 0.005  # Learning rate used by the NOTEARS family during feedback-constrained refits.
    LAMBDA1_FEEDBACK: float | None = 0.4 # 0.3 # 0.02 #0.003 #0.4  # L1 sparsity weight used by the NOTEARS family during feedback-constrained refits.
    FEEDBACK_ALM_INIT_RHO: float = 0.8  # Initial feedback ALM penalty weight.
    FEEDBACK_ALM_RHO_SCALE: float = 2.0  # Multiplicative growth factor for feedback ALM rho.
    FEEDBACK_ALM_RHO_MAX: float = 1e6  # Upper cap for feedback ALM rho escalation.
    FEEDBACK_ALM_WARMUP: int = 2  # Number of outer iterations before ALM rejection is allowed.
    FEEDBACK_ALM_REJECT_PATIENCE: int = 3  # Consecutive stagnation iterations before a penalty can be rejected.
    FEEDBACK_ALM_MIN_IMPROVEMENT: float = 0.05  # Minimum relative residual improvement required to avoid stagnation.
    FEEDBACK_ALM_RESIDUAL_TOL: float = 1e-3  # Residual threshold treated as satisfied in the ALM learner.
    FEEDBACK_ALM_DUAL_CAP: float = 1e4  # Dual threshold above which persistent infeasibility can trigger rejection.
    DATA_STANDARDIZE: bool = False #ctivate/Disable standardization.
    DATA_STANDARDIZE_MODE: str | None = "standardize"  # Optional override: 'none', 'center', or 'standardize'.
    NORM_PENALTIES: bool = False  # Whether to normalize penalty contributions before passing them to the learner.
    OUTPUT_DIR = Path(__file__).resolve().parent.parent / "results"

    # Load data
    synthetic_cfg = SYNTHETIC_CONFIG if EXPERT_TYPE == "oracle" else None
    learner_name_normalized = LEARNER_NAME.lower()
    data_standardize = DATA_STANDARDIZE
    data_standardize_mode = DATA_STANDARDIZE_MODE
    effective_data_preprocess = (
        data_standardize_mode.strip().lower()
        if data_standardize_mode is not None
        else ("standardize" if data_standardize else "none")
    )

    data, ground_truth_dict = load_data(
        DATASET,
        synthetic_config=synthetic_cfg,
        num_samples=NUM_SAMPLES,
        seed=RANDOM_SEED,
        standardize=data_standardize,
        standardize_mode=data_standardize_mode,
    )
    preprocess_descriptions = {
        "none": "none",
        "center": "center-only (zero mean, original scale)",
        "standardize": "full standardization (zero mean, unit variance)",
    }
    print(f"Data preprocessing mode: {preprocess_descriptions[effective_data_preprocess]}")
    columns = list(data.columns)
    gt_adj = ground_truth_to_adjacency(ground_truth_dict, columns)

    # Set up learner and expert
    from factories.LearnerFactory import create_learner
    learner = create_learner(
        LEARNER_NAME,
        variant=LEARNER_VARIANT,
        verbose=True,
        lambda1=DAGMA_NLL_LAMBDA1,
        warmstart_iter=NOTEARS_WARMSTART_ITER,
        warmstart_lr=NOTEARS_WARMSTART_LR,
        warmstart_lambda1=NOTEARS_WARMSTART_LAMBDA1,
        gamma=NOTEARS_GAMMA,
        use_cosine_weighting=NOTEARS_USE_COSINE_WEIGHTING,
        logll_continuation_enabled=LOGLL_CONTINUATION_ENABLED,
        logll_continuation_shrink=NOTEARS_LOGLL_CONTINUATION_SHRINK,
        logll_continuation_max_steps=LOGLL_CONTINUATION_MAX_STEPS,
        logll_continuation_min_lambda1=NOTEARS_LOGLL_CONTINUATION_MIN_LAMBDA1,
        logll_continuation_min_gamma=NOTEARS_LOGLL_CONTINUATION_MIN_GAMMA,
        T_data_only=DAGMA_NLL_T_DATA_ONLY,
        T_feedback=DAGMA_NLL_T_FEEDBACK,
        s=DAGMA_NLL_S,
        s_feedback=DAGMA_NLL_S_FEEDBACK,
        mu_init=DAGMA_NLL_MU_INIT,
        mu_factor=DAGMA_NLL_MU_FACTOR,
        warm_iter=DAGMA_NLL_WARM_ITER,
        max_iter=DAGMA_NLL_MAX_ITER,
        warm_iter_feedback=DAGMA_NLL_WARM_ITER_FEEDBACK,
        max_iter_feedback=DAGMA_NLL_MAX_ITER_FEEDBACK,
        checkpoint=DAGMA_NLL_CHECKPOINT,
        beta_1=DAGMA_NLL_BETA_1,
        beta_2=DAGMA_NLL_BETA_2,
        main_iter_data_only=NOTEARS_MAIN_ITER_DATA_ONLY,
        main_iter_feedback=NOTEARS_MAIN_ITER_FEEDBACK,
        eps_loss=NOTEARS_EPS_LOSS,
        feedback_lr=FEEDBACK_LR,
        lambda1_feedback=LAMBDA1_FEEDBACK,
        feedback_alm_init_rho=FEEDBACK_ALM_INIT_RHO,
        feedback_alm_rho_scale=FEEDBACK_ALM_RHO_SCALE,
        feedback_alm_rho_max=FEEDBACK_ALM_RHO_MAX,
        feedback_alm_warmup=FEEDBACK_ALM_WARMUP,
        feedback_alm_reject_patience=FEEDBACK_ALM_REJECT_PATIENCE,
        feedback_alm_min_improvement=FEEDBACK_ALM_MIN_IMPROVEMENT,
        feedback_alm_residual_tol=FEEDBACK_ALM_RESIDUAL_TOL,
        feedback_alm_dual_cap=FEEDBACK_ALM_DUAL_CAP,
    )
    expert: BaseExpert
    if EXPERT_TYPE == "configurable":
        if FEEDBACK_PLAN_PATH is None:
            raise ValueError(
                "Set FEEDBACK_PLAN_PATH when EXPERT_TYPE='configurable'."
            )
        feedback_plan_file = Path(FEEDBACK_PLAN_PATH)
        if not feedback_plan_file.is_absolute():
            feedback_plan_file = Path(__file__).resolve().parent.parent / feedback_plan_file
        with open(feedback_plan_file, "r", encoding="utf-8") as fp:
            feedback_plan = json.load(fp)
        if not isinstance(feedback_plan, list):
            raise ValueError("Feedback plan JSON must be a list of feedback items.")
        expert = ConfigurableExpert(
            feedback_plan=feedback_plan,
            loop=False,
            debug=True,
            column_names=columns,
        )
    else:
        expert = Expert(
            ground_truth=gt_adj,
            debug=True,
            column_names=columns,
            ground_truth_weights=ground_truth_dict.get("weight_matrix"),
            error_rate=ORACLE_ERROR_RATE,
            penalty_coeff=ORACLE_PENALTY_COEFF,
            min_path_length=ORACLE_MIN_PATH_LENGTH,
            max_path_length=ORACLE_MAX_PATH_LENGTH,
            allow_no_causal_effect=ORACLE_ALLOW_NO_CAUSAL_EFFECT,
            feedback_mode=ORACLE_FEEDBACK_MODE,
            max_mediators=ORACLE_MAX_MEDIATORS,
            positive_tau=ORACLE_POSITIVE_TAU,
            no_effect_tau=ORACLE_NO_EFFECT_TAU,
            no_effect_alpha=ORACLE_NO_EFFECT_ALPHA,
            positive_alpha=ORACLE_POSITIVE_ALPHA,
            path_min_segment_length=ORACLE_PATH_MIN_SEGMENT_LENGTH,
            path_max_segment_length=ORACLE_PATH_MAX_SEGMENT_LENGTH,
            path_tau=ORACLE_PATH_TAU,
            path_forbid_direct_edge=ORACLE_PATH_FORBID_DIRECT_EDGE,
            path_direct_edge_beta=ORACLE_PATH_DIRECT_EDGE_BETA,
        )

    # Run experiment
    result = explanatory_causal_discovery(
        data, learner, expert,
        ground_truth=gt_adj,
        dataset_name=DATASET,
        n_rounds=NUM_ROUNDS, k=EXPLANATIONS_PER_ROUND,
        active_penalty_window=ACTIVE_PENALTY_WINDOW,
        filter_satisfied_penalties=FILTER_SATISFIED_PENALTIES,
        activation_mode=ACTIVATION_MODE,
        normalize_penalties=NORM_PENALTIES,
    )

    # Save everything
    exp_dir = result.save(OUTPUT_DIR)

    # Plot loss history
    if hasattr(learner, 'loss_history') and learner.loss_history:
        plot_loss_history(
            learner.loss_history,
            save_path=str(exp_dir / "loss_history.png"),
            show=False,
        )

    # Save graph plots for each round
    result.save_graph_plots(exp_dir / "graphs", column_names=columns)

    # Print summary table
    result.print_summary_table()
    _print_feedback_acceptance_diagnostics(result.feedback_acceptance_summary)

    # Save per-round results to CSV
    result.save_csv(exp_dir / "results.csv")

