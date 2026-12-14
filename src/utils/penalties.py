from typing import Any, List, Set


def gather_feedback_descriptions(all_penalties: List[Any], n_before: int, all_feedback_descriptions: List[str], expert: Any) -> None:
    """
    Collect human-readable descriptions from newly added penalties.

    Parameters
    ----------
    all_penalties : List[Any]
        Accumulated penalties across rounds.
    n_before : int
        Index before new penalties were added.
    all_feedback_descriptions : List[str]
        List to append descriptions to.
    expert : Any
        Expert object (for column names).
    """
    col_names = getattr(expert, 'column_names', None)
    for p in all_penalties[n_before:]:
        all_feedback_descriptions.append(p.describe(col_names))


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def deduplicate_penalties(new_penalties: List[Any], all_penalties: List[Any], _seen_penalty_keys: Set, round_num: int) -> int:
    """
    Add new penalties to all_penalties, skipping duplicates based on (type, pairs).
    Each penalty is stamped with the originating round.

    Parameters
    ----------
    new_penalties : List[Any]
        Penalties received in the current round.
    all_penalties : List[Any]
        Accumulated penalties across rounds.
    _seen_penalty_keys : Set
        Set of keys (type, pairs) for deduplication.
    round_num : int
        Current round number for stamping.

    Returns
    -------
    int
        Number of penalties added (not skipped).
    """
    n_before = len(all_penalties)
    for p in new_penalties:
        key: Any
        pairs = getattr(p, "pairs", None)
        if pairs:
            key = (type(p).__name__, tuple(sorted(pairs)))
        else:
            source_cluster = getattr(p, "source_cluster", None)
            target_cluster = getattr(p, "target_cluster", None)
            if source_cluster is not None and target_cluster is not None:
                key = (
                    type(p).__name__,
                    tuple(sorted(source_cluster)),
                    tuple(sorted(target_cluster)),
                )
            else:
                key = (type(p).__name__, id(p))
        if key not in _seen_penalty_keys:
            _seen_penalty_keys.add(key)
            p._round = round_num
            all_penalties.append(p)
    return len(all_penalties) - n_before