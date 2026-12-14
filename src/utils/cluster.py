from __future__ import annotations

from collections import defaultdict, deque
from typing import Dict, List, Optional, Tuple

import numpy as np


def _transitive_closure(adj: np.ndarray) -> np.ndarray:
    d = adj.shape[0]
    reach = (adj != 0).astype(bool).copy()
    for k in range(d):
        reach = reach | (reach[:, [k]] & reach[[k], :])
    return reach


def _ancestor_signature_clusters(adj: np.ndarray) -> List[List[int]]:
    reach = _transitive_closure(adj)
    signatures: Dict[Tuple[int, ...], List[int]] = defaultdict(list)
    for node in range(adj.shape[0]):
        anc = tuple(np.where(reach[:, node])[0].tolist())
        signatures[anc].append(node)
    return [sorted(nodes) for nodes in signatures.values()]


def _depth_clusters(adj: np.ndarray) -> List[List[int]]:
    d = adj.shape[0]
    indeg = np.sum(adj != 0, axis=0).astype(int)
    queue = deque([i for i in range(d) if indeg[i] == 0])
    depth = np.zeros(d, dtype=int)
    seen = 0

    while queue:
        node = queue.popleft()
        seen += 1
        for child in np.where(adj[node] != 0)[0]:
            depth[child] = max(depth[child], depth[node] + 1)
            indeg[child] -= 1
            if indeg[child] == 0:
                queue.append(int(child))

    if seen != d:
        return [list(range(d))]

    buckets: Dict[int, List[int]] = defaultdict(list)
    for i, dep in enumerate(depth.tolist()):
        buckets[dep].append(i)
    return [sorted(nodes) for _, nodes in sorted(buckets.items(), key=lambda x: x[0])]


def _community_clusters(adj: np.ndarray) -> List[List[int]]:
    d = adj.shape[0]
    und = ((adj != 0) | (adj.T != 0)).astype(int)
    visited = np.zeros(d, dtype=bool)
    clusters: List[List[int]] = []
    for start in range(d):
        if visited[start]:
            continue
        q = deque([start])
        visited[start] = True
        comp = []
        while q:
            node = q.popleft()
            comp.append(node)
            for nei in np.where(und[node] != 0)[0]:
                nei = int(nei)
                if not visited[nei]:
                    visited[nei] = True
                    q.append(nei)
        clusters.append(sorted(comp))
    return clusters


def _split_large_cluster(cluster: List[int], und: np.ndarray, max_cluster_size: int) -> List[List[int]]:
    if max_cluster_size is None or len(cluster) <= max_cluster_size:
        return [cluster]

    deg = np.sum(und[np.ix_(cluster, cluster)], axis=1)
    order = [cluster[i] for i in np.argsort(-deg)]
    parts = []
    for i in range(0, len(order), max_cluster_size):
        parts.append(sorted(order[i:i + max_cluster_size]))
    return parts


def _merge_small_clusters(
    clusters: List[List[int]],
    und: np.ndarray,
    min_cluster_size: int,
) -> List[List[int]]:
    if min_cluster_size <= 1:
        return clusters

    clusters = [sorted(c) for c in clusters if c]
    changed = True
    while changed:
        changed = False
        for idx, cluster in enumerate(list(clusters)):
            if len(cluster) >= min_cluster_size:
                continue
            if len(clusters) == 1:
                continue

            best_idx = None
            best_score = -1
            for jdx, other in enumerate(clusters):
                if jdx == idx:
                    continue
                score = int(np.sum(und[np.ix_(cluster, other)]))
                if score > best_score:
                    best_score = score
                    best_idx = jdx

            if best_idx is None:
                best_idx = 0 if idx != 0 else 1

            merged = sorted(set(clusters[best_idx] + cluster))
            keep = []
            for jdx, c in enumerate(clusters):
                if jdx not in {idx, best_idx}:
                    keep.append(c)
            keep.append(merged)
            clusters = keep
            changed = True
            break

    return [sorted(c) for c in clusters if c]


def _normalize_clusters(
    clusters: List[List[int]],
    d: int,
    min_cluster_size: int,
    max_cluster_size: Optional[int],
    adj: np.ndarray,
) -> List[List[int]]:
    if min_cluster_size < 1:
        raise ValueError("min_cluster_size must be >= 1")
    if max_cluster_size is not None and max_cluster_size < min_cluster_size:
        raise ValueError("max_cluster_size must be >= min_cluster_size")

    und = ((adj != 0) | (adj.T != 0)).astype(int)
    cleaned = [sorted(set(c)) for c in clusters if c]

    all_nodes = sorted({n for c in cleaned for n in c})
    missing = [i for i in range(d) if i not in all_nodes]
    cleaned.extend([[i] for i in missing])

    dedup = []
    seen = set()
    for c in cleaned:
        t = tuple(c)
        if t not in seen:
            seen.add(t)
            dedup.append(c)

    split_clusters: List[List[int]] = []
    for cluster in dedup:
        if max_cluster_size is None:
            split_clusters.append(cluster)
        else:
            split_clusters.extend(
                _split_large_cluster(cluster, und, max_cluster_size)
            )

    merged = _merge_small_clusters(split_clusters, und, min_cluster_size)
    return sorted([sorted(c) for c in merged], key=lambda c: (min(c), len(c)))


def discover_clusters(
    adj: np.ndarray,
    method: str = "ancestor",
    min_cluster_size: int = 2,
    max_cluster_size: Optional[int] = None,
) -> List[List[int]]:
    """Discover meaningful clusters from a DAG adjacency matrix."""
    method = method.lower()
    if method == "ancestor":
        initial = _ancestor_signature_clusters(adj)
    elif method == "depth":
        initial = _depth_clusters(adj)
    elif method == "community":
        initial = _community_clusters(adj)
    else:
        raise ValueError(
            f"Unknown cluster discovery method '{method}'. "
            "Use one of: ancestor, depth, community."
        )

    return _normalize_clusters(
        initial,
        d=adj.shape[0],
        min_cluster_size=min_cluster_size,
        max_cluster_size=max_cluster_size,
        adj=adj,
    )


def has_cluster_path(reach: np.ndarray, source_cluster: List[int], target_cluster: List[int]) -> bool:
    for i in source_cluster:
        for j in target_cluster:
            if bool(reach[i, j]):
                return True
    return False


def cluster_pair_key(source_cluster: List[int], target_cluster: List[int]) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    return tuple(sorted(source_cluster)), tuple(sorted(target_cluster))


def cluster_effect_discrepancies(
    estimated_adj: np.ndarray,
    true_adj: np.ndarray,
    clusters: List[List[int]],
    allow_no_causal_effect: bool = True,
) -> List[Tuple[str, List[int], List[int]]]:
    """Return discrepancies as (kind, source_cluster, target_cluster).

    kind is "missing" when true has influence and estimate does not,
    and "spurious" when estimate has influence and true does not.
    """
    est_reach = _transitive_closure(estimated_adj)
    true_reach = _transitive_closure(true_adj)

    discrepancies: List[Tuple[str, List[int], List[int]]] = []
    for source in clusters:
        for target in clusters:
            if source == target:
                continue
            true_has = has_cluster_path(true_reach, source, target)
            est_has = has_cluster_path(est_reach, source, target)
            if true_has and not est_has:
                discrepancies.append(("missing", source, target))
            elif allow_no_causal_effect and est_has and not true_has:
                discrepancies.append(("spurious", source, target))

    return discrepancies
