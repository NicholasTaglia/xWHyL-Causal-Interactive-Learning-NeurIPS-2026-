import os
import json
import re
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Optional, Tuple


# ---------------------------------------------------------------------------
# Predefined synthetic dataset configurations
# ---------------------------------------------------------------------------
# These are generated at runtime via the SCM module -- no files on disk needed.
# Keys are used as dataset names in load_data().

SYNTHETIC_PRESETS: Dict[str, Dict] = {
    # ----- Random Erdos-Renyi graphs (linear) -----
    "ER_linear_8": dict(
        n_nodes=8, edge_prob=0.4, graph_type="ER", mechanism_type="linear",
        noise_type="gaussian", noise_std_range=(0.1, 0.7), n_samples=2000, seed=42,
    ),
    "ER_linear_15": dict(
        n_nodes=15, edge_prob=0.25, graph_type="ER", mechanism_type="linear",
        noise_type="gaussian", noise_std_range=(0.1, 0.7), n_samples=3000, seed=42,
    ),
    "ER_linear_20": dict(
        n_nodes=20, edge_prob=0.2, graph_type="ER", mechanism_type="linear",
        noise_type="gaussian", noise_std_range=(0.1, 0.7), n_samples=5000, seed=42,
    ),
    # ----- Random Erdos-Renyi graphs (MLP) -----
    "ER_mlp_8": dict(
        n_nodes=8, edge_prob=0.4, graph_type="ER", mechanism_type="mlp",
        noise_type="gaussian", noise_std_range=(0.1, 0.7), n_samples=2000, seed=42,
    ),
    "ER_mlp_15": dict(
        n_nodes=15, edge_prob=0.25, graph_type="ER", mechanism_type="mlp",
        noise_type="gaussian", noise_std_range=(0.1, 0.7), n_samples=3000, seed=42,
    ),
    "ER_mlp_20": dict(
        n_nodes=20, edge_prob=0.2, graph_type="ER", mechanism_type="mlp",
        noise_type="gaussian", noise_std_range=(0.1, 0.7), n_samples=5000, seed=42,
    ),
    # ----- Paradigmatic causal structures -----
    # Chain / Mediator:  X -> M -> Y
    "chain": dict(
        n_nodes=3, edges=[(0, 1), (1, 2)],
        node_names=["X", "M", "Y"],
        mechanism_type="linear", noise_type="gaussian", noise_std_range=(0.1, 0.7),
        n_samples=2000, seed=42,
    ),
    # Fork / Confounder:  X <- Z -> Y
    "fork": dict(
        n_nodes=3, edges=[(0, 1), (0, 2)],
        node_names=["Z", "X", "Y"],
        mechanism_type="linear", noise_type="gaussian", noise_std_range=(0.1, 0.7),
        n_samples=2000, seed=42,
    ),
    # Collider / V-structure:  X -> Z <- Y
    "collider": dict(
        n_nodes=3, edges=[(0, 2), (1, 2)],
        node_names=["X", "Y", "Z"],
        mechanism_type="linear", noise_type="gaussian", noise_std_range=(0.1, 0.7),
        n_samples=2000, seed=42,
    ),
    # Diamond:  X -> M1, X -> M2, M1 -> Y, M2 -> Y
    "diamond": dict(
        n_nodes=4, edges=[(0, 1), (0, 2), (1, 3), (2, 3)],
        node_names=["X", "M1", "M2", "Y"],
        mechanism_type="linear", noise_type="gaussian", noise_std_range=(0.1, 0.7),
        n_samples=2000, seed=42,
    ),
    # Instrumental Variable:  Z -> X -> Y, U -> X, U -> Y
    "instrument": dict(
        n_nodes=4, edges=[(0, 1), (1, 2), (3, 1), (3, 2)],
        node_names=["Z", "X", "Y", "U"],
        mechanism_type="linear", noise_type="gaussian", noise_std_range=(0.1, 0.7),
        n_samples=2000, seed=42,
    ),
    # Front-door:  X -> M -> Y, U -> X, U -> Y
    "frontdoor": dict(
        n_nodes=4, edges=[(0, 1), (1, 2), (3, 0), (3, 2)],
        node_names=["X", "M", "Y", "U"],
        mechanism_type="linear", noise_type="gaussian", noise_std_range=(0.1, 0.7),
        n_samples=2000, seed=42,
    ),
    # Napkin:  W1 -> X, W1 -> Y, W2 -> X, W2 -> Y
    "napkin": dict(
        n_nodes=4, edges=[(0, 2), (0, 3), (1, 2), (1, 3)],
        node_names=["W1", "W2", "X", "Y"],
        mechanism_type="linear", noise_type="gaussian", noise_std_range=(0.1, 0.7),
        n_samples=2000, seed=42,
    ),
    # M-graph:  Z1 -> X -> Y <- Z2, Z1 -> M <- Z2
    "m_graph": dict(
        n_nodes=5, edges=[(0, 2), (0, 4), (1, 3), (1, 4), (2, 3)],
        node_names=["Z1", "Z2", "X", "Y", "M"],
        mechanism_type="linear", noise_type="gaussian", noise_std_range=(0.1, 0.7),
        n_samples=2000, seed=42,
    ),
    # Butterfly (bow-tie):  X -> M <- Y, X -> Z, Y -> Z
    "butterfly": dict(
        n_nodes=4, edges=[(0, 2), (1, 2), (0, 3), (1, 3)],
        node_names=["X", "Y", "M", "Z"],
        mechanism_type="linear", noise_type="gaussian", noise_std_range=(0.1, 0.7),
        n_samples=2000, seed=42,
    ),
}


def _make_er_presets(
    k: int,
    node_counts: tuple[int, ...],
    mechanisms: tuple[str, ...] = ("linear", "mlp"),
) -> Dict[str, Dict]:
    """Generate ER-k synthetic presets for all (node_count, mechanism) pairs.

    ER-k means the expected number of edges is k * n_nodes.  Since
    E[edges] = C(n,2) * p, we solve for p = 2k / (n - 1) and cap at 1.0.
    """
    presets: Dict[str, Dict] = {}
    for n in node_counts:
        edge_prob = min(2.0 * k / (n - 1), 1.0)
        n_samples = max(2000, n * 200)
        for mech in mechanisms:
            name = f"ER{k}_{mech}_{n}"
            presets[name] = dict(
                n_nodes=n,
                edge_prob=edge_prob,
                graph_type="ER",
                mechanism_type=mech,
                noise_type="gaussian",
                noise_std_range=(0.1, 0.7),
                n_samples=n_samples,
                seed=42,
            )
    return presets


def _make_er_density_presets(
    p: float,
    node_counts: tuple[int, ...],
    mechanisms: tuple[str, ...] = ("linear", "mlp"),
) -> Dict[str, Dict]:
    """Generate ER presets with a *fixed* edge probability (density) ``p``."""
    if not (0.0 < p <= 1.0):
        raise ValueError(f"Edge density p must be in (0, 1], got {p}")
    p_str = f"{p:g}"
    presets: Dict[str, Dict] = {}
    for n in node_counts:
        n_samples = max(2000, n * 200)
        for mech in mechanisms:
            name = f"ER_p_{p_str}_{mech}_{n}"
            presets[name] = dict(
                n_nodes=n,
                edge_prob=p,
                graph_type="ER",
                mechanism_type=mech,
                noise_type="gaussian",
                noise_std_range=(0.1, 0.7),
                n_samples=n_samples,
                seed=42,
            )
    return presets


_ER_NODE_COUNTS = (5, 8, 10, 15, 20, 25, 35, 50, 75, 100, 150, 200)

# ER-k presets: expected degree fixed at k (existing behaviour).
SYNTHETIC_PRESETS.update(_make_er_presets(1, _ER_NODE_COUNTS))
SYNTHETIC_PRESETS.update(_make_er_presets(2, _ER_NODE_COUNTS))
SYNTHETIC_PRESETS.update(_make_er_presets(3, _ER_NODE_COUNTS))

# ER-density presets: edge probability held constant across graph sizes.
# Note: any density can also be requested *by name* at runtime via the
# ``ER_p_<density>_<mech>_<n>`` pattern -- see :func:`_parse_er_density_name`.
_ER_DENSITIES: tuple[float, ...] = (0.025, 0.05, 0.075)
for _p in _ER_DENSITIES:
    SYNTHETIC_PRESETS.update(_make_er_density_presets(_p, _ER_NODE_COUNTS))


# ---------------------------------------------------------------------------
# Dynamic name parsing for density-based ER datasets
# ---------------------------------------------------------------------------
# Pattern: ER_p_<density>_<mechanism>_<n>
#   <density>   = float in (0, 1], e.g. 0.025, 0.1, 1
#   <mechanism> = "linear" or "mlp"
#   <n>         = positive integer (>= 2)
#
# This lets callers request arbitrary edge densities without enumerating
# them in SYNTHETIC_PRESETS. e.g. load_data("ER_p_0.137_mlp_30") works.

_ER_DENSITY_PATTERN = re.compile(
    r"^ER_p_(?P<p>\d+(?:\.\d+)?)_(?P<mech>linear|mlp)_(?P<n>\d+)$"
)


def _parse_er_density_name(name: str) -> Optional[Dict]:
    """Parse ``ER_p_<density>_<mech>_<n>`` into an SCM config dict.

    Returns ``None`` if ``name`` does not match the pattern, so callers
    can chain it after the explicit-preset lookup.
    """
    m = _ER_DENSITY_PATTERN.match(name)
    if m is None:
        return None
    p = float(m.group("p"))
    mech = m.group("mech")
    n = int(m.group("n"))
    if not (0.0 < p <= 1.0):
        raise ValueError(
            f"Dataset name {name!r}: edge density must be in (0, 1], got {p}"
        )
    if n < 2:
        raise ValueError(
            f"Dataset name {name!r}: number of nodes must be >= 2, got {n}"
        )
    return dict(
        n_nodes=n,
        edge_prob=p,
        graph_type="ER",
        mechanism_type=mech,
        noise_type="gaussian",
        noise_std_range=(0.1, 0.7),
        n_samples=max(2000, n * 200),
        seed=42,
    )


def _standardize(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize each column to zero mean and unit variance.

    Columns with near-zero standard deviation (< 1e-10) are left
    unchanged to avoid division-by-zero artifacts.
    """
    result = df.copy()
    for col in result.columns:
        std = result[col].std()
        if std > 1e-10:
            result[col] = (result[col] - result[col].mean()) / std
    return result


def _center_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Center each column to zero mean without changing its scale."""
    result = df.copy()
    for col in result.columns:
        result[col] = result[col] - result[col].mean()
    return result


def _resolve_standardize_mode(
    standardize: bool,
    standardize_mode: Optional[str],
) -> str:
    """Resolve the effective preprocessing mode.

    The explicit mode override takes precedence over the legacy boolean flag.
    """
    if standardize_mode is None:
        return "standardize" if standardize else "none"

    resolved = standardize_mode.strip().lower()
    if resolved not in {"none", "center", "standardize"}:
        raise ValueError(
            "standardize_mode must be one of {'none', 'center', 'standardize'}"
        )
    return resolved


def _generate_synthetic(
    config: Dict,
    num_samples: Optional[int] = None,
    seed: Optional[int] = None,
) -> Tuple[pd.DataFrame, dict]:
    """Generate a synthetic dataset at runtime using the SCM module.

    Parameters
    ----------
    config : dict
        SCM configuration (n_nodes, edge_prob, mechanism_type, etc.).
    num_samples : int, optional
        Override the default number of samples in the config.
    seed : int, optional
        Override the seed in the config.

    Returns
    -------
    (DataFrame, dict)
        Same format as disk-based ``load_data``:
        ``X`` is a DataFrame, ``ground_truth`` has key ``"edges"``.
    """
    from data.synthetic.scm import SCM

    cfg = dict(config)  # copy so we don't mutate the preset
    default_n_samples = cfg.pop("n_samples", 2000)
    n_samples = default_n_samples if num_samples is None else num_samples
    if seed is not None:
        cfg["seed"] = seed
    elif "seed" not in cfg:
        cfg["seed"] = None

    scm_seed = cfg.pop("seed", None)
    node_names = cfg.pop("node_names", None)

    # Pass node_names through to SCM for fixed graph structures
    if node_names is not None:
        cfg["node_names"] = node_names

    scm = SCM(seed=scm_seed, **cfg)

    data = scm.sample(n_samples)
    X = pd.DataFrame(data, columns=scm.node_names)
    ground_truth = {"edges": [list(e) for e in scm.edge_list()]}

    # Attach the weight matrix (if available) so that downstream code
    # (e.g. IG-based expert feedback) can access the true edge weights.
    weight_matrix = scm.weight_matrix()
    if weight_matrix is not None:
        ground_truth["weight_matrix"] = weight_matrix

    return X, ground_truth


def varsortability(X, W_true, tol=1e-9):
    """Fraction of directed paths (i ⇝ j) along which Var(X_i) < Var(X_j)."""
    E = (W_true != 0).astype(float)
    Ek = E.copy()
    n_paths, n_correct = 0, 0
    var = X.var(axis=0)
    for _ in range(E.shape[0] - 1):
        for (i, j) in zip(*Ek.nonzero()):
            n_paths += 1
            if var[i] + tol < var[j]:
                n_correct += 1
            elif abs(var[i] - var[j]) <= tol:
                n_correct += 0.5
        Ek = Ek @ E
    return n_correct / n_paths if n_paths else float("nan")


def _ground_truth_to_adjacency(
    ground_truth: dict,
    columns: list[str],
) -> np.ndarray:
    """Convert a ground-truth edge list into a binary adjacency matrix."""
    idx = {name: i for i, name in enumerate(columns)}
    d = len(columns)
    adjacency = np.zeros((d, d), dtype=int)
    for src, dst in ground_truth.get("edges", []):
        if src in idx and dst in idx:
            adjacency[idx[src], idx[dst]] = 1
    return adjacency

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_data(
    dataset: str,
    num_samples: Optional[int] = None,
    seed: Optional[int] = None,
    synthetic_config: Optional[Dict] = None,
    standardize: bool = True,
    standardize_mode: Optional[str] = None,
) -> Tuple[pd.DataFrame, dict]:
    """Load a dataset by name, from disk or generated at runtime.

    Synthetic datasets are detected in three ways:

    1. **By name (preset)** -- if ``dataset`` matches a key in
       ``SYNTHETIC_PRESETS`` (e.g. ``"ER_linear_8"``, ``"ER1_mlp_20"``,
       ``"ER_p_0.05_linear_50"``), the data is generated on the fly.
    2. **By name (density pattern)** -- if ``dataset`` matches the
       pattern ``ER_p_<density>_<mech>_<n>`` (e.g. ``"ER_p_0.137_mlp_30"``)
       it is generated at runtime even if no preset is registered. The
       density must be in (0, 1] and ``mech`` must be ``linear`` or ``mlp``.
    3. **By config** -- pass ``synthetic_config`` to define a custom SCM.
       In this case ``dataset`` is only used as a label.

    For disk-based datasets the original behaviour is preserved: loads
    ``<dataset>.csv`` and ``<dataset>_ground_truth.json``.
    The ``"neuropathic_pain"`` dataset is supported in this mode via:
    ``src/data/neuropathic_pain/neuropathic_pain.csv``.

    Parameters
    ----------
    dataset : str
        Name of the dataset (e.g. ``"ASIA"``, ``"ER_linear_8"``).
    num_samples : int, optional
        Limit / override the number of samples.
    seed : int, optional
        Random seed (affects shuffling for disk data, generation for synthetic).
    synthetic_config : dict, optional
        Custom SCM configuration dict.  When provided the dataset is generated
        at runtime regardless of its name.
    standardize : bool
        Legacy preprocessing toggle. If ``standardize_mode`` is not provided,
        ``True`` maps to ``"standardize"`` and ``False`` maps to ``"none"``.
    standardize_mode : {"none", "center", "standardize"}, optional
        Explicit preprocessing mode. ``"none"`` leaves the data unchanged,
        ``"center"`` subtracts each column mean while preserving variance,
        and ``"standardize"`` applies zero-mean, unit-variance scaling.
        When provided, this overrides the legacy ``standardize`` flag.

    Returns
    -------
    (DataFrame, dict)
        ``(X, ground_truth)`` where ``ground_truth`` has key ``"edges"``.
    """

    preprocessing_mode = _resolve_standardize_mode(
        standardize=standardize,
        standardize_mode=standardize_mode,
    )

    # ----- runtime-generated synthetic data -----
    if synthetic_config is not None:
        X, ground_truth = _generate_synthetic(synthetic_config, num_samples, seed)
    elif dataset in SYNTHETIC_PRESETS:
        X, ground_truth = _generate_synthetic(SYNTHETIC_PRESETS[dataset], num_samples, seed)
    elif (parsed_cfg := _parse_er_density_name(dataset)) is not None:
        # Density-based ER name not in the preset dict, e.g. "ER_p_0.137_mlp_30"
        X, ground_truth = _generate_synthetic(parsed_cfg, num_samples, seed)
    else:
        # ----- disk-based datasets (ASIA, SACHS, ...) -----
        data_dir = Path(__file__).parent

        if dataset == "neuropathic_pain":
            csv_path = data_dir / "neuropathic_pain" / "neuropathic_pain.csv"
            json_path = (
                data_dir
                / "neuropathic_pain"
                / "neuropathic_pain_ground_truth.json"
            )
        else:
            csv_path = Path(os.path.join(data_dir, dataset, f"{dataset}.csv"))
            json_path = Path(os.path.join(data_dir, dataset, f"{dataset}_ground_truth.json"))

        if not csv_path.exists():
            raise FileNotFoundError(f"Dataset '{dataset}.csv' not found at {csv_path}")

        if not json_path.exists():
            raise FileNotFoundError(f"Ground truth '{dataset}_ground_truth.json' not found at {json_path}")

        # Load the CSV data
        X = pd.read_csv(csv_path)

        # Load the ground truth graph
        with open(json_path, 'r') as f:
            ground_truth = json.load(f)

        # Shuffle once, then optionally truncate to the first n rows.
        shuffle_seed = 42 if seed is None else seed
        X = X.sample(frac=1, random_state=shuffle_seed).reset_index(drop=True)

        if num_samples is not None and num_samples < len(X):
            X = X.iloc[:num_samples].reset_index(drop=True)

    # ----- Optional preprocessing -----
    if preprocessing_mode == "standardize":
        X = _standardize(X)
    elif preprocessing_mode == "center":
        X = _center_columns(X)

    W_true = _ground_truth_to_adjacency(ground_truth, list(X.columns))
    score = varsortability(X.to_numpy(), W_true)
    if np.isnan(score):
        print(f"Varsortability ({dataset}): n/a")
    else:
        print(f"Varsortability ({dataset}): {score:.4f}")

    return X, ground_truth
