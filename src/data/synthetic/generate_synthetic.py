"""
Generate synthetic causal datasets and save them in the project's standard format.

Each generated dataset is stored under ``src/data/<dataset_name>/`` with:
  - ``<dataset_name>.csv``              -- observational data
  - ``<dataset_name>_ground_truth.json`` -- edge list
  - ``description.json``                 -- metadata

Usage examples::

    # From the src/ directory:
    python -m data.synthetic.generate_synthetic --name ER_linear_10 --n_nodes 10 --edge_prob 0.3 --mechanism linear --n_samples 2000 --seed 42
    python -m data.synthetic.generate_synthetic --name ER_mlp_20 --n_nodes 20 --edge_prob 0.2 --mechanism mlp --n_samples 5000 --noise gaussian --noise_std_range=(0.1, 0.7) 0.3

    # Generate a batch of preset configurations:
    python -m data.synthetic.generate_synthetic --preset all
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from data.synthetic.scm import SCM


# ---------------------------------------------------------------------------
# Preset configurations
# ---------------------------------------------------------------------------

PRESETS: Dict[str, Dict] = {
    "ER_linear_8": dict(
        n_nodes=8, edge_prob=0.4, graph_type="ER", mechanism_type="linear",
        noise_type="gaussian", noise_std_range=(0.1, 0.7), n_samples=2000, seed=42,
        description="Erdos-Renyi DAG (8 nodes, p=0.4) with linear mechanisms and Gaussian noise.",
    ),
    "ER_linear_15": dict(
        n_nodes=15, edge_prob=0.25, graph_type="ER", mechanism_type="linear",
        noise_type="gaussian", noise_std_range=(0.1, 0.7), n_samples=3000, seed=42,
        description="Erdos-Renyi DAG (15 nodes, p=0.25) with linear mechanisms and Gaussian noise.",
    ),
    "ER_mlp_8": dict(
        n_nodes=8, edge_prob=0.4, graph_type="ER", mechanism_type="mlp",
        noise_type="gaussian", noise_std_range=(0.1, 0.7), n_samples=2000, seed=42,
        description="Erdos-Renyi DAG (8 nodes, p=0.4) with MLP mechanisms and Gaussian noise.",
    ),
    "ER_mlp_15": dict(
        n_nodes=15, edge_prob=0.25, graph_type="ER", mechanism_type="mlp",
        noise_type="gaussian", noise_std_range=(0.1, 0.7), n_samples=3000, seed=42,
        description="Erdos-Renyi DAG (15 nodes, p=0.25) with MLP mechanisms and Gaussian noise.",
    ),
    "ER_linear_20": dict(
        n_nodes=20, edge_prob=0.2, graph_type="ER", mechanism_type="linear",
        noise_type="gaussian", noise_std_range=(0.1, 0.7), n_samples=5000, seed=42,
        description="Erdos-Renyi DAG (20 nodes, p=0.2) with linear mechanisms and Gaussian noise.",
    ),
    "ER_mlp_20": dict(
        n_nodes=20, edge_prob=0.2, graph_type="ER", mechanism_type="mlp",
        noise_type="gaussian", noise_std_range=(0.1, 0.7), n_samples=5000, seed=42,
        description="Erdos-Renyi DAG (20 nodes, p=0.2) with MLP mechanisms and Gaussian noise.",
    ),
}


# ---------------------------------------------------------------------------
# Save helpers
# ---------------------------------------------------------------------------

def save_dataset(
    data: np.ndarray,
    node_names: List[str],
    edges: List,
    dataset_name: str,
    description_text: str,
    scm_metadata: Dict,
    output_root: Optional[Path] = None,
) -> Path:
    """Save a synthetic dataset in the project's standard format.

    Creates:
      ``<output_root>/<dataset_name>/<dataset_name>.csv``
      ``<output_root>/<dataset_name>/<dataset_name>_ground_truth.json``
      ``<output_root>/<dataset_name>/description.json``

    Returns the directory path.
    """
    if output_root is None:
        output_root = Path(__file__).resolve().parent.parent  # src/data/

    dataset_dir = output_root / dataset_name
    dataset_dir.mkdir(parents=True, exist_ok=True)

    # CSV
    df = pd.DataFrame(data, columns=node_names)
    csv_path = dataset_dir / f"{dataset_name}.csv"
    df.to_csv(csv_path, index=False)

    # Ground truth JSON  (same format as ASIA, SACHS, etc.)
    gt = {"edges": [[str(src), str(dst)] for src, dst in edges]}
    gt_path = dataset_dir / f"{dataset_name}_ground_truth.json"
    with open(gt_path, "w") as f:
        json.dump(gt, f, indent=4)

    # Description JSON
    desc = {
        "domain": "Synthetic",
        "description": description_text,
        **{k: v for k, v in scm_metadata.items() if k != "mechanisms"},
    }
    desc_path = dataset_dir / "description.json"
    with open(desc_path, "w") as f:
        json.dump(desc, f, indent=4)

    return dataset_dir


# ---------------------------------------------------------------------------
# Generation logic
# ---------------------------------------------------------------------------

def generate_and_save(
    name: str,
    n_nodes: int,
    edge_prob: float = 0.3,
    graph_type: str = "ER",
    mechanism_type: str = "linear",
    mechanism_params: Optional[Dict] = None,
    noise_type: str = "gaussian",
    noise_std_range=(0.1, 0.7): float = 0.5,
    n_samples: int = 2000,
    root_range: tuple = (-1.0, 1.0),
    seed: Optional[int] = None,
    description: str = "",
    output_root: Optional[Path] = None,
) -> Path:
    """Generate one synthetic dataset and save it.

    Returns the output directory.
    """
    scm = SCM(
        n_nodes=n_nodes,
        edge_prob=edge_prob,
        graph_type=graph_type,
        mechanism_type=mechanism_type,
        mechanism_params=mechanism_params,
        noise_type=noise_type,
        noise_std_range=(0.1, 0.7)=noise_std_range=(0.1, 0.7),
        root_range=root_range,
        seed=seed,
    )

    data = scm.sample(n_samples)

    # Auto-generate description if not provided
    if not description:
        description = (
            f"Synthetic {graph_type} DAG ({scm.n_nodes} nodes, {scm.n_edges} edges) "
            f"with {mechanism_type} mechanisms and {noise_type} noise "
            f"(std={noise_std_range=(0.1, 0.7)}). {n_samples} samples."
        )

    out = save_dataset(
        data=data,
        node_names=scm.node_names,
        edges=scm.edge_list(),
        dataset_name=name,
        description_text=description,
        scm_metadata=scm.describe(),
        output_root=output_root,
    )

    print(f"  Dataset '{name}' saved to {out}")
    print(f"    Nodes: {scm.n_nodes}, Edges: {scm.n_edges}, Samples: {n_samples}")
    print(f"    Mechanism: {mechanism_type}, Noise: {noise_type} (std={noise_std_range=(0.1, 0.7)})")
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Generate synthetic causal datasets (ER/SF DAGs + linear/MLP mechanisms).",
    )
    p.add_argument("--name", type=str, default=None,
                   help="Dataset name (used for folder and file names).")
    p.add_argument("--n_nodes", type=int, default=10,
                   help="Number of nodes in the DAG.")
    p.add_argument("--edge_prob", type=float, default=0.3,
                   help="Edge probability for the ER graph (between 0 and 1).")
    p.add_argument("--graph_type", type=str, default="ER", choices=["ER", "SF"],
                   help="Graph type: 'ER' (Erdos-Renyi) or 'SF' (Scale-Free).")
    p.add_argument("--mechanism", type=str, default="linear", choices=["linear", "mlp"],
                   help="Causal mechanism type.")
    p.add_argument("--noise", type=str, default="gaussian",
                   choices=["gaussian", "laplace", "gumbel", "uniform", "exponential"],
                   help="Noise distribution.")
    p.add_argument("--noise_std_range=(0.1, 0.7)", type=float, default=0.5,
                   help="Noise standard deviation / scale.")
    p.add_argument("--n_samples", type=int, default=2000,
                   help="Number of observational samples.")
    p.add_argument("--seed", type=int, default=None,
                   help="Random seed for reproducibility.")
    p.add_argument("--preset", type=str, default=None,
                   help="Generate from preset config(s). Use 'all' for all presets, "
                        "or a comma-separated list of preset names.")
    p.add_argument("--output_dir", type=str, default=None,
                   help="Root output directory. Defaults to src/data/.")
    return p.parse_args()


def main():
    args = parse_args()
    output_root = Path(args.output_dir) if args.output_dir else None

    if args.preset:
        # Generate preset datasets
        preset_names = list(PRESETS.keys()) if args.preset == "all" else args.preset.split(",")
        print(f"Generating {len(preset_names)} preset dataset(s)...")
        for pname in preset_names:
            pname = pname.strip()
            if pname not in PRESETS:
                print(f"  WARNING: Unknown preset '{pname}', skipping.")
                continue
            cfg = PRESETS[pname]
            desc = cfg.pop("description", "")
            n_samples = cfg.pop("n_samples", 2000)
            generate_and_save(
                name=pname,
                n_samples=n_samples,
                description=desc,
                output_root=output_root,
                **cfg,
            )
    else:
        # Generate a single custom dataset
        if args.name is None:
            args.name = f"{args.graph_type}_{args.mechanism}_{args.n_nodes}"
        generate_and_save(
            name=args.name,
            n_nodes=args.n_nodes,
            edge_prob=args.edge_prob,
            graph_type=args.graph_type,
            mechanism_type=args.mechanism,
            noise_type=args.noise,
            noise_std_range=(0.1, 0.7)=args.noise_std_range=(0.1, 0.7),
            n_samples=args.n_samples,
            seed=args.seed,
            output_root=output_root,
        )

    print("Done.")


if __name__ == "__main__":
    main()
