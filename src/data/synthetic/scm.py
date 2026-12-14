"""
Structural Causal Model (SCM) for synthetic data generation.

Provides:
    - ``generate_dag``   : Erdos-Renyi or Scale-Free random DAG generation
    - ``SCM``            : full generative model (DAG + causal mechanisms + noise)
"""

import random
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import torch
import torch.nn as nn

try:
    import igraph as ig
except ImportError:
    ig = None  # graceful fallback -- pure-networkx ER used instead

from data.synthetic.edge_functions import create_mechanism


# ---------------------------------------------------------------------------
# DAG generation
# ---------------------------------------------------------------------------

def _random_acyclic_orientation(G_und) -> nx.DiGraph:
    """Orient an undirected igraph graph into a DAG via a random node ordering.

    Returns a NetworkX ``DiGraph``.
    """
    n = G_und.vcount()
    nodes = list(range(n))
    random.shuffle(nodes)
    order = {node: i for i, node in enumerate(nodes)}

    dag = nx.DiGraph()
    dag.add_nodes_from(nodes)
    for u, v in G_und.get_edgelist():
        if order[u] < order[v]:
            dag.add_edge(u, v)
        else:
            dag.add_edge(v, u)
    return dag


def _er_dag_networkx(n_nodes: int, edge_prob: float) -> nx.DiGraph:
    """Pure-NetworkX fallback for Erdos-Renyi DAG (no igraph needed)."""
    G_und = nx.gnp_random_graph(n_nodes, edge_prob)
    # Orient by a random permutation to guarantee acyclicity
    perm = list(range(n_nodes))
    random.shuffle(perm)
    order = {node: i for i, node in enumerate(perm)}

    dag = nx.DiGraph()
    dag.add_nodes_from(range(n_nodes))
    for u, v in G_und.edges():
        if order[u] < order[v]:
            dag.add_edge(u, v)
        else:
            dag.add_edge(v, u)
    return dag


def generate_dag(
    n_nodes: int,
    edge_prob: float,
    graph_type: str = "ER",
) -> nx.DiGraph:
    """Generate a random DAG.

    Parameters
    ----------
    n_nodes : int
        Number of nodes.
    edge_prob : float
        Edge probability for the Erdos-Renyi model (between 0 and 1).
        For Scale-Free graphs this is converted to an approximate
        attachment parameter.
    graph_type : str
        ``'ER'`` for Erdos-Renyi, ``'SF'`` for Scale-Free (Barabasi-Albert).

    Returns
    -------
    nx.DiGraph
        A directed acyclic graph with integer node labels ``0 .. n_nodes-1``.
    """
    graph_type = graph_type.upper()

    if graph_type == "ER":
        if ig is not None:
            G_und = ig.Graph.Erdos_Renyi(n=n_nodes, p=edge_prob)
            dag = _random_acyclic_orientation(G_und)
        else:
            dag = _er_dag_networkx(n_nodes, edge_prob)
    elif graph_type == "SF":
        if ig is None:
            raise ImportError("Scale-Free DAG generation requires python-igraph.")
        # Convert edge probability to approximate attachment parameter
        max_edges = n_nodes * (n_nodes - 1) // 2
        n_edges_approx = int(round(edge_prob * max_edges))
        m = max(int(round(n_edges_approx / n_nodes)), 1)
        G_und = ig.Graph.Barabasi(n=n_nodes, m=m, directed=False)
        dag = _random_acyclic_orientation(G_und)
    else:
        raise ValueError(f"Unknown graph_type: {graph_type!r}. Choose 'ER' or 'SF'.")

    return dag


# ---------------------------------------------------------------------------
# Structural Causal Model
# ---------------------------------------------------------------------------

class SCM(nn.Module):
    """Structural Causal Model: DAG + causal mechanisms + additive noise.

    Usage::

        scm = SCM(n_nodes=10, edge_prob=0.3, mechanism_type='linear')
        X = scm.sample(n_samples=1000)          # np.ndarray (1000, 10)
        edges = scm.edge_list()                  # [('X0', 'X3'), ...]
        adj = scm.adjacency_matrix()             # np.ndarray (10, 10)
        names = scm.node_names                   # ['X0', ..., 'X9']

    A fixed graph structure can be supplied instead of random generation::

        scm = SCM(n_nodes=3, edges=[(0,1),(1,2)],
                  node_names=['X','M','Y'], mechanism_type='linear')

    Parameters
    ----------
    n_nodes : int
        Number of variables.
    edge_prob : float
        Edge probability for ER graph (between 0 and 1).  Expected number
        of undirected edges is ``edge_prob * n_nodes*(n_nodes-1)/2``.
        Ignored when *edges* is provided.
    graph_type : str
        ``'ER'`` or ``'SF'``.  Ignored when *edges* is provided.
    mechanism_type : str
        ``'linear'`` or ``'mlp'``.
    mechanism_params : dict, optional
        Extra kwargs for the causal mechanism constructor.
    noise_type : str
        Distribution of additive noise. One of
        ``'gaussian'``, ``'laplace'``, ``'gumbel'``, ``'uniform'``, ``'exponential'``.
    noise_std : float
        Global fallback scale (standard deviation) of the noise distribution.
    noise_variance_range : tuple of float, optional
        If provided, sample one additive-noise variance per node uniformly from
        ``(lo, hi)`` during initialization and convert it to a node-specific
        standard deviation. This only affects non-root-node additive noise.
        Root-node sampling still uses ``root_range``.
    root_range : tuple of float
        ``(lo, hi)`` for uniform root-node sampling.
    seed : int, optional
        Random seed for reproducibility.
    edges : list of (int, int), optional
        Explicit directed edges for a fixed DAG.  When provided,
        *edge_prob* and *graph_type* are ignored and the DAG is
        built from this edge list instead.
    node_names : list of str, optional
        Custom variable names.  Must have length *n_nodes*.  Defaults
        to ``['X0', 'X1', ...]``.
    """

    def __init__(
        self,
        n_nodes: int = 10,
        edge_prob: float = 0.3,
        graph_type: str = "ER",
        mechanism_type: str = "linear",
        mechanism_params: Optional[Dict] = None,
        noise_type: str = "gaussian",
        noise_std: float = 0.5,
        noise_variance_range: Optional[Tuple[float, float]] = None,
        root_range: Tuple[float, float] = (-1.0, 1.0),
        seed: Optional[int] = None,
        edges: Optional[List[Tuple[int, int]]] = None,
        node_names: Optional[List[str]] = None,
        noise_std_range: Optional[Tuple[float, float]] = None
    ):
        super().__init__()
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)

        self.mechanism_type = mechanism_type
        self.noise_type = noise_type.lower()
        self.noise_std = noise_std
        self.noise_variance_range = noise_variance_range
        self.root_lo, self.root_hi = root_range

        # Build DAG -- fixed edge list or random generation
        if edges is not None:
            self.dag = nx.DiGraph()
            self.dag.add_nodes_from(range(n_nodes))
            self.dag.add_edges_from(edges)
            if not nx.is_directed_acyclic_graph(self.dag):
                raise ValueError("Supplied edges do not form a DAG.")
        else:
            self.dag = generate_dag(n_nodes, edge_prob, graph_type)
        self._topo_order: List[int] = list(nx.topological_sort(self.dag))
        self.root_nodes: List[int] = [
            n for n in self.dag.nodes if self.dag.in_degree(n) == 0
        ]

        # Node naming
        if node_names is not None:
            if len(node_names) != n_nodes:
                raise ValueError(
                    f"node_names has {len(node_names)} entries but "
                    f"n_nodes={n_nodes}."
                )
            self._node_names = {i: name for i, name in enumerate(node_names)}
        else:
            self._node_names = {i: f"X{i}" for i in range(n_nodes)}

        # Random linear ER graphs use edge weights from
        # U([-1.5, -0.5] U [0.5, 1.5]) unless explicitly overridden.
        if (
            edges is None
            and graph_type.upper() == "ER"
            and mechanism_type.lower() == "linear"
        ):
            mechanism_params = dict(mechanism_params) if mechanism_params else {}
            if "uniform_l" not in mechanism_params:
                mechanism_params["uniform_l"] = 0.5
            if "uniform_u" not in mechanism_params:
                mechanism_params["uniform_u"] = 1.5

        # Build causal mechanisms for non-root nodes
        self._mechanisms: Dict[int, nn.Module] = {}
        self._parents: Dict[int, List[int]] = {}
        for node in self._topo_order:
            parents = sorted(self.dag.predecessors(node))
            if parents:
                self._parents[node] = parents
                mech = create_mechanism(mechanism_type, len(parents), mechanism_params)
                self._mechanisms[node] = mech

        if self.noise_variance_range is not None and getattr(self, "noise_std_range", None) is not None:
            raise ValueError(
                "Pass either noise_variance_range OR noise_std_range, not both."
                )

        self.noise_std_range = noise_std_range
        # Per-node noise σ. Two routes:
        #   (a) noise_variance_range=(lo, hi)  -> σ_i = sqrt(Unif(lo, hi))     [variance range]
        #   (b) noise_std_range=(lo, hi)       -> σ_i = Unif(lo, hi)           [std range, paper-style]
        # If neither is given, fall back to the paper's Gauss-NV default: σ_i ~ Unif(0.1, 0.7).
        if self.noise_variance_range is not None:
            lo, hi = self.noise_variance_range
            if lo <= 0 or hi < lo:
                raise ValueError("noise_variance_range must satisfy 0 < lo <= hi.")
            variances = np.random.uniform(lo, hi, size=n_nodes)
            sigmas = np.sqrt(variances)
        elif getattr(self, "noise_std_range", None) is not None:
            lo, hi = self.noise_std_range
            if lo <= 0 or hi < lo:
                raise ValueError("noise_std_range must satisfy 0 < lo <= hi.")
            sigmas = np.random.uniform(lo, hi, size=n_nodes)
        else:
            # Paper-faithful Gauss-NV default.
            sigmas = np.random.uniform(0.1, 0.7, size=n_nodes)

        self._node_noise_stds = {i: float(sigmas[i]) for i in range(n_nodes)}
        self._node_noise_variances = {i: float(sigmas[i] ** 2) for i in range(n_nodes)}
        self._noise_dist = self._make_noise_dist(self.noise_std)  # kept for back-compat
        self._node_noise_dists = {
            i: self._make_noise_dist(self._node_noise_stds[i]) for i in range(n_nodes)
        }

    # -- noise helpers --

    def _sample_node_noise_variances(self) -> Dict[int, float]:
        if self.noise_variance_range is None:
            return {}

        lo, hi = self.noise_variance_range
        if lo <= 0 or hi <= 0:
            raise ValueError("noise_variance_range must be strictly positive.")
        if hi < lo:
            raise ValueError("noise_variance_range must satisfy lo <= hi.")

        sampled = np.random.uniform(lo, hi, size=self.n_nodes)
        return {node: float(sampled[node]) for node in range(self.n_nodes)}

    def _make_noise_dist(self, noise_std: float):
        """Return a torch distribution for additive noise."""
        s = noise_std
        if self.noise_type == "gaussian":
            return torch.distributions.Normal(0, s)
        elif self.noise_type == "laplace":
            return torch.distributions.Laplace(0, s / np.sqrt(2))
        elif self.noise_type == "gumbel":
            return torch.distributions.Gumbel(0, np.sqrt(s) * np.sqrt(6) / np.pi)
        elif self.noise_type == "uniform":
            return torch.distributions.Uniform(-np.sqrt(3) * s, np.sqrt(3) * s)
        elif self.noise_type == "exponential":
            return torch.distributions.Exponential(1.0 / s)
        else:
            raise ValueError(f"Unknown noise_type: {self.noise_type!r}")

    def _sample_noise(self, n_samples: int, node: Optional[int] = None) -> torch.Tensor:
        noise_dist = self._noise_dist
        if node is not None and node in self._node_noise_dists:
            noise_dist = self._node_noise_dists[node]

        noise = noise_dist.sample((n_samples,))
        # Centre exponential noise
        if self.noise_type == "exponential":
            noise = noise - noise_dist.mean
        return noise

    # -- public interface --

    @property
    def node_names(self) -> List[str]:
        """Ordered list of variable names (``['X0', 'X1', ...]``)."""
        return [self._node_names[i] for i in range(len(self.dag.nodes))]

    @property
    def n_nodes(self) -> int:
        return len(self.dag.nodes)

    @property
    def n_edges(self) -> int:
        return len(self.dag.edges)

    def edge_list(self) -> List[Tuple[str, str]]:
        """Return edges as ``[(src_name, dst_name), ...]``."""
        return [
            (self._node_names[u], self._node_names[v])
            for u, v in self.dag.edges
        ]

    def adjacency_matrix(self) -> np.ndarray:
        """Return binary adjacency matrix ``A[i,j] = 1`` iff ``i -> j``."""
        n = self.n_nodes
        A = np.zeros((n, n), dtype=int)
        for u, v in self.dag.edges:
            A[u, v] = 1
        return A

    def weight_matrix(self) -> Optional[np.ndarray]:
        r"""Return the weighted adjacency matrix for linear SCMs.

        For a linear SCM :math:`X_j = \sum_i W_{ij} X_i + \varepsilon_j`,
        returns the :math:`(d, d)` matrix :math:`W` where
        :math:`W[i, j]` is the direct causal weight from variable *i*
        to variable *j*.

        Returns ``None`` for non-linear mechanisms (MLP) since the
        causal effect cannot be summarised by a single weight matrix.

        Returns
        -------
        np.ndarray or None
            Weighted adjacency matrix of shape ``(d, d)``, or ``None``
            for non-linear mechanisms.
        """
        if self.mechanism_type != "linear":
            return None

        from data.synthetic.edge_functions import LinearMechanism

        d = self.n_nodes
        W = np.zeros((d, d), dtype=np.float64)
        for node, mech in self._mechanisms.items():
            if not isinstance(mech, LinearMechanism):
                return None
            parents = self._parents[node]
            weights = mech.linear.weight.detach().cpu().numpy().ravel()
            for idx, parent in enumerate(parents):
                W[parent, node] = weights[idx]
        return W

    @torch.no_grad()
    def sample(self, n_samples: int) -> np.ndarray:
        """Sample observational data from the SCM.

        Parameters
        ----------
        n_samples : int
            Number of i.i.d. samples to draw.

        Returns
        -------
        np.ndarray
            Data array of shape ``(n_samples, n_nodes)``.
        """
        data: Dict[int, torch.Tensor] = {}

        for node in self._topo_order:
            eps = self._node_noise_dists[node].sample((n_samples,))
            if node in self.root_nodes:
                # Root nodes have no parents: X_root = ε_root, matching the paper's
                # X = B^T X + z convention where roots are simply z_root.
                vals = eps
            else:
                parents = self._parents[node]
                parent_data = torch.stack([data[p] for p in parents], dim=1)
                vals = self._mechanisms[node](parent_data) + eps
            data[node] = vals

        # Stack in node-index order
        result = torch.stack([data[i] for i in range(self.n_nodes)], dim=1)
        return result.numpy()

    def describe(self) -> Dict:
        """Return a metadata dictionary describing the SCM configuration."""
        mech_details = {}
        for node, mech in self._mechanisms.items():
            name = self._node_names[node]
            parents = [self._node_names[p] for p in self._parents[node]]
            mech_info: Dict[str, object] = {
                "parents": parents,
                "type": self.mechanism_type,
            }
            if hasattr(mech, "activation_name"):
                mech_info["activation"] = mech.activation_name
            mech_details[name] = mech_info

        return {
            "n_nodes": self.n_nodes,
            "n_edges": self.n_edges,
            "graph_type": "ER",  # could be tracked
            "mechanism_type": self.mechanism_type,
            "noise_type": self.noise_type,
            "noise_std": self.noise_std,
            "noise_variance_range": list(self.noise_variance_range)
            if self.noise_variance_range is not None else None,
            "node_noise_variances": {
                self._node_names[node]: variance
                for node, variance in self._node_noise_variances.items()
            } or None,
            "root_range": [self.root_lo, self.root_hi],
            "mechanisms": mech_details,
        }
