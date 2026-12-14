"""
Causal mechanism functions for SCM edges.

Each mechanism maps parent values (n_samples, n_parents) -> child values (n_samples,).
Two types are provided:
  - LinearMechanism: weighted linear combination of parents
  - MLPMechanism:    random MLP with a randomly-chosen activation function
"""

import random
from typing import Dict, Optional

import torch
import torch.nn as nn


class LinearMechanism(nn.Module):
    """Weighted linear combination of parent values.

    Weights are sampled uniformly from ``[-uniform_u, -uniform_l] U [uniform_l, uniform_u]``
    so that they are bounded away from zero (non-trivial edge strengths).

    Parameters
    ----------
    in_dim : int
        Number of parent variables.
    uniform_l : float
        Lower bound on absolute weight.
    uniform_u : float
        Upper bound on absolute weight.
    bias : bool
        Whether to include a bias term.
    """

    def __init__(
        self,
        in_dim: int = 1,
        uniform_l: float = 0.5,   # was 0.25
        uniform_u: float = 1.0,
        bias: bool = False,
    ):
        super().__init__()
        self.linear = nn.Linear(in_dim, 1, bias=bias)

        # Initialise weights away from zero
        with torch.no_grad():
            for p in self.linear.parameters():
                if p.dim() == 2:  # weight matrix
                    sign = torch.where(
                        torch.rand_like(p) < 0.5,
                        torch.tensor(-1.0),
                        torch.tensor(1.0),
                    )
                    magnitude = torch.empty_like(p).uniform_(uniform_l, uniform_u)
                    p.copy_(sign * magnitude)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (n_samples, in_dim) -> (n_samples,)"""
        return self.linear(x).squeeze(-1)


class MLPMechanism(nn.Module):
    """Random MLP causal mechanism.

    A small MLP with randomly-chosen activation function from
    {ReLU, Tanh, Sigmoid, Softplus, Identity}.

    Parameters
    ----------
    in_dim : int
        Number of parent variables.
    hidden_dim : int
        Width of each hidden layer.
    n_hidden_layers : int
        Number of hidden layers (>= 1).
    init_std : float
        Standard deviation for weight initialisation.
    bias : bool
        Whether to include bias terms.
    """

    ACTIVATIONS = {
        "relu": nn.ReLU,
        "tanh": nn.Tanh,
        "sigmoid": nn.Sigmoid,
        "softplus": nn.Softplus,
        "identity": nn.Identity,
    }

    def __init__(
        self,
        in_dim: int = 1,
        hidden_dim: int = 10,
        n_hidden_layers: int = 2,
        init_std: float = 1.0,
        bias: bool = False,
    ):
        super().__init__()

        act_name = random.choice(list(self.ACTIVATIONS.keys()))
        act_cls = self.ACTIVATIONS[act_name]
        self.activation_name = act_name

        layers = []
        # Input -> first hidden
        layers.append(nn.Linear(in_dim, hidden_dim, bias=bias))
        layers.append(act_cls())
        # Additional hidden layers
        for _ in range(n_hidden_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim, bias=bias))
            layers.append(act_cls())
        # Output layer
        layers.append(nn.Linear(hidden_dim, 1, bias=bias))
        self.mlp = nn.Sequential(*layers)

        # Initialise weights
        with torch.no_grad():
            for p in self.mlp.parameters():
                if p.dim() == 2:
                    nn.init.normal_(p, mean=0.0, std=init_std)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (n_samples, in_dim) -> (n_samples,)"""
        return self.mlp(x).squeeze(-1).float()


def create_mechanism(
    mechanism_type: str,
    in_dim: int,
    params: Optional[Dict] = None,
) -> nn.Module:
    """Factory: create a causal mechanism by name.

    Parameters
    ----------
    mechanism_type : str
        ``'linear'`` or ``'mlp'``.
    in_dim : int
        Number of parent variables.
    params : dict, optional
        Extra keyword arguments forwarded to the mechanism constructor.

    Returns
    -------
    nn.Module
        A mechanism callable ``(n_samples, in_dim) -> (n_samples,)``.
    """
    params = dict(params) if params else {}
    params["in_dim"] = in_dim

    if mechanism_type.lower() == "linear":
        return LinearMechanism(**{k: v for k, v in params.items()
                                  if k in ("in_dim", "uniform_l", "uniform_u", "bias")})
    elif mechanism_type.lower() == "mlp":
        return MLPMechanism(**{k: v for k, v in params.items()
                               if k in ("in_dim", "hidden_dim", "n_hidden_layers",
                                        "init_std", "bias")})
    else:
        raise ValueError(f"Unknown mechanism type: {mechanism_type!r}. "
                         f"Choose 'linear' or 'mlp'.")
