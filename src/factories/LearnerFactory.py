"""Simple factory for structure learners.

This module provides a small helper `create_learner` used by the
experiment runner to instantiate different structure-learning
algorithms by name. Keep this intentionally minimal so adding new
learners is straightforward.
"""
from __future__ import annotations

from typing import Any


def create_learner(name: str = "dagma", **kwargs) -> Any:
    """Create and return a structure learner instance.

    Parameters
    ----------
    name : str
        Learner identifier (case-insensitive). Current options:
        - "dagma" : DAGMA implementation (linear/nonlinear variants).
    **kwargs
        Forwarded to the learner constructor.
    """
    n = name.lower()
    if n in ("dagma", "dagma_learner"):
        # Lazy import so importing this module doesn't pull heavy deps
        from structure_learners.dagma_learner import DAGMA

        return DAGMA(**kwargs)
    if n in ("dagma_nll", "dagma-nll", "dagma_nll_learner"):
        from structure_learners.dagma_nll_learner import DAGMA_NLL

        return DAGMA_NLL(**kwargs)
    if n in ("notears", "notears_learner"):
        from structure_learners.notears_learner import NOTEARS

        return NOTEARS(**kwargs)
    if n in ("notears_alm", "notears-alm", "notears_alm_learner"):
        from structure_learners.notears_alm_learner import NOTEARS_ALM

        return NOTEARS_ALM(**kwargs)

    raise ValueError(
        f"Unknown learner name '{name}'. Supported: dagma, dagma_nll, notears, notears_alm"
    )
