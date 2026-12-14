from abc import ABC, abstractmethod
from typing import List, Optional

import numpy as np
from pandas import DataFrame

from explainer import Explanation
from penalties import Penalty


class StructureLearner(ABC):
    """Abstract base class for causal structure learning algorithms."""

    graph: Optional[np.ndarray] = None
    """Binary adjacency matrix of the estimated causal graph."""

    columns: Optional[List[str]] = None
    """Column (node) names corresponding to each row/column of *graph*."""

    def __init__(self, **kwargs):
        """Initialize the structure learner with configuration parameters."""
        pass

    @abstractmethod
    def fit(self, data: DataFrame) -> None:
        """
        Learn causal structure from data.

        Args:
            data: Input data for structure learning
        """
        pass

    @abstractmethod
    def fit_with_explanations(
        self,
        data: DataFrame,
        explanations: Optional[List[Explanation]] = None,
        penalties: Optional[List[Penalty]] = None,
        normalize_penalties: bool = True,
        **kwargs,
    ) -> None:
        """
        Learn causal structure from data incorporating expert feedback.

        Explanations are converted into penalty constraints that are added
        to the structure-learning objective.  Pre-built penalties can also
        be supplied directly.

        Subclasses may accept extra keyword arguments for
        algorithm-specific tuning (e.g. coefficients that control how
        explanations are translated into penalties).

        Args:
            data: Input data for structure learning.
            explanations: :class:`~explainer.Explanation` objects that the
                learner converts into penalty constraints.
            penalties: Pre-built :class:`~penalties.Penalty` instances
                added on top of the explanation-derived ones.
            normalize_penalties: When ``True`` (default), rescale each
                penalty's coefficient so the total penalty budget stays
                constant regardless of how many penalties accumulate.
                The implementation is learner-specific.
            **kwargs: Algorithm-specific parameters.
        """
        pass