"""Optimization adapters, search utilities and Pareto analysis."""

from .adapter import optimizers, solve
from .parameters import ParameterCodec
from .pareto import dominates, pareto_front, scalarize
from .search import MultiObjectiveSearch
from .space import SearchSpace

__all__ = [
    "optimizers",
    "solve",
    "ParameterCodec",
    "SearchSpace",
    "dominates",
    "pareto_front",
    "scalarize",
    "MultiObjectiveSearch",
]
