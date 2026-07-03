"""Evolutionary subpackage."""

from .genome import Genome
from .fitness import compute_fitness
from .ga import evolve, EvolutionResult
from .grouped_ga import evolve_grouped, GroupedEvolutionResult

__all__ = [
    "Genome",
    "compute_fitness",
    "evolve",
    "EvolutionResult",
    "evolve_grouped",
    "GroupedEvolutionResult",
]
