"""Genetic-algorithm evolution of the per-block λ vector."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..data.dataset import MultiViewTupleDataset, tuple_collate
from ..models.merger import MergedResNet
from .fitness import compute_fitness
from .genome import Genome


@dataclass
class EvolutionResult:
    best_lambda: np.ndarray
    block_ids: List[str]
    best_fitness: float
    history: List[dict] = field(default_factory=list)


def evolve(
    model: MergedResNet,
    dataset: MultiViewTupleDataset,
    device: str,
    n_generations: int = 20,
    population: int = 8,
    sigma: float = 0.15,
    elitism: int = 1,
    calibration_tuples: int = 8,
    seed: int = 0,
    progress_cb: Optional[Callable[[dict], None]] = None,
) -> EvolutionResult:
    """Run a simple (μ+λ) genetic algorithm on the per-block λ vector."""
    rng = np.random.default_rng(seed)
    n_blocks = model.n_blocks

    # Initial population: anchor at 0.5, then 7 random perturbations.
    pop: List[Genome] = [Genome.from_value(n_blocks, 0.5)]
    for _ in range(population - 1):
        g = Genome.random(n_blocks, rng).mutate(rng, sigma=sigma, p=1.0)
        pop.append(g)

    history: List[dict] = []
    best_so_far = -float("inf")
    best_vec = pop[0].vec.copy()

    # Build a small calibration loader for BN refit + fitness.
    n_cal = min(calibration_tuples, len(dataset))
    sub_indices = list(range(n_cal))
    sub = torch.utils.data.Subset(dataset, sub_indices)
    cal_loader = DataLoader(
        sub, batch_size=min(4, n_cal), shuffle=True, num_workers=0, collate_fn=tuple_collate,
    )

    for gen in range(n_generations):
        # Evaluate
        for g in pop:
            if g.fitness < 0:  # not yet evaluated
                with torch.no_grad():
                    model.set_lambda(g.as_tensor())
                # Refit BN running stats (essential for cross-architecture merges)
                model.calibrate_bn(cal_loader, device=device, momentum=1.0)
                g.fitness = compute_fitness(
                    model=model,
                    dataset=dataset,
                    device=device,
                    n_tuples=calibration_tuples,
                )
        pop.sort(key=lambda x: x.fitness, reverse=True)
        if pop[0].fitness > best_so_far:
            best_so_far = pop[0].fitness
            best_vec = pop[0].vec.copy()
        gen_log = {
            "gen": gen,
            "best": float(pop[0].fitness),
            "mean": float(np.mean([g.fitness for g in pop])),
            "worst": float(pop[-1].fitness),
            "best_lambda": pop[0].vec.tolist(),
        }
        history.append(gen_log)
        if progress_cb is not None:
            try:
                progress_cb(gen_log)
            except Exception:
                pass

        # Next generation: elitism + tournament selection + crossover/mutation
        new_pop: List[Genome] = []
        for elite in pop[:elitism]:
            new_pop.append(Genome(vec=elite.vec.copy(), fitness=elite.fitness))
        # tournament
        def tournament() -> Genome:
            k = 3
            sel = list(rng.choice(pop, size=k, replace=False))
            sel.sort(key=lambda x: x.fitness, reverse=True)
            return sel[0]
        while len(new_pop) < population:
            a = tournament()
            b = tournament()
            child = Genome.crossover(a, b, rng).mutate(rng, sigma=sigma, p=0.2)
            new_pop.append(child)
        pop = new_pop

    # Apply best
    with torch.no_grad():
        model.set_lambda(torch.from_numpy(best_vec).to(device, non_blocking=True))
    # Refit BN one final time on the best λ.
    model.calibrate_bn(cal_loader, device=device, momentum=1.0)

    return EvolutionResult(
        best_lambda=best_vec,
        block_ids=list(model.block_ids),
        best_fitness=best_so_far,
        history=history,
    )
