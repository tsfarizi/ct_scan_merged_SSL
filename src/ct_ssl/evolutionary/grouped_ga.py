"""Genetic algorithm for grouped model merging (5-dim or 10-dim genome)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..data.dataset import MultiViewTupleDataset, tuple_collate
from ..models.grouped_merger import GroupedMergedResNet
from .fitness import compute_fitness
from .genome import Genome


@dataclass
class GroupedEvolutionResult:
    best_lambda: np.ndarray
    """Best λ vector found (5-dim for 2-way, 10-dim for 3-way)."""

    group_ids: List[str]
    best_fitness: float
    history: List[dict] = field(default_factory=list)
    n_experts: int = 2


def evolve_grouped(
    model: GroupedMergedResNet,
    dataset: MultiViewTupleDataset,
    device: str,
    n_generations: int = 20,
    population: int = 8,
    sigma: float = 0.15,
    elitism: int = 1,
    calibration_tuples: int = 16,
    seed: int = 0,
    progress_cb: Optional[Callable[[dict], None]] = None,
) -> GroupedEvolutionResult:
    """Run (μ+λ) GA on the grouped λ vector.

    The genome dimensionality is determined by the model:
      - 2-way merge: 5-dim (one λ per group)
      - 3-way merge: 10-dim (two λ per group: λ_B, λ_C)

    The fitness function is :func:`compute_fitness` evaluated on the
    aligned 3-view tuples — these are the multi-view anchors that the
    Phase 1 experts were *not* trained on, so they calibrate the merge.
    """
    rng = np.random.default_rng(seed)
    genome_dim = model.genome_dim
    n_experts = model.n_experts

    # Default anchor: equal weighting for all experts
    anchor_val = 1.0 / n_experts if n_experts == 3 else 0.5
    # For 3-way: [1/3, 1/3, 1/3, 1/3, ...] (λ_B, λ_C per group)
    # For 2-way: [0.5, 0.5, ...]
    pop: List[Genome] = [Genome.from_value(genome_dim, anchor_val)]
    for _ in range(population - 1):
        g = Genome.random(genome_dim, rng).mutate(rng, sigma=sigma, p=1.0)
        pop.append(g)

    # Calibration loader for BN refit + fitness eval.
    n_cal = min(calibration_tuples, len(dataset))
    sub_indices = list(range(n_cal))
    sub = torch.utils.data.Subset(dataset, sub_indices)
    cal_loader = DataLoader(
        sub, batch_size=min(4, n_cal), shuffle=True, num_workers=0, collate_fn=tuple_collate
    )

    history: List[dict] = []
    best_so_far = -float("inf")
    best_vec = pop[0].vec.copy()

    for gen in range(n_generations):
        # Evaluate
        for g in pop:
            if g.fitness < 0:
                with torch.no_grad():
                    model.set_lambda(g.as_tensor(device))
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

        # Next generation
        new_pop: List[Genome] = []
        for elite in pop[:elitism]:
            new_pop.append(Genome(vec=elite.vec.copy(), fitness=elite.fitness))

        def tournament() -> Genome:
            k = 3
            sel = list(rng.choice(pop, size=k, replace=False))
            sel.sort(key=lambda x: x.fitness, reverse=True)
            return sel[0]

        while len(new_pop) < population:
            a = tournament()
            b = tournament()
            child = Genome.crossover(a, b, rng).mutate(rng, sigma=sigma, p=0.25)
            new_pop.append(child)
        pop = new_pop

    # Apply best
    with torch.no_grad():
        model.set_lambda(torch.from_numpy(best_vec).to(device, non_blocking=True))
    model.calibrate_bn(cal_loader, device=device, momentum=1.0)

    return GroupedEvolutionResult(
        best_lambda=best_vec,
        group_ids=list(model.group_ids),
        best_fitness=best_so_far,
        history=history,
        n_experts=n_experts,
    )
