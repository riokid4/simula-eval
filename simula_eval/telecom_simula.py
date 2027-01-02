"""Thin adapter connecting the pure seedless SimulaCoreEngine to any agent evaluation run.

Zero hardcoded issue catalogs, zero hardcoded taxonomy trees, zero hardcoded fallback personas.
"""

from __future__ import annotations

from typing import Any

from simula_eval.simula_core import (
    FactorTaxonomy,
    SamplingStrategy,
    SimulaCoreEngine,
    SimulaSample,
    TaxonomyNode,
)

__all__ = [
    "FactorTaxonomy",
    "SamplingStrategy",
    "SimulaCoreEngine",
    "SimulaSample",
    "TaxonomyNode",
    "FullSimulaEngine",
]


class FullSimulaEngine(SimulaCoreEngine):
    """Alias for backward compatibility — delegates 100% to pure seedless SimulaCoreEngine."""

    def run_seedless_pipeline(
        self,
        instructions: str,
        depth: int = 2,
        n_factors: int = 4,
        best_of_n: int = 2,
        n_samples: int = 5,
        complexity_ratio: float = 0.5,
        meta_prompts_per_mix: int = 3,
        use_double_critic: bool = True,
        sample_data: list[Any] | None = None,
        seed: int = 42,
    ) -> dict[str, Any]:
        taxonomies = self.build_taxonomies(
            instructions=instructions,
            depth=depth,
            n_factors=n_factors,
            best_of_n=best_of_n,
            sample_data=sample_data,
        )
        strategies = self.build_sampling_strategies(instructions, taxonomies)
        samples = self.generate_samples(
            instructions=instructions,
            taxonomies=taxonomies,
            n_samples=n_samples,
            complexity_ratio=complexity_ratio,
            meta_prompts_per_mix=meta_prompts_per_mix,
            use_critic=True,
            use_double_critic=use_double_critic,
            strategies=strategies,
            seed=seed,
        )
        elo_leaderboard = self.score_calibrated_complexity(
            instructions=instructions,
            samples=samples,
            seed=seed,
        )
        coverage = self.compute_level_ratio_coverage(taxonomies, samples)
        return {
            "instructions": instructions,
            "taxonomies": [t.to_dict() for t in taxonomies],
            "strategies": [s.to_dict() for s in strategies],
            "samples": samples,
            "elo_leaderboard": elo_leaderboard,
            "coverage": coverage,
        }
