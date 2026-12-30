"""Simula Level Ratio Coverage and Blind-Spot Detection."""

from __future__ import annotations

from typing import Any

from simula_eval.models import Taxonomy, VoiceScenario


def compute_level_ratio_coverage(
    taxonomies: list[Taxonomy],
    scenarios: list[VoiceScenario],
) -> tuple[dict[str, dict[str, Any]], dict[str, list[str]]]:
    """Compute Level Ratio Coverage per taxonomy depth and list zero-hit blind spots."""
    used_labels_by_factor: dict[str, set[str]] = {}
    for scn in scenarios:
        for factor, label in scn.taxonomy_tags.items():
            used_labels_by_factor.setdefault(factor, set()).add(label.strip().lower())

    coverage_by_depth: dict[str, dict[str, Any]] = {}
    blind_spots: dict[str, list[str]] = {}

    for tax in taxonomies:
        used = used_labels_by_factor.get(tax.factor, set())
        by_depth: dict[int, list[str]] = {}
        for node in tax.root.iter_nodes():
            if node.depth == 0:
                continue
            by_depth.setdefault(node.depth, []).append(node.label)

        factor_cov: dict[str, Any] = {}
        uncovered: list[str] = []
        for depth in sorted(by_depth):
            labels = by_depth[depth]
            hit = [lbl for lbl in labels if lbl.strip().lower() in used]
            miss = [lbl for lbl in labels if lbl.strip().lower() not in used]
            uncovered.extend(miss)
            factor_cov[f"depth_{depth}"] = {
                "covered": len(hit),
                "total": len(labels),
                "ratio": round(len(hit) / len(labels), 3) if labels else 0.0,
            }

        coverage_by_depth[tax.factor] = factor_cov
        if uncovered:
            blind_spots[tax.factor] = uncovered

    return coverage_by_depth, blind_spots
