"""Simula Algorithm 1: Reasoning-Driven Taxonomy Generation (BFS + Best-of-N + Critic + Plan)."""

from __future__ import annotations

import re
from typing import Any

from simula_eval.models import Taxonomy, TaxonomyNode


def _slug(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return cleaned[:40] or "node"


def propose_factors(
    generator: Any,
    agent_description: str,
    max_factors: int = 5,
    seed_factors: list[str] | None = None,
) -> list[str]:
    if seed_factors:
        return seed_factors[:max_factors]

    system = (
        "You are a Simula taxonomy architect designing voice-agent evaluation coverage. "
        "Return ONLY valid JSON: {\"factors\": [\"...\"]}. "
        "Identify prime orthogonal factors of variation for testing this voice AI agent "
        "(for example: User Intent, Caller Persona & Emotion, Policy/Compliance Edge Case, "
        "Audio/Speech Condition, Conversational Disruption)."
    )
    user = (
        f"Agent description:\n{agent_description}\n\n"
        f"Return up to {max_factors} distinct prime factors."
    )
    data = generator.complete_json(system=system, user=user, temperature=0.4)
    factors = [str(f).strip() for f in data.get("factors", []) if str(f).strip()]
    return factors[:max_factors]


def _propose_children_best_of_n(
    generator: Any,
    agent_description: str,
    node: TaxonomyNode,
    ancestors: list[str],
    siblings: list[str],
    plan: str,
    best_of_n: int,
    max_children: int,
) -> list[dict[str, str]]:
    system = (
        "You expand one node in a hierarchical evaluation taxonomy. "
        "Return ONLY valid JSON: {\"children\": [{\"label\": \"...\", \"description\": \"...\"}]}. "
        "Be specific, mutually distinct, and realistic for voice AI testing."
    )
    collected: list[dict[str, str]] = []
    for i in range(max(1, best_of_n)):
        user = (
            f"Domain / Agent:\n{agent_description}\n\n"
            f"Current node: {node.label} (depth {node.depth})\n"
            f"Ancestors: {ancestors}\n"
            f"Existing siblings: {siblings}\n"
            f"Level plan: {plan}\n"
            f"Propose up to {max_children} distinct child nodes (proposal pass {i + 1}/{best_of_n})."
        )
        data = generator.complete_json(system=system, user=user, temperature=0.6 + 0.1 * (i % 3))
        for item in data.get("children", []):
            if isinstance(item, dict) and str(item.get("label", "")).strip():
                collected.append(
                    {
                        "label": str(item["label"]).strip(),
                        "description": str(item.get("description", "")).strip(),
                    }
                )
    return collected


def _critique_children(
    critic: Any,
    agent_description: str,
    node: TaxonomyNode,
    ancestors: list[str],
    raw_children: list[dict[str, str]],
    max_children: int,
) -> list[dict[str, str]]:
    system = (
        "You are a Simula Taxonomy Critic. Refine proposed child nodes by removing "
        "irrelevant or duplicate entries, merging near-duplicates, sharpening vague labels, "
        "and adding any glaring missing edge case. "
        "Return ONLY valid JSON: {\"children\": [{\"label\": \"...\", \"description\": \"...\"}]}."
    )
    user = (
        f"Domain / Agent:\n{agent_description}\n\n"
        f"Parent node: {node.label} (ancestors: {ancestors})\n"
        f"Candidate child nodes:\n{raw_children}\n\n"
        f"Return 2 to {max_children} clean, sound, non-redundant child nodes."
    )
    data = critic.complete_json(system=system, user=user, temperature=0.2)
    refined: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in data.get("children", []):
        if not isinstance(item, dict):
            continue
        label = str(item.get("label", "")).strip()
        if not label or label.lower() in seen:
            continue
        seen.add(label.lower())
        refined.append(
            {
                "label": label,
                "description": str(item.get("description", "")).strip(),
            }
        )
    return refined[:max_children]


def _generate_level_plan(
    generator: Any,
    agent_description: str,
    factor: str,
    next_level_nodes: list[TaxonomyNode],
) -> str:
    labels = [n.label for n in next_level_nodes[:30]]
    system = (
        "You write a concise 1-2 sentence granularity plan so the next level of a taxonomy "
        "expands consistently across all branches. Return ONLY plain text."
    )
    user = (
        f"Agent: {agent_description}\n"
        f"Factor: {factor}\n"
        f"Nodes at current level: {labels}\n"
        "Write a brief consistency plan for expanding the next level."
    )
    text = generator.complete(system=system, user=user, temperature=0.2, max_tokens=1024)
    return (text or f"Expand '{factor}' consistently into specific, realistic voice-agent test cases.").strip()


def build_taxonomies(
    generator: Any,
    critic: Any,
    agent_description: str,
    depth: int = 2,
    best_of_n: int = 2,
    max_factors: int = 5,
    max_children: int = 4,
    seed_factors: list[str] | None = None,
) -> list[Taxonomy]:
    """Build breadth-first taxonomies using Simula Algorithm 1."""
    factors = propose_factors(
        generator=generator,
        agent_description=agent_description,
        max_factors=max_factors,
        seed_factors=seed_factors,
    )

    taxonomies: list[Taxonomy] = []
    for f_idx, factor in enumerate(factors, start=1):
        print(f"[Taxonomy] Factor {f_idx}/{len(factors)}: {factor}", flush=True)
        root_id = f"{_slug(factor)}_d0"
        root = TaxonomyNode(id=root_id, label=factor, depth=0, description=f"Root factor: {factor}")
        current_level = [root]
        plan = f"Expand '{factor}' into realistic, distinct voice-agent evaluation categories."

        for d in range(1, max(1, depth) + 1):
            next_level: list[TaxonomyNode] = []
            print(f"  [Depth {d}/{depth}] Expanding {len(current_level)} node(s)...", flush=True)
            for node in current_level:
                ancestors = [factor] if node.depth == 0 else [factor, node.label]
                siblings = [n.label for n in current_level if n.id != node.id]
                raw_children = _propose_children_best_of_n(
                    generator=generator,
                    agent_description=agent_description,
                    node=node,
                    ancestors=ancestors,
                    siblings=siblings,
                    plan=plan,
                    best_of_n=best_of_n,
                    max_children=max_children,
                )
                refined = _critique_children(
                    critic=critic,
                    agent_description=agent_description,
                    node=node,
                    ancestors=ancestors,
                    raw_children=raw_children,
                    max_children=max_children,
                )
                for idx, child_data in enumerate(refined):
                    child = TaxonomyNode(
                        id=f"{node.id}_{_slug(child_data['label'])}_{idx}",
                        label=child_data["label"],
                        depth=d,
                        parent_id=node.id,
                        description=child_data["description"],
                    )
                    node.children.append(child)
                    next_level.append(child)

            if d < depth and next_level:
                plan = _generate_level_plan(generator, agent_description, factor, next_level)
            current_level = next_level

        taxonomies.append(Taxonomy(factor=factor, root=root))

    return taxonomies
