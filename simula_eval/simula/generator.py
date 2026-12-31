"""Simula Algorithm 2: Controlled, Explainable Scenario Generation with Complexify & Critic."""

from __future__ import annotations

import random
import uuid
from typing import Any

from simula_eval.models import SamplingStrategy, Taxonomy, TaxonomyNode, VoiceScenario


def default_sampling_strategies(taxonomies: list[Taxonomy]) -> list[SamplingStrategy]:
    """Create balanced default strategies (normal, stress, adversarial)."""
    all_factors = [t.factor for t in taxonomies]
    return [
        SamplingStrategy(
            name="standard_coverage",
            description="Realistic everyday customer interactions across core factors.",
            factors=all_factors,
            weight=0.60,
        ),
        SamplingStrategy(
            name="edge_case_stress",
            description="Deep leaf nodes combining tricky policies, emotions, and noisy audio.",
            factors=all_factors,
            weight=0.40,
        ),
    ]


def _sample_node_from_taxonomy(
    taxonomy: Taxonomy,
    rng: random.Random,
    prefer_deep: bool = False,
) -> TaxonomyNode:
    nodes = [n for n in taxonomy.root.iter_nodes() if n.depth > 0]
    if not nodes:
        return taxonomy.root
    if prefer_deep:
        max_d = max(n.depth for n in nodes)
        deep_nodes = [n for n in nodes if n.depth == max_d]
        return rng.choice(deep_nodes)
    return rng.choice(nodes)


def sample_mix(
    taxonomies: list[Taxonomy],
    strategies: list[SamplingStrategy],
    rng: random.Random,
) -> tuple[SamplingStrategy, dict[str, str]]:
    """Sample a weighted strategy and one compatible node per factor."""
    weights = [max(0.01, s.weight) for s in strategies]
    strategy = rng.choices(strategies, weights=weights, k=1)[0]
    tax_by_factor = {t.factor: t for t in taxonomies}
    prefer_deep = "stress" in strategy.name.lower() or "edge" in strategy.name.lower()
    mix: dict[str, str] = {}
    for factor in strategy.factors:
        tax = tax_by_factor.get(factor)
        if tax is not None:
            node = _sample_node_from_taxonomy(tax, rng=rng, prefer_deep=prefer_deep)
            mix[factor] = node.label
    return strategy, mix


def _generate_meta_prompts(
    generator: Any,
    agent_description: str,
    strategy: SamplingStrategy,
    mix: dict[str, str],
    k: int,
) -> list[str]:
    system = (
        "You generate diverse voice-call scenario meta-prompts from taxonomy requirements. "
        "Return ONLY valid JSON: {\"scenarios\": [\"...\"]}. "
        "Each scenario must be distinct and strictly honor all given taxonomy requirements."
    )
    user = (
        f"Agent under test:\n{agent_description}\n\n"
        f"Sampling strategy: {strategy.name} — {strategy.description}\n"
        f"Taxonomy requirements: {mix}\n\n"
        f"Generate {k} distinct concrete voice-call scenario outlines."
    )
    data = generator.complete_json(system=system, user=user, temperature=0.7)
    prompts = [str(s).strip() for s in data.get("scenarios", []) if str(s).strip()]
    return prompts or [f"Voice call covering {mix}"]


def _complexify(generator: Any, meta_prompt: str, agent_description: str) -> str:
    system = (
        "You are Simula's Complexify step. Make this voice-call scenario harder and more "
        "realistic WITHOUT dropping its original requirements: add multi-turn constraints, "
        "hesitation/ambiguity, conflicting requests, policy traps, or mid-sentence interruptions. "
        "Return ONLY the upgraded scenario outline as plain text."
    )
    user = f"Agent:\n{agent_description}\n\nOriginal scenario:\n{meta_prompt}"
    text = generator.complete(system=system, user=user, temperature=0.6, max_tokens=1200)
    return (text or meta_prompt).strip()


def _materialize_scenario(
    generator: Any,
    agent_description: str,
    meta_prompt: str,
    mix: dict[str, str],
    complexified: bool,
) -> dict[str, Any]:
    system = (
        "Convert a scenario outline into a structured voice-agent test specification. "
        "Return ONLY valid JSON with keys: "
        "title, persona, caller_goal, opening_line, expected_behavior, policy_checks (list of strings), "
        "audio_condition ('clean' | 'office' | 'cafe' | 'street'), snr_db (number 5-30), "
        "telephony_filter (boolean), interruption_style ('none' | 'barge_in')."
    )
    user = (
        f"Agent:\n{agent_description}\n\n"
        f"Taxonomy tags: {mix}\n"
        f"Scenario outline:\n{meta_prompt}\n"
        f"Complexified: {complexified}"
    )
    return generator.complete_json(system=system, user=user, temperature=0.4)


def _critique_scenario(
    critic: Any,
    scenario: dict[str, Any],
    meta_prompt: str,
    mix: dict[str, str],
) -> tuple[bool, str]:
    system = (
        "You are a Simula Scenario Critic. Check whether the scenario fulfills ALL required "
        "taxonomy tags, has a clear testable rubric (expected_behavior + policy_checks), "
        "and is realistic for a voice call. "
        "Keep the explanation concise (1-2 short sentences). "
        "Return ONLY valid JSON: {\"verdict\": \"satisfying\" | \"unsatisfying\", \"explanation\": \"...\"}."
    )
    user = (
        f"Required taxonomy tags: {mix}\n"
        f"Meta-prompt: {meta_prompt}\n"
        f"Scenario JSON: {scenario}"
    )
    data = critic.complete_json(system=system, user=user, temperature=0.1)
    verdict = str(data.get("verdict", "")).strip().lower()
    return verdict == "satisfying", str(data.get("explanation", "")).strip()


def _refine_scenario(
    generator: Any,
    scenario: dict[str, Any],
    meta_prompt: str,
    explanation: str,
) -> dict[str, Any]:
    system = (
        "Fix the voice-call scenario JSON to address the critic's explanation. "
        "Return ONLY valid JSON with the exact same keys."
    )
    user = (
        f"Meta-prompt: {meta_prompt}\n"
        f"Previous scenario: {scenario}\n"
        f"Critic feedback: {explanation}"
    )
    return generator.complete_json(system=system, user=user, temperature=0.3)


def generate_scenarios(
    generator: Any,
    critic: Any,
    agent_description: str,
    taxonomies: list[Taxonomy],
    target_count: int = 8,
    strategies: list[SamplingStrategy] | None = None,
    scenarios_per_mix: int = 2,
    complexify_ratio: float = 0.5,
    max_refine_retries: int = 2,
    max_turns: int = 4,
    seed: int = 42,
) -> list[VoiceScenario]:
    """Generate validated voice scenarios using Simula Algorithm 2."""
    rng = random.Random(seed)
    active_strategies = strategies or default_sampling_strategies(taxonomies)
    accepted: list[VoiceScenario] = []
    attempts = 0
    max_attempts = target_count * 4

    while len(accepted) < target_count and attempts < max_attempts:
        attempts += 1
        strategy, mix = sample_mix(taxonomies, active_strategies, rng)
        meta_prompts = _generate_meta_prompts(
            generator=generator,
            agent_description=agent_description,
            strategy=strategy,
            mix=mix,
            k=max(1, scenarios_per_mix),
        )
        meta_prompt = rng.choice(meta_prompts)

        complexified = rng.random() < complexify_ratio
        if complexified:
            meta_prompt = _complexify(generator, meta_prompt, agent_description)

        raw = _materialize_scenario(generator, agent_description, meta_prompt, mix, complexified)
        ok = False
        for _ in range(max_refine_retries + 1):
            ok, explanation = _critique_scenario(critic, raw, meta_prompt, mix)
            if ok:
                break
            raw = _refine_scenario(generator, raw, meta_prompt, explanation)

        if not ok:
            print(f"  [Attempt {attempts}] Scenario rejected by critic, retrying...", flush=True)
            continue

        scenario_id = f"scn_{len(accepted) + 1:03d}_{uuid.uuid4().hex[:6]}"
        audio_cond = str(raw.get("audio_condition", "clean")).lower()
        if audio_cond not in ("clean", "office", "cafe", "street"):
            audio_cond = "office"
        interruption = str(raw.get("interruption_style", "none")).lower()
        if interruption not in ("none", "barge_in"):
            interruption = "none"

        accepted.append(
            VoiceScenario(
                id=scenario_id,
                title=str(raw.get("title", f"Scenario {len(accepted) + 1}")).strip(),
                persona=str(raw.get("persona", "Caller")).strip(),
                caller_goal=str(raw.get("caller_goal", "")).strip(),
                opening_line=str(raw.get("opening_line", "Hello?")).strip(),
                expected_behavior=str(raw.get("expected_behavior", "")).strip(),
                policy_checks=[str(p).strip() for p in raw.get("policy_checks", []) if str(p).strip()],
                taxonomy_tags=mix,
                audio_condition=audio_cond,
                snr_db=float(raw.get("snr_db", 22.0 if audio_cond == "clean" else 12.0)),
                telephony_filter=bool(raw.get("telephony_filter", audio_cond != "clean")),
                interruption_style=interruption,
                max_turns=max_turns,
                complexified=complexified,
            )
        )
        print(
            f"  [Scenario {len(accepted)}/{target_count}] Accepted: {accepted[-1].title} ({audio_cond}, snr={accepted[-1].snr_db:.0f}dB)",
            flush=True,
        )

    return accepted
