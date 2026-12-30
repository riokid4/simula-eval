"""Simula Algorithm 3: Calibrated Complexity Scoring (Batch-wise Relative Scores -> Elo)."""

from __future__ import annotations

import random
from typing import Any

from simula_eval.models import VoiceScenario


def prepare_batches(
    item_ids: list[str],
    batch_size: int = 5,
    appearances_per_item: int = 5,
    seed: int = 42,
) -> list[list[str]]:
    """Schedule overlapping batches so each scenario appears ~K times."""
    if not item_ids:
        return []
    rng = random.Random(seed)
    bs = max(2, min(batch_size, len(item_ids)))
    if len(item_ids) == 1:
        return [list(item_ids)]

    pool = list(item_ids) * max(1, appearances_per_item)
    rng.shuffle(pool)

    batches: list[list[str]] = []
    for i in range(0, len(pool), bs):
        chunk = list(dict.fromkeys(pool[i : i + bs]))
        if len(chunk) < 2:
            filler = next((x for x in item_ids if x not in chunk), None)
            if filler:
                chunk.append(filler)
        batches.append(chunk)
    return batches


def compute_elo_ratings(
    batch_scores: list[dict[str, float]],
    initial_rating: float = 1000.0,
    k_factor: float = 24.0,
) -> dict[str, float]:
    """Convert batch-wise relative scores into pairwise Elo ratings."""
    ratings: dict[str, float] = {}
    for scores in batch_scores:
        for item_id in scores:
            ratings.setdefault(item_id, initial_rating)

    for scores in batch_scores:
        ids = list(scores.keys())
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                a, b = ids[i], ids[j]
                sa, sb = scores[a], scores[b]
                if sa == sb:
                    outcome_a = 0.5
                else:
                    outcome_a = 1.0 if sa > sb else 0.0
                expected_a = 1.0 / (1.0 + 10.0 ** ((ratings[b] - ratings[a]) / 400.0))
                delta = k_factor * (outcome_a - expected_a)
                ratings[a] += delta
                ratings[b] -= delta
    return ratings


def assign_difficulty_tiers(scenarios: list[VoiceScenario]) -> None:
    """Bucket scenarios into easy / medium / hard tertiles by Elo rating."""
    if not scenarios:
        return
    ordered = sorted(scenarios, key=lambda s: s.elo_rating)
    n = len(ordered)
    for idx, scn in enumerate(ordered):
        frac = idx / max(1, n - 1) if n > 1 else 0.5
        if frac < 1 / 3:
            scn.difficulty_tier = "easy"
        elif frac < 2 / 3:
            scn.difficulty_tier = "medium"
        else:
            scn.difficulty_tier = "hard"


def score_scenario_complexity(
    critic: Any,
    scenarios: list[VoiceScenario],
    agent_description: str,
    batch_size: int = 5,
    appearances_per_item: int = 3,
    seed: int = 42,
) -> list[VoiceScenario]:
    """Run Simula Algorithm 3 batch-wise complexity scoring and Elo calibration."""
    if not scenarios:
        return scenarios

    by_id = {s.id: s for s in scenarios}
    batches = prepare_batches(
        [s.id for s in scenarios],
        batch_size=batch_size,
        appearances_per_item=appearances_per_item,
        seed=seed,
    )

    raw_lists: dict[str, list[float]] = {s.id: [] for s in scenarios}
    batch_scores: list[dict[str, float]] = []

    system = (
        "You calibrate relative difficulty/complexity of voice-agent test scenarios. "
        "Score each scenario in the batch from 1.0 (very easy) to 10.0 (very hard), "
        "relative to the OTHER scenarios in the batch. Consider policy traps, ambiguity, "
        "interruptions, noisy audio, and multi-turn reasoning. "
        "Return ONLY valid JSON: {\"scores\": {\"<scenario_id>\": <number>}}."
    )

    for batch in batches:
        items = [
            {
                "id": sid,
                "title": by_id[sid].title,
                "persona": by_id[sid].persona,
                "goal": by_id[sid].caller_goal,
                "policy_checks": by_id[sid].policy_checks,
                "audio_condition": by_id[sid].audio_condition,
                "snr_db": by_id[sid].snr_db,
                "interruption_style": by_id[sid].interruption_style,
                "complexified": by_id[sid].complexified,
            }
            for sid in batch
        ]
        user = f"Agent under test:\n{agent_description}\n\nBatch:\n{items}"
        data = critic.complete_json(system=system, user=user, temperature=0.1)
        scores_map: dict[str, float] = {}
        for sid in batch:
            val = float(data.get("scores", {}).get(sid, 5.0))
            val = max(1.0, min(10.0, val))
            scores_map[sid] = val
            raw_lists[sid].append(val)
        batch_scores.append(scores_map)

    elo = compute_elo_ratings(batch_scores)
    for sid, scn in by_id.items():
        vals = raw_lists[sid]
        scn.complexity_score = round(sum(vals) / len(vals), 3) if vals else 5.0
        scn.elo_rating = round(elo.get(sid, 1000.0), 1)

    assign_difficulty_tiers(scenarios)
    return scenarios
