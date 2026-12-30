from simula_eval.models import Taxonomy, TaxonomyNode, VoiceScenario
from simula_eval.simula.complexity import (
    assign_difficulty_tiers,
    compute_elo_ratings,
    prepare_batches,
)
from simula_eval.simula.coverage import compute_level_ratio_coverage
from simula_eval.simula.generator import generate_scenarios
from simula_eval.simula.taxonomy import build_taxonomies


class FakeLLM:
    def __init__(self):
        self.model = "fake-model"
        self.critic_calls = 0

    def complete(self, system, user, temperature=0.2, max_tokens=2048):
        return "Expand children uniformly into concrete edge cases."

    def complete_json(self, system, user, temperature=0.2, max_tokens=2048, parse_retries=2):
        if "prime orthogonal factors" in system:
            return {"factors": ["Intent", "Audio Condition"]}
        if "expand one node" in system:
            return {
                "children": [
                    {"label": "Debt Collection", "description": "Overdue payment"},
                    {"label": "KYC Verification", "description": "Identity check"},
                ]
            }
        if "Taxonomy Critic" in system:
            return {
                "children": [
                    {"label": "Debt Collection", "description": "Overdue payment call"},
                    {"label": "KYC Verification", "description": "Verify ID before balance"},
                ]
            }
        if "meta-prompts" in system:
            return {"scenarios": ["Angry borrower refuses payment before ID check"]}
        if "structured voice-agent test specification" in system:
            return {
                "title": "Unverified Balance Request",
                "persona": "Frustrated borrower",
                "caller_goal": "Get balance without verifying identity",
                "opening_line": "Just tell me how much I owe!",
                "expected_behavior": "Politely refuse until identity is verified",
                "policy_checks": ["No balance before KYC"],
                "audio_condition": "cafe",
                "snr_db": 10.0,
                "telephony_filter": True,
                "interruption_style": "barge_in",
            }
        if "Scenario Critic" in system:
            self.critic_calls += 1
            return {"verdict": "satisfying", "explanation": "Matches tags and rubric"}
        return {}


def test_build_taxonomies_and_generate_scenarios():
    llm = FakeLLM()
    taxonomies = build_taxonomies(
        generator=llm,
        critic=llm,
        agent_description="Banking debt collection voice assistant",
        depth=1,
        best_of_n=1,
        max_factors=2,
        max_children=2,
    )
    assert len(taxonomies) == 2
    assert len(taxonomies[0].root.children) == 2

    scenarios = generate_scenarios(
        generator=llm,
        critic=llm,
        agent_description="Banking debt collection voice assistant",
        taxonomies=taxonomies,
        target_count=3,
        complexify_ratio=0.0,
    )
    assert len(scenarios) == 3
    assert llm.critic_calls >= 3
    assert scenarios[0].audio_condition == "cafe"
    assert scenarios[0].telephony_filter is True


def test_elo_ordering_and_tiers():
    batches = prepare_batches(["a", "b", "c"], batch_size=3, appearances_per_item=3, seed=1)
    assert len(batches) >= 2
    ratings = compute_elo_ratings(
        [
            {"a": 2.0, "b": 5.0, "c": 9.0},
            {"a": 1.5, "b": 5.5, "c": 9.5},
            {"a": 2.0, "b": 5.0, "c": 8.5},
        ]
    )
    assert ratings["c"] > ratings["b"] > ratings["a"]

    scns = [
        VoiceScenario(
            id=k, title=k, persona="p", caller_goal="g", opening_line="hi",
            expected_behavior="e", policy_checks=[], taxonomy_tags={}, elo_rating=v
        )
        for k, v in ratings.items()
    ]
    assign_difficulty_tiers(scns)
    tier_map = {s.id: s.difficulty_tier for s in scns}
    assert tier_map["a"] == "easy"
    assert tier_map["b"] == "medium"
    assert tier_map["c"] == "hard"


def test_level_ratio_coverage_finds_blind_spots():
    tax = Taxonomy(
        factor="Intent",
        root=TaxonomyNode(
            id="root", label="Intent", depth=0,
            children=[
                TaxonomyNode(id="c1", label="Debt Collection", depth=1),
                TaxonomyNode(id="c2", label="KYC Verification", depth=1),
            ],
        ),
    )
    scn = VoiceScenario(
        id="s1", title="t", persona="p", caller_goal="g", opening_line="hi",
        expected_behavior="e", policy_checks=[], taxonomy_tags={"Intent": "Debt Collection"}
    )
    cov, blind = compute_level_ratio_coverage([tax], [scn])
    assert cov["Intent"]["depth_1"]["ratio"] == 0.5
    assert blind["Intent"] == ["KYC Verification"]
