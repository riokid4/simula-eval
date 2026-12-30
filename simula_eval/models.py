from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal


DifficultyTier = Literal["easy", "medium", "hard"]


@dataclass
class TaxonomyNode:
    id: str
    label: str
    depth: int
    parent_id: str | None = None
    description: str = ""
    children: list[TaxonomyNode] = field(default_factory=list)

    def iter_nodes(self) -> list[TaxonomyNode]:
        items = [self]
        for child in self.children:
            items.extend(child.iter_nodes())
        return items

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TaxonomyNode:
        return cls(
            id=data["id"],
            label=data["label"],
            depth=int(data["depth"]),
            parent_id=data.get("parent_id"),
            description=data.get("description", ""),
            children=[cls.from_dict(c) for c in data.get("children", [])],
        )


@dataclass
class Taxonomy:
    factor: str
    root: TaxonomyNode

    def to_dict(self) -> dict[str, Any]:
        return {"factor": self.factor, "root": self.root.to_dict()}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Taxonomy:
        return cls(factor=data["factor"], root=TaxonomyNode.from_dict(data["root"]))


@dataclass
class SamplingStrategy:
    name: str
    description: str
    factors: list[str]
    weight: float = 1.0
    max_depth: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class VoiceScenario:
    id: str
    title: str
    persona: str
    caller_goal: str
    opening_line: str
    expected_behavior: str
    policy_checks: list[str]
    taxonomy_tags: dict[str, str]
    audio_condition: str = "clean"
    snr_db: float = 25.0
    telephony_filter: bool = False
    interruption_style: str = "none"
    max_turns: int = 4
    complexified: bool = False
    complexity_score: float = 0.0
    elo_rating: float = 1000.0
    difficulty_tier: DifficultyTier = "medium"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VoiceScenario:
        return cls(**data)


@dataclass
class TurnRecord:
    turn_index: int
    caller_clean_text: str
    caller_heard_text: str
    agent_reply_text: str
    stt_wer: float
    stt_latency_ms: float
    agent_latency_ms: float
    barge_in_applied: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AudioMetrics:
    wav_path: str | None
    duration_sec: float
    avg_agent_latency_ms: float
    avg_stt_latency_ms: float
    avg_stt_wer: float
    audio_condition: str
    snr_db: float
    telephony_filter: bool
    barge_in_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CallResult:
    scenario: VoiceScenario
    turns: list[TurnRecord]
    audio_metrics: AudioMetrics
    transcript_text: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario": self.scenario.to_dict(),
            "turns": [t.to_dict() for t in self.turns],
            "audio_metrics": self.audio_metrics.to_dict(),
            "transcript_text": self.transcript_text,
        }


@dataclass
class DoubleCriticVerdict:
    passed: bool
    is_correct: bool
    is_incorrect: bool
    confident_agreement: bool
    correct_reason: str
    incorrect_reason: str
    policy_violations: list[str] = field(default_factory=list)
    audio_judge_note: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ScenarioEvaluation:
    call: CallResult
    verdict: DoubleCriticVerdict

    def to_dict(self) -> dict[str, Any]:
        return {
            "call": self.call.to_dict(),
            "verdict": self.verdict.to_dict(),
        }


@dataclass
class EvalReport:
    agent_name: str
    agent_description: str
    generated_at: str
    generator_model: str
    critic_model: str
    target_model: str
    total_scenarios: int
    pass_rate: float
    tier_pass_rates: dict[str, dict[str, Any]]
    coverage_by_depth: dict[str, dict[str, Any]]
    blind_spots: dict[str, list[str]]
    avg_agent_latency_ms: float
    avg_stt_wer: float
    evaluations: list[ScenarioEvaluation]
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_name": self.agent_name,
            "agent_description": self.agent_description,
            "generated_at": self.generated_at,
            "generator_model": self.generator_model,
            "critic_model": self.critic_model,
            "target_model": self.target_model,
            "total_scenarios": self.total_scenarios,
            "pass_rate": self.pass_rate,
            "tier_pass_rates": self.tier_pass_rates,
            "coverage_by_depth": self.coverage_by_depth,
            "blind_spots": self.blind_spots,
            "avg_agent_latency_ms": self.avg_agent_latency_ms,
            "avg_stt_wer": self.avg_stt_wer,
            "evaluations": [e.to_dict() for e in self.evaluations],
            "notes": self.notes,
        }
