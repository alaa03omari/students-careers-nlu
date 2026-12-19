from datetime import datetime
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field

from src.data.validate_drafts import (
    ComparisonType,
    IntentType,
    LanguageType,
    SlotType,
)


class Assessment(str, Enum):
    CORRECT = "correct"
    INCORRECT = "incorrect"
    UNCERTAIN = "uncertain"


class LinguisticQuality(str, Enum):
    NATURAL = "natural"
    AWKWARD = "awkward"
    INVALID = "invalid"


class ReviewRecommendation(str, Enum):
    MACHINE_REVIEW_PASS = "machine_review_pass"
    NEEDS_HUMAN_REVIEW = "needs_human_review"
    REJECTED = "rejected"


class EntityPrediction(BaseModel):
    name: SlotType = Field(
        description="Exact supported slot name."
    )
    value: str = Field(
        description=(
            "Exact contiguous source-text substring. "
            "Do not translate or infer values."
        )
    )

    model_config = ConfigDict(extra="forbid")


class IndependentSemanticAssessment(BaseModel):
    likely_intent: IntentType = Field(
        description=(
            "The primary intent from the project taxonomy. "
            "Choose exactly one supported intent."
        )
    )
    likely_language: LanguageType = Field(
        description=(
            "Use jordanian_arabic for Jordanian colloquial Arabic, "
            "formal_arabic for MSA, code_switching for meaningful "
            "Arabic-English mixing, arabizi for Latin-only Arabic "
            "transliteration, and english for English-only text."
        )
    )
    likely_entities: list[EntityPrediction] = Field(
        description=(
            "Entities explicitly present in the original text. "
            "Values must be exact source substrings."
        )
    )
    likely_comparison_type: ComparisonType | None = Field(
        default=None,
        description=(
            "Required for compare_paths; otherwise null. "
            "Choose the exact supported comparison type."
        ),
    )
    linguistic_quality: LinguisticQuality = Field(
        description="Naturalness of the original text."
    )
    issues: list[str] = Field(
        default_factory=list,
        description="Concise semantic or linguistic issues.",
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Confidence in the independent assessment.",
    )

    model_config = ConfigDict(extra="forbid")


class DeterministicFindings(BaseModel):
    schema_valid: bool
    quality_errors: list[str] = Field(default_factory=list)
    exact_slot_substrings_valid: bool
    normalization_valid: bool
    offsets_valid: bool
    comparison_type_valid: bool
    duplicate_message: bool
    duplicate_with: list[str] = Field(default_factory=list)
    near_duplicate_candidates: list[str] = Field(default_factory=list)
    existing_intent: str
    existing_language: str
    existing_slots: list[EntityPrediction]
    existing_comparison_type: str | None

    model_config = ConfigDict(extra="forbid")


class DisagreementFlags(BaseModel):
    intent_mismatch: bool = False
    language_mismatch: bool = False
    slot_mismatch: bool = False
    comparison_type_mismatch: bool = False

    model_config = ConfigDict(extra="forbid")


class AutomatedReviewResult(BaseModel):
    record_id: str
    source_file: str
    source_line: int = Field(ge=1)
    source_sha256: str
    model_name: str
    reviewed_at: datetime
    deterministic_findings: DeterministicFindings
    semantic_findings: IndependentSemanticAssessment
    disagreements: DisagreementFlags
    confidence: float = Field(ge=0.0, le=1.0)
    recommendation: ReviewRecommendation
    retry_count: int = Field(ge=0)
    latency_seconds: float = Field(ge=0.0)
    json_valid: bool

    model_config = ConfigDict(extra="forbid")


class BenchmarkManifest(BaseModel):
    status: str
    model_name: str
    benchmark_record_count: int
    started_at: datetime
    completed_at: datetime
    total_latency_seconds: float = Field(ge=0.0)
    average_latency_seconds: float = Field(ge=0.0)
    median_latency_seconds: float = Field(ge=0.0)
    json_valid_count: int = Field(ge=0)
    json_invalid_count: int = Field(ge=0)
    json_validity_rate: float = Field(ge=0.0, le=1.0)
    retry_count: int = Field(ge=0)
    recommendation_counts: dict[str, int]
    disagreement_counts: dict[str, int]
    source_sha256: str
    errors: list[str] = Field(default_factory=list)

    model_config = ConfigDict(extra="forbid")
