from datetime import datetime
from enum import Enum
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from src.data.validate_drafts import (
    ComparisonType,
    DraftSlot,
    IntentType,
    LanguageType,
)


class ReviewStatus(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    NEEDS_REVISION = "needs_revision"


class TestCandidate(BaseModel):
    candidate_id: str = Field(min_length=1)
    target_intent: IntentType
    target_language: LanguageType
    target_comparison_type: ComparisonType | None = None
    text: str = Field(min_length=1)
    slots: list[DraftSlot]
    author: str = Field(min_length=1)
    created_at: datetime
    source: str = Field(min_length=1)
    human_authored: Literal[True]
    candidate_sha256: str = Field(
        pattern=r"^[0-9a-fA-F]{64}$"
    )

    model_config = ConfigDict(extra="forbid")

    @field_validator(
        "candidate_id",
        "author",
        "source",
        "text",
    )
    @classmethod
    def validate_non_empty_strings(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("This field cannot be empty.")
        return value

    @field_validator("created_at")
    @classmethod
    def validate_created_at(cls, value: datetime) -> datetime:
        if value.utcoffset() is None:
            raise ValueError("created_at must include a timezone.")
        return value

    @model_validator(mode="after")
    def validate_comparison_type(self):
        if self.target_intent == IntentType.COMPARE_PATHS:
            if self.target_comparison_type is None:
                raise ValueError(
                    "compare_paths requires target_comparison_type."
                )
        elif self.target_comparison_type is not None:
            raise ValueError(
                "target_comparison_type is only supported "
                "for compare_paths."
            )

        return self

    @model_validator(mode="after")
    def validate_comparison_slots(self):
        if self.target_intent != IntentType.COMPARE_PATHS:
            return self

        required_slots = {
            ComparisonType.MAJOR_MAJOR: {"major": 2},
            ComparisonType.JOB_JOB: {"job_title": 2},
            ComparisonType.MAJOR_JOB: {
                "major": 1,
                "job_title": 1,
            },
            ComparisonType.INDUSTRY_INDUSTRY: {"industry": 2},
            ComparisonType.INDUSTRY_JOB: {
                "industry": 1,
                "job_title": 1,
            },
            ComparisonType.INDUSTRY_MAJOR: {
                "industry": 1,
                "major": 1,
            },
        }

        expected = required_slots[self.target_comparison_type]
        actual = {}

        for slot in self.slots:
            slot_name = slot.name.value
            actual[slot_name] = actual.get(slot_name, 0) + 1

        if actual != expected:
            raise ValueError(
                f"{self.target_comparison_type.value} requires exact "
                f"slot counts {expected}, got {actual}."
            )

        return self

    @model_validator(mode="after")
    def validate_slot_text(self):
        for slot in self.slots:
            if slot.value not in self.text:
                raise ValueError(
                    f"Slot value '{slot.value}' "
                    "does not appear in the candidate text."
                )

        return self


class TestReview(BaseModel):
    review_id: str = Field(min_length=1)
    candidate_id: str = Field(min_length=1)
    candidate_sha256: str = Field(
        pattern=r"^[0-9a-fA-F]{64}$"
    )
    reviewer: str = Field(min_length=1)
    reviewed_at: datetime
    status: ReviewStatus
    independent_review: Literal[True]
    reviewer_notes: str = ""
    rejection_reason: str | None = None

    model_config = ConfigDict(extra="forbid")

    @field_validator(
        "review_id",
        "candidate_id",
        "reviewer",
    )
    @classmethod
    def validate_non_empty_strings(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("This field cannot be empty.")
        return value

    @field_validator("reviewed_at")
    @classmethod
    def validate_reviewed_at(cls, value: datetime) -> datetime:
        if value.utcoffset() is None:
            raise ValueError("reviewed_at must include a timezone.")
        return value
