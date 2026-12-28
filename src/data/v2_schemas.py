"""Strict final-record schemas for Schema v2.

Draft-only fields and record-store lifecycle metadata are intentionally kept
out of these annotation models. The approved specification does not define a
portable lifecycle/provenance field structure.
"""

from collections.abc import Iterable
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    StrictStr,
    field_validator,
    model_validator,
)

from src.data.taxonomy import (
    COMPARISON_ENTITY_TO_SLOT_TYPE_V2,
    ComparisonEntityType,
    ComparisonOperation,
    DialogueActType,
    DialectType,
    EmotionType,
    IntentTypeV2,
    LanguageTypeV2,
    OrthographyType,
    ScriptStyleType,
    SlotTypeV2,
    SplitTypeV2,
)
from src.data.v2_normalization import (
    NORMALIZATION_VERSION,
    MappingStatus,
    normalize_with_offsets,
    original_span_to_normalized,
)


class _V2FinalModel(BaseModel):
    """Shared strictness for final v2 annotation models only."""

    model_config = ConfigDict(extra="forbid")


def _non_empty_id(value: str) -> str:
    if not value.strip():
        raise ValueError("IDs must not be empty or whitespace only")
    return value


def _check_non_overlapping_slot_spans(
    slot_spans: Iterable[tuple[int | None, int | None, str]],
) -> None:
    """Reject overlap proven by the known portions of half-open spans.

    A valid non-empty span with only a known start must include the code point
    at that start; one with only a known end must include the preceding code
    point. These one-code-point cores let drafts reject only overlaps that are
    certain for every valid completion. Final SlotV2 entries always have both
    endpoints, so their complete spans are checked.
    """
    definite_spans = []
    for start, end, slot_id in slot_spans:
        if start is None and end is None:
            continue
        if start is None:
            start = end - 1
        elif end is None:
            end = start + 1
        definite_spans.append((start, end, slot_id))

    definite_spans.sort(
        key=lambda span: (span[0], span[1]),
    )

    furthest_end = None
    furthest_slot_id = None
    for start, end, slot_id in definite_spans:
        if furthest_end is not None and start < furthest_end:
            raise ValueError(
                f"Slot spans {furthest_slot_id!r} and {slot_id!r} overlap"
            )
        if furthest_end is None or end > furthest_end:
            furthest_end = end
            furthest_slot_id = slot_id


class SegmentV2(_V2FinalModel):
    segment_id: StrictStr = Field(min_length=1)
    start: StrictInt = Field(ge=0)
    end: StrictInt = Field(gt=0)
    intent: IntentTypeV2
    dialogue_act: DialogueActType

    @field_validator("segment_id")
    @classmethod
    def validate_segment_id(cls, value: str) -> str:
        return _non_empty_id(value)

    @model_validator(mode="after")
    def validate_span_order(self):
        if self.end <= self.start:
            raise ValueError("Segment end must be greater than start")
        return self


class SlotV2(_V2FinalModel):
    slot_id: StrictStr = Field(min_length=1)
    name: SlotTypeV2
    value: StrictStr = Field(min_length=1)
    start: StrictInt = Field(ge=0)
    end: StrictInt = Field(gt=0)
    # This is a required key. None is a valid semantic value for unowned slots.
    segment_id: StrictStr | None

    @field_validator("slot_id")
    @classmethod
    def validate_slot_id(cls, value: str) -> str:
        return _non_empty_id(value)

    @field_validator("segment_id")
    @classmethod
    def validate_segment_id(cls, value: str | None) -> str | None:
        return None if value is None else _non_empty_id(value)

    @model_validator(mode="after")
    def validate_span_order(self):
        if self.end <= self.start:
            raise ValueError("Slot end must be greater than start")
        return self


class ComparisonParticipantV2(_V2FinalModel):
    participant_id: StrictStr = Field(min_length=1)
    entity_type: ComparisonEntityType
    entity_value: StrictStr = Field(min_length=1)
    slot_id: StrictStr = Field(min_length=1)

    @field_validator("participant_id", "slot_id")
    @classmethod
    def validate_ids(cls, value: str) -> str:
        return _non_empty_id(value)

class ComparisonV2(_V2FinalModel):
    comparison_id: StrictStr = Field(min_length=1)
    segment_id: StrictStr = Field(min_length=1)
    operation: ComparisonOperation
    participants: list[ComparisonParticipantV2] = Field(min_length=2)

    @field_validator("comparison_id", "segment_id")
    @classmethod
    def validate_ids(cls, value: str) -> str:
        return _non_empty_id(value)

    @model_validator(mode="after")
    def validate_participant_identity(self):
        participant_ids = [participant.participant_id for participant in self.participants]
        if len(participant_ids) != len(set(participant_ids)):
            raise ValueError("participant_id values must be unique within a comparison")

        slot_ids = [participant.slot_id for participant in self.participants]
        if len(slot_ids) != len(set(slot_ids)):
            raise ValueError("A comparison cannot reuse a participant slot_id")
        return self


class DatasetRecordV2(_V2FinalModel):
    """Complete v2 message annotation; no draft defaults are permitted."""

    model_config = ConfigDict(revalidate_instances="always")

    schema_version: Literal["2.0"]
    id: StrictStr = Field(min_length=1)
    text: StrictStr = Field(min_length=1)
    normalization_version: StrictStr = Field(min_length=1)
    normalized_text: StrictStr = Field(min_length=1)
    emotion: list[EmotionType] = Field(min_length=1)
    dialect: DialectType
    language: LanguageTypeV2
    script_style: ScriptStyleType
    orthography: OrthographyType
    segments: list[SegmentV2] = Field(min_length=1)
    slots: list[SlotV2]
    comparisons: list[ComparisonV2]
    split: SplitTypeV2

    @field_validator("id")
    @classmethod
    def validate_record_id(cls, value: str) -> str:
        return _non_empty_id(value)

    @field_validator("normalization_version")
    @classmethod
    def validate_normalization_version(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("normalization_version must not be empty or whitespace only")
        return value

    @model_validator(mode="after")
    def validate_record_annotations(self):
        if len(self.emotion) != len(set(self.emotion)):
            raise ValueError("Emotion labels must not contain duplicates")
        exclusive_emotions = {EmotionType.NEUTRAL, EmotionType.UNKNOWN}
        if any(emotion in exclusive_emotions for emotion in self.emotion) and len(self.emotion) != 1:
            raise ValueError("neutral and unknown are each exclusive with all other emotions")

        segment_ids = [segment.segment_id for segment in self.segments]
        if len(segment_ids) != len(set(segment_ids)):
            raise ValueError("segment_id values must be unique within a message")
        slot_ids = [slot.slot_id for slot in self.slots]
        if len(slot_ids) != len(set(slot_ids)):
            raise ValueError("slot_id values must be unique within a message")
        comparison_ids = [comparison.comparison_id for comparison in self.comparisons]
        if len(comparison_ids) != len(set(comparison_ids)):
            raise ValueError("comparison_id values must be unique within a message")

        _check_non_overlapping_slot_spans(
            (slot.start, slot.end, slot.slot_id) for slot in self.slots
        )

        segments_by_id = {segment.segment_id: segment for segment in self.segments}
        slots_by_id = {slot.slot_id: slot for slot in self.slots}

        previous_end = 0
        for index, segment in enumerate(self.segments):
            if segment.end > len(self.text):
                raise ValueError(f"Segment {segment.segment_id} exceeds original-text bounds")
            if index and segment.start < previous_end:
                raise ValueError("Segments must be source-ordered and must not overlap")
            previous_end = segment.end

        for slot in self.slots:
            if slot.end > len(self.text):
                raise ValueError(f"Slot {slot.slot_id} exceeds original-text bounds")
            if self.text[slot.start:slot.end] != slot.value:
                raise ValueError(f"Slot {slot.slot_id} value must equal its original-text substring")
            if slot.segment_id is not None:
                # Containment is structural; semantic ownership remains an
                # explicit annotation and is never inferred from geometry.
                owner = segments_by_id.get(slot.segment_id)
                if owner is None:
                    raise ValueError(f"Slot {slot.slot_id} references a missing segment")
                if slot.start < owner.start or slot.end > owner.end:
                    raise ValueError(f"Slot {slot.slot_id} must be fully contained in its owner segment")

        for comparison in self.comparisons:
            segment = segments_by_id.get(comparison.segment_id)
            if segment is None:
                raise ValueError(f"Comparison {comparison.comparison_id} references a missing segment")
            if segment.intent != IntentTypeV2.COMPARE_PATHS:
                raise ValueError("A comparison must reference a compare_paths segment")

            participant_starts = []
            for participant in comparison.participants:
                slot = slots_by_id.get(participant.slot_id)
                if slot is None:
                    raise ValueError(
                        f"Participant {participant.participant_id} references a missing slot"
                    )
                if slot.segment_id is None or slot.segment_id != comparison.segment_id:
                    raise ValueError(
                        "A comparison participant slot must be owned by the comparison segment"
                    )
                if participant.entity_value != slot.value:
                    raise ValueError("Participant entity_value must exactly equal its slot value")
                compatible_slot_type = COMPARISON_ENTITY_TO_SLOT_TYPE_V2[participant.entity_type]
                if slot.name != compatible_slot_type:
                    raise ValueError("Participant entity_type is incompatible with its slot type")
                participant_starts.append(slot.start)

            if any(left >= right for left, right in zip(participant_starts, participant_starts[1:])):
                raise ValueError(
                    "Comparison participants must follow unambiguous original-text mention order"
                )

        result = normalize_with_offsets(self.text)
        if self.normalization_version != NORMALIZATION_VERSION or self.normalized_text != result.normalized_text:
            raise ValueError("Final normalization version or derived text mismatch")
        for span in (*self.segments, *self.slots):
            mapping = original_span_to_normalized(result, span.start, span.end)
            if mapping.status is not MappingStatus.MAPPED:
                raise ValueError(f"Unmappable final annotation span: {mapping.status.value}")

        return self
