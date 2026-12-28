"""Incomplete, reviewable draft schemas for Schema v2.

Draft models are intentionally distinct from the final models. Omitted fields
are tracked as missing and must be covered by ``unresolved_items``. A slot's
explicit ``segment_id=None`` remains a meaningful semantic null, distinct
from an omitted ``segment_id``. Use ``model_dump(exclude_unset=True)`` when
serializing drafts so that distinction is preserved.
"""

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
from src.data.v2_schemas import DatasetRecordV2, _check_non_overlapping_slot_spans


class _V2DraftModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _nonblank(value: str, label: str) -> str:
    if not value.strip():
        raise ValueError(f"{label} must not be empty or whitespace only")
    return value


class UnresolvedItemV2(_V2DraftModel):
    field_path: StrictStr = Field(min_length=1)
    reason: StrictStr = Field(min_length=1)

    @field_validator("field_path", "reason")
    @classmethod
    def validate_nonblank_text(cls, value: str, info) -> str:
        return _nonblank(value, info.field_name)


class SegmentDraftV2(_V2DraftModel):
    segment_id: StrictStr | None = None
    start: StrictInt | None = Field(default=None, ge=0)
    end: StrictInt | None = Field(default=None, gt=0)
    intent: IntentTypeV2 | None = None
    dialogue_act: DialogueActType | None = None

    @field_validator("segment_id")
    @classmethod
    def validate_segment_id(cls, value: str | None) -> str | None:
        return None if value is None else _nonblank(value, "segment_id")

    @model_validator(mode="after")
    def validate_known_span_order(self):
        if self.start is not None and self.end is not None and self.end <= self.start:
            raise ValueError("Segment end must be greater than start")
        return self


class SlotDraftV2(_V2DraftModel):
    slot_id: StrictStr | None = None
    name: SlotTypeV2 | None = None
    value: StrictStr | None = Field(default=None, min_length=1)
    start: StrictInt | None = Field(default=None, ge=0)
    end: StrictInt | None = Field(default=None, gt=0)
    # If omitted, this field is missing and needs an unresolved item. If it is
    # explicitly null, it is the valid semantic annotation for unowned slots.
    segment_id: StrictStr | None = None

    @field_validator("slot_id", "segment_id")
    @classmethod
    def validate_ids(cls, value: str | None, info) -> str | None:
        return None if value is None else _nonblank(value, info.field_name)

    @model_validator(mode="after")
    def validate_known_span_order(self):
        if self.start is not None and self.end is not None and self.end <= self.start:
            raise ValueError("Slot end must be greater than start")
        return self


class ComparisonParticipantDraftV2(_V2DraftModel):
    participant_id: StrictStr | None = None
    entity_type: ComparisonEntityType | None = None
    entity_value: StrictStr | None = Field(default=None, min_length=1)
    slot_id: StrictStr | None = None

    @field_validator("participant_id", "slot_id")
    @classmethod
    def validate_ids(cls, value: str | None, info) -> str | None:
        return None if value is None else _nonblank(value, info.field_name)


class ComparisonDraftV2(_V2DraftModel):
    comparison_id: StrictStr | None = None
    segment_id: StrictStr | None = None
    operation: ComparisonOperation | None = None
    participants: list[ComparisonParticipantDraftV2] | None = None

    @field_validator("comparison_id", "segment_id")
    @classmethod
    def validate_ids(cls, value: str | None, info) -> str | None:
        return None if value is None else _nonblank(value, info.field_name)


def _collect_missing_paths(model: BaseModel, prefix: str = "") -> set[str]:
    """Return omitted fields using their natural dotted/indexed field paths."""
    missing: set[str] = set()
    for name in type(model).model_fields:
        if isinstance(model, DatasetRecordDraftV2) and name == "unresolved_items":
            continue

        path = f"{prefix}.{name}" if prefix else name
        if name not in model.model_fields_set:
            missing.add(path)
            continue

        value = getattr(model, name)
        if value is None:
            # segment_id is the only final-schema field with a semantic null,
            # and only an explicit null (present in model_fields_set) qualifies.
            if not isinstance(model, SlotDraftV2) or name != "segment_id":
                raise ValueError(
                    f"{path} is explicitly null; omit it and explain it in unresolved_items"
                )
            continue

        if isinstance(value, BaseModel):
            missing.update(_collect_missing_paths(value, path))
        elif isinstance(value, list):
            if not value and (path == "segments" or path == "emotion"):
                missing.add(path)
            if isinstance(model, ComparisonDraftV2) and name == "participants" and len(value) < 2:
                missing.add(path)
            for index, item in enumerate(value):
                if isinstance(item, BaseModel):
                    missing.update(_collect_missing_paths(item, f"{path}[{index}]"))
    return missing


def _path_covers(unresolved_path: str, missing_path: str) -> bool:
    return (
        missing_path == unresolved_path
        or missing_path.startswith(unresolved_path + ".")
        or missing_path.startswith(unresolved_path + "[")
    )


def _check_unique_known_ids(values: list[str | None], scope: str) -> None:
    known_ids = [value for value in values if value is not None]
    if len(known_ids) != len(set(known_ids)):
        raise ValueError(f"Populated IDs must be unique within {scope}")


def _has_unresolved_for(paths: list[str], unresolved_paths: list[str]) -> bool:
    return any(
        _path_covers(unresolved_path, path)
        for unresolved_path in unresolved_paths
        for path in paths
    )


class DatasetRecordDraftV2(_V2DraftModel):
    """Reviewable V2 work-in-progress; never accepted as a final record."""

    schema_version: Literal["2.0"]
    id: StrictStr | None = None
    text: StrictStr | None = Field(default=None, min_length=1)
    normalization_version: StrictStr | None = None
    normalized_text: StrictStr | None = Field(default=None, min_length=1)
    emotion: list[EmotionType] | None = None
    dialect: DialectType | None = None
    language: LanguageTypeV2 | None = None
    script_style: ScriptStyleType | None = None
    orthography: OrthographyType | None = None
    segments: list[SegmentDraftV2] | None = None
    slots: list[SlotDraftV2] | None = None
    comparisons: list[ComparisonDraftV2] | None = None
    split: SplitTypeV2 | None = None
    unresolved_items: list[UnresolvedItemV2] = Field(default_factory=list)

    @field_validator("id")
    @classmethod
    def validate_record_id(cls, value: str | None) -> str | None:
        return None if value is None else _nonblank(value, "id")

    @field_validator("normalization_version")
    @classmethod
    def validate_normalization_version(cls, value: str | None) -> str | None:
        return None if value is None else _nonblank(value, "normalization_version")

    @model_validator(mode="after")
    def validate_draft_completeness(self):
        missing_paths = _collect_missing_paths(self)
        unresolved_paths = [item.field_path for item in self.unresolved_items]
        uncovered = {
            path for path in missing_paths
            if not any(_path_covers(unresolved_path, path) for unresolved_path in unresolved_paths)
        }
        if uncovered:
            raise ValueError(
                "Every missing draft field must be covered by unresolved_items: "
                + ", ".join(sorted(uncovered))
            )

        _check_unique_known_ids(
            [segment.segment_id for segment in self.segments or []],
            "segments in a message",
        )
        _check_unique_known_ids(
            [slot.slot_id for slot in self.slots or []],
            "slots in a message",
        )
        _check_unique_known_ids(
            [comparison.comparison_id for comparison in self.comparisons or []],
            "comparisons in a message",
        )
        for comparison_index, comparison in enumerate(self.comparisons or []):
            _check_unique_known_ids(
                [participant.participant_id for participant in comparison.participants or []],
                f"participants in comparison {comparison_index}",
            )
            _check_unique_known_ids(
                [participant.slot_id for participant in comparison.participants or []],
                f"participant slots in comparison {comparison_index}",
            )

        segments = self.segments or []
        slots = self.slots or []
        _check_non_overlapping_slot_spans(
            (
                slot.start,
                slot.end,
                slot.slot_id if slot.slot_id is not None else f"slots[{index}]",
            )
            for index, slot in enumerate(slots)
        )
        segments_by_id = {
            segment.segment_id: segment
            for segment in segments
            if segment.segment_id is not None
        }
        slots_by_id = {
            slot.slot_id: slot
            for slot in slots
            if slot.slot_id is not None
        }

        for slot_index, slot in enumerate(slots):
            if slot.segment_id is None:
                continue
            owner = segments_by_id.get(slot.segment_id)
            slot_owner_path = f"slots[{slot_index}].segment_id"
            if owner is None:
                if not _has_unresolved_for([slot_owner_path], unresolved_paths):
                    raise ValueError(
                        f"{slot_owner_path} does not reference a known segment; mark it unresolved"
                    )
                continue
            if (
                slot.start is not None
                and slot.end is not None
                and owner.start is not None
                and owner.end is not None
                and (slot.start < owner.start or slot.end > owner.end)
                and not _has_unresolved_for(
                    [slot_owner_path, f"slots[{slot_index}].start", f"slots[{slot_index}].end"],
                    unresolved_paths,
                )
            ):
                raise ValueError(
                    f"{slot_owner_path} does not contain the known slot span; mark the relation unresolved"
                )

        for comparison_index, comparison in enumerate(self.comparisons or []):
            comparison_path = f"comparisons[{comparison_index}]"
            segment = segments_by_id.get(comparison.segment_id) if comparison.segment_id else None
            if comparison.segment_id is not None:
                segment_path = f"{comparison_path}.segment_id"
                if segment is None and not _has_unresolved_for([segment_path], unresolved_paths):
                    raise ValueError(f"{segment_path} does not reference a known segment")
                if (
                    segment is not None
                    and segment.intent is not None
                    and segment.intent != IntentTypeV2.COMPARE_PATHS
                    and not _has_unresolved_for(
                        [segment_path, f"segments[{segments.index(segment)}].intent"],
                        unresolved_paths,
                    )
                ):
                    raise ValueError("A known comparison must reference a compare_paths segment")

            known_starts = []
            for participant_index, participant in enumerate(comparison.participants or []):
                participant_path = f"{comparison_path}.participants[{participant_index}]"
                if participant.slot_id is None:
                    continue
                slot = slots_by_id.get(participant.slot_id)
                slot_ref_path = f"{participant_path}.slot_id"
                if slot is None:
                    if not _has_unresolved_for([slot_ref_path], unresolved_paths):
                        raise ValueError(f"{slot_ref_path} does not reference a known slot")
                    continue

                slot_index = slots.index(slot)
                slot_owner_path = f"slots[{slot_index}].segment_id"
                if (
                    comparison.segment_id is not None
                    and (slot.segment_id is None or slot.segment_id != comparison.segment_id)
                    and not _has_unresolved_for(
                        [slot_ref_path, slot_owner_path, f"{comparison_path}.segment_id"],
                        unresolved_paths,
                    )
                ):
                    raise ValueError("A known comparison participant slot must share its segment owner")

                if (
                    participant.entity_value is not None
                    and slot.value is not None
                    and participant.entity_value != slot.value
                    and not _has_unresolved_for(
                        [f"{participant_path}.entity_value", slot_ref_path, f"slots[{slot_index}].value"],
                        unresolved_paths,
                    )
                ):
                    raise ValueError("Known participant entity_value must equal its referenced slot value")

                if participant.entity_type is not None and slot.name is not None:
                    expected_slot_type = COMPARISON_ENTITY_TO_SLOT_TYPE_V2[participant.entity_type]
                    if slot.name != expected_slot_type and not _has_unresolved_for(
                        [f"{participant_path}.entity_type", slot_ref_path, f"slots[{slot_index}].name"],
                        unresolved_paths,
                    ):
                        raise ValueError("Known participant entity_type is incompatible with its slot")

                if slot.start is not None:
                    known_starts.append((participant_index, slot.start))

            if any(left[1] >= right[1] for left, right in zip(known_starts, known_starts[1:])):
                participant_paths = [
                    f"{comparison_path}.participants",
                    *(
                        f"{comparison_path}.participants[{index}].slot_id"
                        for index, _ in known_starts
                    ),
                ]
                if not _has_unresolved_for(participant_paths, unresolved_paths):
                    raise ValueError(
                        f"{comparison_path}.participants are not in unambiguous mention order"
                    )

        if self.text is not None:
            previous_end = None
            for segment in self.segments or []:
                if segment.start is not None and segment.start > len(self.text):
                    raise ValueError("Segment start exceeds original-text bounds")
                if segment.end is not None and segment.end > len(self.text):
                    raise ValueError("Segment end exceeds original-text bounds")
                if segment.start is not None and segment.end is not None:
                    if previous_end is not None and segment.start < previous_end:
                        raise ValueError("Known segments must be source-ordered and non-overlapping")
                    previous_end = segment.end

            segments_by_id = {
                segment.segment_id: segment
                for segment in self.segments or []
                if segment.segment_id is not None
            }
            for slot in self.slots or []:
                if slot.start is not None and slot.start > len(self.text):
                    raise ValueError("Slot start exceeds original-text bounds")
                if slot.end is not None and slot.end > len(self.text):
                    raise ValueError("Slot end exceeds original-text bounds")
                if slot.value is not None and slot.start is not None and slot.end is not None:
                    if self.text[slot.start:slot.end] != slot.value:
                        raise ValueError("Known slot value must equal its original-text substring")
                if slot.segment_id is not None:
                    owner = segments_by_id.get(slot.segment_id)
                    if (
                        owner is not None
                        and owner.start is not None
                        and owner.end is not None
                        and slot.start is not None
                        and slot.end is not None
                        and (slot.start < owner.start or slot.end > owner.end)
                    ):
                        raise ValueError("Known owned slot must fit within its segment")

        if self.emotion is not None:
            if len(self.emotion) != len(set(self.emotion)):
                raise ValueError("Emotion labels must not contain duplicates")
            exclusive_emotions = {EmotionType.NEUTRAL, EmotionType.UNKNOWN}
            if any(label in exclusive_emotions for label in self.emotion) and len(self.emotion) != 1:
                raise ValueError("neutral and unknown are each exclusive with all other emotions")

        # When every field is supplied, reuse the authoritative final
        # cross-field validator, even if a populated annotation is flagged as
        # ambiguous. The draft-only unresolved list still prevents final use.
        # Incomplete nested drafts never pass through the final validator.
        if not missing_paths and not self.unresolved_items:
            DatasetRecordV2.model_validate(self.model_dump(exclude={"unresolved_items"}))
        return self
