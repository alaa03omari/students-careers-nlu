"""Explicit, conservative conversion from V1 records to V2 drafts.

The converter validates every source with the established V1 Pydantic model,
then preserves only evidence that can be carried forward without guessing.
It never writes data and never returns a V2 final record.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Literal, Mapping

from pydantic import BaseModel, ValidationError

from src.data.taxonomy import ComparisonType
from src.data.v2_draft_schemas import DatasetRecordDraftV2


ConversionStatus = Literal["draft", "quarantined"]
SourceKind = Literal["v1_dataset_record", "v1_draft_record"]


@dataclass(frozen=True)
class UnresolvedField:
    """An annotation path and why source evidence cannot fill it safely."""

    field_path: str
    reason: str


@dataclass(frozen=True)
class ConversionError:
    """A source-validation or conversion failure."""

    kind: Literal["validation", "conversion"]
    message: str


@dataclass(frozen=True)
class ConversionOutcome:
    """Reviewable result for one V1 payload."""

    draft: DatasetRecordDraftV2 | None
    status: ConversionStatus
    source_kind: SourceKind
    source_record_id: str | None
    # None means the input did not have a supported canonical JSON shape, so
    # there is no truthful SHA-256 of a source payload to report.
    source_payload_sha256: str | None
    copied_fields: tuple[str, ...]
    mapped_fields: tuple[str, ...]
    unresolved_items: tuple[UnresolvedField, ...]
    errors: tuple[ConversionError, ...]
    comparison_type: ComparisonType | None


def _json_default(value: Any) -> Any:
    """Provide stable representations for values used by model instances."""
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    raise UnsupportedPayloadShapeError(
        f"Unsupported payload value type: {type(value).__module__}.{type(value).__qualname__}"
    )


class UnsupportedPayloadShapeError(TypeError):
    """Raised when a value cannot be represented as canonical JSON."""


def _canonical_json_value(value: Any) -> Any:
    """Normalize supported values and reject non-JSON payload structures."""
    if isinstance(value, BaseModel):
        return _canonical_json_value(value.model_dump(mode="json"))
    if isinstance(value, Enum):
        return _canonical_json_value(value.value)
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise UnsupportedPayloadShapeError(
                "Non-finite floats are not supported in canonical JSON payloads"
            )
        return value
    if isinstance(value, list):
        return [_canonical_json_value(item) for item in value]
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise UnsupportedPayloadShapeError(
                "Canonical JSON payload mappings must have string keys"
            )
        return {key: _canonical_json_value(item) for key, item in value.items()}
    raise UnsupportedPayloadShapeError(
        f"Unsupported payload shape: {type(value).__module__}.{type(value).__qualname__}"
    )


def _source_payload(payload: Any) -> Any:
    if isinstance(payload, BaseModel):
        return payload.model_dump(mode="json")
    return payload


def _payload_hash(payload: Any) -> str:
    """Hash supported payloads using canonical UTF-8 JSON or raise explicitly."""
    source = _canonical_json_value(_source_payload(payload))
    encoded = json.dumps(
        source,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
        default=_json_default,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _mapping_from_payload(payload: Any) -> Mapping[str, Any] | None:
    if isinstance(payload, BaseModel):
        return payload.model_dump(mode="python")
    if isinstance(payload, Mapping):
        return payload
    return None


def _source_id(payload: Any) -> str | None:
    mapping = _mapping_from_payload(payload)
    candidate = mapping.get("id") if mapping is not None else None
    return candidate if isinstance(candidate, str) and candidate.strip() else None


def _source_comparison_type(payload: Any) -> ComparisonType | None:
    mapping = _mapping_from_payload(payload)
    candidate = mapping.get("comparison_type") if mapping is not None else None
    if isinstance(candidate, ComparisonType):
        return candidate
    if isinstance(candidate, str):
        try:
            return ComparisonType(candidate)
        except ValueError:
            return None
    return None


def _unresolved(path: str, reason: str) -> UnresolvedField:
    return UnresolvedField(field_path=path, reason=reason)


def _quarantined(
    *,
    payload: Any,
    source_kind: SourceKind,
    message: str,
    source_record_id: str | None = None,
    comparison_type: ComparisonType | None = None,
    source_payload_sha256: str | None = None,
    error_kind: Literal["validation", "conversion"] = "validation",
) -> ConversionOutcome:
    return ConversionOutcome(
        draft=None,
        status="quarantined",
        source_kind=source_kind,
        source_record_id=source_record_id or _source_id(payload),
        source_payload_sha256=source_payload_sha256,
        copied_fields=(),
        mapped_fields=(),
        unresolved_items=(),
        errors=(ConversionError(kind=error_kind, message=message),),
        comparison_type=comparison_type,
    )


def _validate_v1(payload: Any, model_type: type[BaseModel]) -> BaseModel:
    """Revalidate even model instances, including instances made via construct."""
    if isinstance(payload, BaseModel):
        payload = payload.model_dump(mode="python")
    return model_type.model_validate(payload)


def _base_unresolved_items() -> list[UnresolvedField]:
    return [
        _unresolved(
            "normalization_version",
            "V1 records do not identify the normalization algorithm version.",
        ),
        _unresolved(
            "emotion",
            "V1 has no message-level emotion annotation.",
        ),
        _unresolved(
            "dialect",
            "V1 language labels do not provide a separately reviewed V2 dialect label.",
        ),
        _unresolved(
            "script_style",
            "V1 language labels do not provide a separately reviewed script-style label.",
        ),
        _unresolved(
            "orthography",
            "V1 language labels do not provide a separately reviewed orthography label.",
        ),
        _unresolved(
            "segments",
            "A V1 message-level intent does not establish V2 segment boundaries, IDs, or segment-level intent/dialogue-act annotations.",
        ),
        _unresolved(
            "comparisons",
            "V1 does not provide V2 comparison IDs, segment ownership, ordered participant IDs, and slot references.",
        ),
    ]


def _map_language(value: str) -> tuple[str | None, str | None]:
    # English is the sole exact one-to-one value shared by the two taxonomies.
    if value == "english":
        return "english", None
    return None, (
        f"V1 language value {value!r} has no approved one-to-one V2 language mapping."
    )


def _new_draft(data: dict[str, Any], unresolved: list[UnresolvedField]) -> DatasetRecordDraftV2:
    data["unresolved_items"] = [
        {"field_path": item.field_path, "reason": item.reason}
        for item in unresolved
    ]
    return DatasetRecordDraftV2.model_validate(data)


def convert_v1_dataset_record(payload: Any) -> ConversionOutcome:
    """Validate and convert a V1 ``DatasetRecord`` into an incomplete V2 draft."""
    from src.data.validate_dataset import DatasetRecord

    source_kind: SourceKind = "v1_dataset_record"
    source_id = _source_id(payload)
    try:
        source_hash = _payload_hash(payload)
    except UnsupportedPayloadShapeError as error:
        return _quarantined(
            payload=payload,
            source_kind=source_kind,
            message=(
                f"Unsupported input shape; only canonical JSON-compatible payloads "
                f"can be hashed or converted. No source payload hash is available. {error}"
            ),
            source_record_id=source_id,
            error_kind="conversion",
        )
    try:
        source = _validate_v1(payload, DatasetRecord)
    except ValidationError as error:
        result = _quarantined(
            payload=payload,
            source_kind=source_kind,
            message=str(error),
            source_record_id=source_id,
            source_payload_sha256=source_hash,
        )
        return result

    # These assertions narrow the runtime model after authoritative validation.
    record = source
    unresolved = _base_unresolved_items()
    copied = ["id", "text", "normalized_text", "split"]
    mapped: list[str] = []
    data: dict[str, Any] = {
        "schema_version": "2.0",
        "id": record.id,
        "text": record.text,
        "normalized_text": record.normalized_text,
        "split": record.split.value,
    }

    language, language_reason = _map_language(record.language.value)
    if language is None:
        unresolved.append(_unresolved("language", language_reason or "No safe mapping."))
    else:
        data["language"] = language
        mapped.append("language")

    converted_slots: list[dict[str, Any]] = []
    same_coordinate_text = record.text == record.normalized_text
    for index, slot in enumerate(record.slots):
        path = f"slots[{index}]"
        converted_slot: dict[str, Any] = {"name": slot.name.value}
        copied.append(f"{path}.name")

        if same_coordinate_text or slot.value in record.text:
            converted_slot["value"] = slot.value
            copied.append(f"{path}.value")
        else:
            unresolved.append(
                _unresolved(
                    f"{path}.value",
                    "The V1 slot value is a normalized-text substring but is not an exact original-text substring.",
                )
            )

        if same_coordinate_text:
            converted_slot["start"] = slot.start
            converted_slot["end"] = slot.end
            copied.extend((f"{path}.start", f"{path}.end"))
        else:
            reason = (
                "V1 offsets address normalized_text, which differs from text; no reliable original-text alignment is available."
            )
            unresolved.extend(
                (
                    _unresolved(f"{path}.start", reason),
                    _unresolved(f"{path}.end", reason),
                )
            )

        unresolved.extend(
            (
                _unresolved(
                    f"{path}.slot_id",
                    "V1 slots have no stable message-local slot ID; no ID is generated.",
                ),
                _unresolved(
                    f"{path}.segment_id",
                    "V1 does not establish semantic segment ownership for this slot.",
                ),
            )
        )
        converted_slots.append(converted_slot)

    data["slots"] = converted_slots
    try:
        draft = _new_draft(data, unresolved)
    except (ValidationError, ValueError) as error:
        return ConversionOutcome(
            draft=None,
            status="quarantined",
            source_kind=source_kind,
            source_record_id=record.id,
            source_payload_sha256=source_hash,
            copied_fields=tuple(copied),
            mapped_fields=tuple(mapped),
            unresolved_items=tuple(unresolved),
            errors=(ConversionError(kind="conversion", message=str(error)),),
            comparison_type=None,
        )

    return ConversionOutcome(
        draft=draft,
        status="draft",
        source_kind=source_kind,
        source_record_id=record.id,
        source_payload_sha256=source_hash,
        copied_fields=tuple(copied),
        mapped_fields=tuple(mapped),
        unresolved_items=tuple(unresolved),
        errors=(),
        comparison_type=None,
    )


def _occurrences(text: str, value: str) -> list[tuple[int, int]]:
    positions: list[tuple[int, int]] = []
    start = text.find(value)
    while start >= 0:
        positions.append((start, start + len(value)))
        start = text.find(value, start + 1)
    return positions


def _unambiguous_draft_slot_spans(text: str, slots: list[Any]) -> dict[int, tuple[int, int]]:
    candidates = {index: _occurrences(text, slot.value) for index, slot in enumerate(slots)}
    unique = {
        index: spans[0]
        for index, spans in candidates.items()
        if len(spans) == 1
    }
    ambiguous: set[int] = {
        index for index, spans in candidates.items() if len(spans) != 1
    }

    # A unique literal occurrence is still not a safe independent span if it
    # overlaps another annotated slot's only candidate span.
    for left_index, left_span in unique.items():
        for right_index, right_span in unique.items():
            if right_index <= left_index:
                continue
            if left_span[0] < right_span[1] and right_span[0] < left_span[1]:
                ambiguous.update((left_index, right_index))

    return {
        index: span
        for index, span in unique.items()
        if index not in ambiguous
    }


def convert_v1_draft_record(payload: Any) -> ConversionOutcome:
    """Validate and convert a V1 ``DraftRecord`` into an incomplete V2 draft."""
    # Import locally because the legacy DraftRecord module imports generation
    # and quality code. The canonical taxonomy and V2 schemas stay independent.
    from src.data.validate_drafts import DraftRecord

    source_kind: SourceKind = "v1_draft_record"
    source_id = _source_id(payload)
    try:
        source_hash = _payload_hash(payload)
    except UnsupportedPayloadShapeError as error:
        return _quarantined(
            payload=payload,
            source_kind=source_kind,
            message=(
                f"Unsupported input shape; only canonical JSON-compatible payloads "
                f"can be hashed or converted. No source payload hash is available. {error}"
            ),
            source_record_id=source_id,
            comparison_type=_source_comparison_type(payload),
            error_kind="conversion",
        )
    try:
        source = _validate_v1(payload, DraftRecord)
    except ValidationError as error:
        return _quarantined(
            payload=payload,
            source_kind=source_kind,
            message=str(error),
            source_record_id=source_id,
            comparison_type=_source_comparison_type(payload),
            source_payload_sha256=source_hash,
        )

    record = source
    unresolved = _base_unresolved_items()
    unresolved.append(
        _unresolved(
            "id",
            "V1 DraftRecord has no record ID; no ID is fabricated.",
        )
    )
    unresolved.append(
        _unresolved(
            "normalized_text",
            "V1 DraftRecord does not store normalized_text.",
        )
    )
    copied = ["text", "split"]
    mapped: list[str] = []
    data: dict[str, Any] = {
        "schema_version": "2.0",
        "text": record.text,
        "split": record.split.value,
    }

    language, language_reason = _map_language(record.language.value)
    if language is None:
        unresolved.append(_unresolved("language", language_reason or "No safe mapping."))
    else:
        data["language"] = language
        mapped.append("language")

    safe_spans = _unambiguous_draft_slot_spans(record.text, record.slots)
    converted_slots: list[dict[str, Any]] = []
    for index, slot in enumerate(record.slots):
        path = f"slots[{index}]"
        converted_slot = {"name": slot.name.value, "value": slot.value}
        copied.extend((f"{path}.name", f"{path}.value"))
        span = safe_spans.get(index)
        if span is None:
            reason = (
                "The slot value has repeated, overlapping, or otherwise non-unique original-text occurrences; offsets are left unresolved."
            )
            unresolved.extend(
                (
                    _unresolved(f"{path}.start", reason),
                    _unresolved(f"{path}.end", reason),
                )
            )
        else:
            converted_slot["start"], converted_slot["end"] = span
            copied.extend((f"{path}.start", f"{path}.end"))

        unresolved.extend(
            (
                _unresolved(
                    f"{path}.slot_id",
                    "V1 slots have no stable message-local slot ID; no ID is generated.",
                ),
                _unresolved(
                    f"{path}.segment_id",
                    "V1 does not establish semantic segment ownership for this slot.",
                ),
            )
        )
        converted_slots.append(converted_slot)
    data["slots"] = converted_slots

    comparison_type = record.comparison_type
    try:
        draft = _new_draft(data, unresolved)
    except (ValidationError, ValueError) as error:
        return ConversionOutcome(
            draft=None,
            status="quarantined",
            source_kind=source_kind,
            source_record_id=None,
            source_payload_sha256=source_hash,
            copied_fields=tuple(copied),
            mapped_fields=tuple(mapped),
            unresolved_items=tuple(unresolved),
            errors=(ConversionError(kind="conversion", message=str(error)),),
            comparison_type=comparison_type,
        )

    return ConversionOutcome(
        draft=draft,
        status="draft",
        source_kind=source_kind,
        source_record_id=None,
        source_payload_sha256=source_hash,
        copied_fields=tuple(copied),
        mapped_fields=tuple(mapped),
        unresolved_items=tuple(unresolved),
        errors=(),
        comparison_type=comparison_type,
    )
