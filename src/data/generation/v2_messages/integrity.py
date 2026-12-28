"""Verify the approved planner exports once, then resolve scheduled handles locally.

The trusted host supplies the approval and schedule independently of the request.
Neither a self-consistent manifest nor a handle is an approval credential.
"""

import hashlib
import json
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, StrictStr, ValidationError

from src.data.generation.v2_planner import GenerationPlan
from src.data.taxonomy import (
    DialectType, DialogueActType, EmotionType, IntentTypeV2, LanguageTypeV2,
    OrthographyType, ScriptStyleType,
)

from .contracts import ApprovedPlanReference, PlanItemHandle, VerifiedPlanItem

# Pin the consumer contract independently of the producer's current defaults.
_MANIFEST = "scnlu-v2-generation-manifest-v2"
_ALGORITHM = "scnlu-v2-generation-planner-v3"
_ITEM_DOMAIN = "scnlu-v2-plan-item-v1"
_MANIFEST_KEYS = {
    "manifest_version", "planner_algorithm_version", "runtime", "seed",
    "target_count", "configuration", "allocations", "items", "plan_sha256",
}
_COMPLEXITY_KEYS = {
    "short", "long", "simple", "multi_segment", "multi_intent", "multiple_slots",
    "comparison", "task_only", "social_only", "context_only", "social_with_context",
    "mixed_social_task",
}


class PlanIntegrityError(ValueError):
    """A non-retryable manifest or scheduled-item mismatch."""

    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


# Check the pinned JSON shape, without recomputing planner allocations or
# serializing a validated projection in place of the original item.
class _WireModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _Profile(_WireModel):
    language: LanguageTypeV2
    dialect: DialectType
    script_style: ScriptStyleType
    orthography: OrthographyType


class _Segment(_WireModel):
    ordinal: StrictInt
    intent: IntentTypeV2
    dialogue_act: DialogueActType
    is_social: StrictBool


class _Item(_WireModel):
    plan_item_id: StrictStr
    sequence: StrictInt
    message_profile: _Profile
    emotion_labels: list[EmotionType] = Field(min_length=1)
    segments: list[_Segment] = Field(min_length=1)
    length_class: Literal["short", "long"]
    slot_target_count: StrictInt = Field(ge=0)
    comparison_participant_count: StrictInt = Field(ge=0)
    social_mode: Literal[
        "task_only", "social_only", "context_only", "social_with_context", "mixed_social_task"
    ]
    complexity: dict[str, StrictBool]


def _canonical(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value: object) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _verified_exports(plan: GenerationPlan, approval: ApprovedPlanReference) -> tuple[str, list]:
    try:
        exported = plan.to_manifest_dict()
        encoded = plan.to_json()
        # Compare canonical bytes, not Python equality (True == 1). Decode a
        # detached copy so later edits to either export cannot affect binding.
        if type(exported) is not dict or type(encoded) is not str or _canonical(exported) != encoded:
            raise PlanIntegrityError("PLAN_SERIALIZATION_INCONSISTENT")
        body = json.loads(encoded)
        if body.keys() != _MANIFEST_KEYS:
            raise PlanIntegrityError("PLAN_MANIFEST_INVALID")
        embedded = body.pop("plan_sha256")
        calculated = _digest(body)
    except PlanIntegrityError:
        raise
    except (AttributeError, TypeError, ValueError, OverflowError, RecursionError) as error:
        raise PlanIntegrityError("PLAN_SERIALIZATION_INCONSISTENT") from error

    if embedded != calculated or calculated != approval.expected_plan_sha256:
        raise PlanIntegrityError("PLAN_DIGEST_MISMATCH")
    if not (
        body["manifest_version"] == approval.expected_manifest_version == _MANIFEST
        and body["planner_algorithm_version"] == approval.expected_planner_algorithm_version == _ALGORITHM
    ):
        raise PlanIntegrityError("PLAN_VERSION_UNSUPPORTED")
    items = body["items"]
    count = body["target_count"]
    config = body["configuration"]
    if (
        type(count) is not int or count != approval.expected_target_count
        or not isinstance(items, list) or len(items) != count
        or not isinstance(config, dict) or type(config.get("target_count")) is not int
        or config["target_count"] != count
    ):
        raise PlanIntegrityError("PLAN_ITEM_COUNT_MISMATCH")
    return encoded, items


def _verified_items(items: list, digest: str) -> tuple[VerifiedPlanItem, ...]:
    verified = []
    seen = set()
    for position, raw in enumerate(items, start=1):
        try:
            item = _Item.model_validate(raw)
        except ValidationError as error:
            raise PlanIntegrityError("PLAN_ITEM_INVALID") from error
        if item.plan_item_id in seen:
            raise PlanIntegrityError("PLAN_ITEM_ID_DUPLICATED")
        seen.add(item.plan_item_id)
        if item.sequence != position or item.plan_item_id != f"plan-item-{position:06d}":
            raise PlanIntegrityError("PLAN_ITEM_SEQUENCE_INVALID")
        if item.complexity.keys() != _COMPLEXITY_KEYS or any(
            segment.ordinal != index for index, segment in enumerate(item.segments, start=1)
        ):
            raise PlanIntegrityError("PLAN_ITEM_INVALID")
        verified.append(VerifiedPlanItem(
            plan_sha256=digest,
            plan_item_id=item.plan_item_id,
            sequence=position,
            canonical_item_json=_canonical(raw),
            item_sha256=_digest({"domain": _ITEM_DOMAIN, "payload": raw}),
        ))
    return tuple(verified)


@dataclass(frozen=True, slots=True, init=False)
class VerifiedPlanSnapshot:
    """Construct only from a planner export and a separately trusted approval."""

    plan_sha256: str
    manifest_version: str
    planner_algorithm_version: str
    target_count: int
    approval_reference: str
    canonical_manifest_json: str = field(repr=False)
    items: tuple[VerifiedPlanItem, ...] = field(repr=False)

    def __init__(self, plan: GenerationPlan, *, approval: ApprovedPlanReference) -> None:
        if type(approval) is not ApprovedPlanReference:
            raise PlanIntegrityError("PLAN_APPROVAL_REFERENCE_MISSING")
        encoded, raw_items = _verified_exports(plan, approval)
        items = _verified_items(raw_items, approval.expected_plan_sha256)
        object.__setattr__(self, "plan_sha256", approval.expected_plan_sha256)
        object.__setattr__(self, "manifest_version", _MANIFEST)
        object.__setattr__(self, "planner_algorithm_version", _ALGORITHM)
        object.__setattr__(self, "target_count", len(items))
        object.__setattr__(self, "approval_reference", approval.approval_reference)
        object.__setattr__(self, "canonical_manifest_json", encoded)
        object.__setattr__(self, "items", items)

    def _entry(self, sequence: int) -> VerifiedPlanItem:
        if type(sequence) is not int or not 1 <= sequence <= self.target_count:
            raise PlanIntegrityError("PLAN_ITEM_NOT_FOUND")
        return self.items[sequence - 1]

    def handle_for(self, sequence: int) -> PlanItemHandle:
        item = self._entry(sequence)
        return PlanItemHandle(self.plan_sha256, item.plan_item_id, item.sequence, item.item_sha256)

    def resolve(
        self, handle: PlanItemHandle, *, scheduled_item_id: str, scheduled_sequence: int,
    ) -> VerifiedPlanItem:
        """Look up by trusted schedule, never by the request's claimed position."""
        item = self._entry(scheduled_sequence)
        if type(handle) is not PlanItemHandle:
            raise PlanIntegrityError("PLAN_ITEM_INVALID")
        if handle.plan_sha256 != self.plan_sha256:
            raise PlanIntegrityError("PLAN_DIGEST_MISMATCH")
        if (
            type(scheduled_item_id) is not str or scheduled_item_id != item.plan_item_id
            or handle.plan_item_id != item.plan_item_id or handle.sequence != item.sequence
        ):
            raise PlanIntegrityError("PLAN_ITEM_SCHEDULE_MISMATCH")
        if handle.item_sha256 != item.item_sha256:
            raise PlanIntegrityError("PLAN_ITEM_DIGEST_MISMATCH")
        return item
