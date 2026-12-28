"""Offline realization policy and verified, run-wide preflight.

The trusted host supplies the approval independently of the policy and
descriptor records being checked. Only an item handle crosses the request
boundary. No supplied decision or snapshot is ever installed in a resolver.
"""

import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from typing import Literal

from pydantic.dataclasses import dataclass as contract

from src.data.generation.v2_planner import (
    MessageProfile, PlannerConfigurationError, validate_message_profile,
)

from .contracts import (
    DimensionRealization, PlanItemHandle, RealizationDecision, VerifiedPlanItem,
    VerifiedPreflightSnapshot, _Digest, _Identifier, _STRICT,
)
from .integrity import VerifiedPlanSnapshot, _ITEM_DOMAIN, _canonical, _digest


class PreflightError(ValueError):
    """Non-retryable preflight or decision binding failure."""


_OptionalUnknown = Literal["dialect", "script_style", "orthography", "emotion", "dialogue_act"]
_Unknown = Literal["language", _OptionalUnknown]


@contract(frozen=True, slots=True, config=_STRICT)
class RealizationPolicy:
    """Permissions are opt-in per dimension, including each occurrence of an act.

    Exact observed outcomes cannot be promised, even with permission to
    leave the corresponding generation dimension unconditioned.
    """

    open_language: bool = False
    unconditioned_unknowns: tuple[_OptionalUnknown, ...] = ()
    exact_unknowns: tuple[_Unknown, ...] = ()

    def __post_init__(self) -> None:
        for names in (self.unconditioned_unknowns, self.exact_unknowns):
            if len(names) != len(set(names)):
                raise ValueError("Duplicate policy dimension")

    @property
    def sha256(self) -> str:
        return _digest({
            "domain": "scnlu-v2-realization-policy-v1",
            "open_language": self.open_language,
            "unconditioned_unknowns": sorted(self.unconditioned_unknowns),
            "exact_unknowns": sorted(self.exact_unknowns),
        })


@contract(frozen=True, slots=True, config=_STRICT)
class DescriptorReference:
    """Approved catalog content pin for one exact 'other' occurrence."""

    item_sha256: _Digest
    dimension: _Identifier
    descriptor_id: _Identifier
    descriptor_sha256: _Digest


def descriptor_set_sha256(descriptors: tuple[DescriptorReference, ...]) -> str:
    ordered = sorted(descriptors, key=lambda ref: (ref.item_sha256, ref.dimension))
    return _digest({
        "domain": "scnlu-v2-realization-descriptors-v1",
        "references": [asdict(ref) for ref in ordered],
    })


@contract(frozen=True, slots=True, config=_STRICT)
class PreflightApproval:
    """Independent pins from the trusted run specification and catalog."""

    plan_sha256: _Digest
    run_spec_sha256: _Digest
    realization_policy_sha256: _Digest
    scenario_catalog_sha256: _Digest
    descriptor_set_sha256: _Digest = descriptor_set_sha256(())


def _check_requirements(raw: dict) -> None:
    # Manifest verification checks wire shape and identity. Check semantic
    # conflicts before interpreting any dimension as unconditioned.
    try:
        validate_message_profile(MessageProfile(**raw["message_profile"]))
    except PlannerConfigurationError as error:
        raise PreflightError("CONTRADICTORY_PROFILE") from error
    emotions = raw["emotion_labels"]
    if len(set(emotions)) != len(emotions) or (
        len(emotions) > 1 and {"neutral", "unknown"}.intersection(emotions)
    ):
        raise PreflightError("CONTRADICTORY_EMOTIONS")
    segments = raw["segments"]
    for segment in segments:
        social_act = segment["dialogue_act"] in {"greeting", "farewell", "thanks", "apology"}
        if (social_act and not segment["is_social"]) or (
            segment["is_social"] and segment["intent"] != "no_task"
        ):
            raise PreflightError("CONTRADICTORY_SOCIAL_SEGMENT")
    comparisons = sum(s["intent"] == "compare_paths" for s in segments)
    participants = raw["comparison_participant_count"]
    if (
        comparisons > 1 or (comparisons == 1 and participants < 2)
        or (not comparisons and participants) or participants > raw["slot_target_count"]
    ):
        raise PreflightError("CONTRADICTORY_COMPARISON")
    tasks = {s["intent"] for s in segments} - {"no_task"}
    social = sum(s["is_social"] for s in segments)
    if tasks:
        mode = "mixed_social_task" if social else "task_only"
    elif social:
        mode = "social_only" if social == len(segments) else "social_with_context"
    else:
        mode = "context_only"
    expected = {mode, raw["length_class"]}
    if len(segments) > 1:
        expected.add("multi_segment")
    if len(tasks) > 1:
        expected.add("multi_intent")
    if comparisons:
        expected.add("comparison")
    if raw["slot_target_count"] > 1:
        expected.add("multiple_slots")
    if "short" in expected and len(segments) == 1 and raw["slot_target_count"] <= 1:
        expected.add("simple")
    if raw["social_mode"] != mode or {k for k, v in raw["complexity"].items() if v} != expected:
        raise PreflightError("CONTRADICTORY_STRUCTURE")


def _targets(raw: dict) -> Iterator[tuple[str, str, str]]:
    """Yield exact paths, policy dimensions and values in planner order.

    Ordinals and derived complexity flags remain in the bound item. Numeric
    and Boolean constraints use their canonical JSON spelling.
    """
    for name in ("language", "dialect", "script_style", "orthography"):
        yield name, name, raw["message_profile"][name]
    for index, emotion in enumerate(raw["emotion_labels"]):
        yield f"emotion_labels[{index}]", "emotion", emotion
    for index, segment in enumerate(raw["segments"]):
        for name in ("intent", "dialogue_act", "is_social"):
            value = segment[name]
            yield f"segments[{index}].{name}", name, _canonical(value) if name == "is_social" else value
    for name in ("length_class", "social_mode", "slot_target_count", "comparison_participant_count"):
        value = raw[name]
        yield name, name, value if isinstance(value, str) else _canonical(value)


def _realize(
    path: str, kind: str, value: str, policy: RealizationPolicy, descriptor: DescriptorReference | None,
) -> DimensionRealization:
    if descriptor is not None:
        if value != "other":
            raise PreflightError("DESCRIPTOR_TARGET_MISMATCH")
        return DimensionRealization(path, value, "catalog_defined", descriptor.descriptor_id)
    if value == "other":
        reason = "MISSING_APPROVED_DESCRIPTOR"
    elif value == "unknown":
        if kind in policy.exact_unknowns:
            reason = "EXACT_UNKNOWN_UNSUPPORTED"
        elif (policy.open_language if kind == "language" else kind in policy.unconditioned_unknowns):
            return DimensionRealization(path, value, "unconditioned")
        else:
            reason = "UNKNOWN_NOT_AUTHORIZED"
    else:
        return DimensionRealization(path, value, "direct")
    return DimensionRealization(path, value, "unsupported", reason_code=reason)


def _approved_items(plan: VerifiedPlanSnapshot, approval: PreflightApproval) -> list[dict]:
    """Recover independent item content from the pinned manifest once per preflight."""
    try:
        manifest = json.loads(plan.canonical_manifest_json)
        embedded = manifest.pop("plan_sha256", None) if type(manifest) is dict else None
        calculated = _digest(manifest)
    except (TypeError, ValueError, RecursionError) as error:
        raise PreflightError("PREFLIGHT_PLAN_MISMATCH") from error
    if (
        embedded != approval.plan_sha256 or calculated != approval.plan_sha256
        or len(manifest["items"]) != len(plan.items)
    ):
        raise PreflightError("PREFLIGHT_PLAN_MISMATCH")
    return manifest["items"]


def _decision(
    item: VerifiedPlanItem, raw: dict, approval: PreflightApproval, policy: RealizationPolicy,
    remaining: dict[tuple[str, str], DescriptorReference],
) -> RealizationDecision:
    if (
        item.plan_sha256 != approval.plan_sha256 or item.plan_item_id != raw["plan_item_id"]
        or item.sequence != raw["sequence"] or item.canonical_item_json != _canonical(raw)
        or item.item_sha256 != _digest({"domain": _ITEM_DOMAIN, "payload": raw})
    ):
        raise PreflightError("PLAN_ITEM_CONTENT_MISMATCH")
    _check_requirements(raw)
    dimensions = []
    applied = []
    for path, kind, value in _targets(raw):
        descriptor = remaining.pop((item.item_sha256, path), None)
        if descriptor is not None:
            applied.append(descriptor)
        dimensions.append(_realize(path, kind, value, policy, descriptor))
    reasons = tuple(
        f"{d.dimension}:{d.reason_code}" for d in dimensions if d.mode == "unsupported"
    )
    body = dict(
        plan_sha256=item.plan_sha256, plan_item_id=item.plan_item_id,
        sequence=item.sequence, item_sha256=item.item_sha256,
        run_spec_sha256=approval.run_spec_sha256,
        realization_policy_sha256=approval.realization_policy_sha256,
        descriptor_set_sha256=descriptor_set_sha256(tuple(applied)),
        eligible=not reasons, dimensions=tuple(dimensions), blocking_reasons=reasons,
    )
    payload = {**body, "dimensions": [asdict(d) for d in dimensions]}
    return RealizationDecision(**body, decision_sha256=_decision_digest(payload))


def _decision_digest(body: dict) -> str:
    return _digest({"domain": "scnlu-v2-realization-decision-v1", "payload": body})


def _snapshot_digest(body: dict) -> str:
    return _digest({"domain": "scnlu-v2-preflight-snapshot-v1", "payload": body})


@dataclass(frozen=True, slots=True, init=False)
class PreflightResolver:
    """Build once from verified inputs. Resolve only a trusted scheduled entry."""

    _plan: VerifiedPlanSnapshot = field(repr=False)
    _snapshot_sha256: str = field(repr=False)
    _decision_pins: tuple[str, ...] = field(repr=False)
    snapshot: VerifiedPreflightSnapshot = field(repr=False)
    open_language_item_ids: tuple[str, ...]
    blocked_item_ids: tuple[str, ...]

    def __init__(
        self, plan: VerifiedPlanSnapshot, *, approval: PreflightApproval,
        policy: RealizationPolicy, descriptors: tuple[DescriptorReference, ...] = (),
    ) -> None:
        if type(plan) is not VerifiedPlanSnapshot or type(approval) is not PreflightApproval:
            raise PreflightError("VERIFIED_INPUTS_REQUIRED")
        if plan.plan_sha256 != approval.plan_sha256:
            raise PreflightError("PREFLIGHT_PLAN_MISMATCH")
        if type(policy) is not RealizationPolicy or policy.sha256 != approval.realization_policy_sha256:
            raise PreflightError("REALIZATION_POLICY_MISMATCH")
        if type(descriptors) is not tuple or any(
            type(d) is not DescriptorReference for d in descriptors
        ):
            raise PreflightError("INVALID_DESCRIPTORS")
        if descriptor_set_sha256(descriptors) != approval.descriptor_set_sha256:
            raise PreflightError("DESCRIPTOR_SET_MISMATCH")
        remaining = {}
        content_pins = {}
        for ref in descriptors:
            key = (ref.item_sha256, ref.dimension)
            pinned = content_pins.setdefault(ref.descriptor_id, ref.descriptor_sha256)
            if key in remaining or pinned != ref.descriptor_sha256:
                raise PreflightError("AMBIGUOUS_DESCRIPTOR")
            remaining[key] = ref

        decisions = tuple(
            _decision(item, raw, approval, policy, remaining)
            for item, raw in zip(plan.items, _approved_items(plan, approval), strict=True)
        )
        if remaining:
            raise PreflightError("UNUSED_DESCRIPTOR")
        body = dict(
            plan_sha256=plan.plan_sha256, run_spec_sha256=approval.run_spec_sha256,
            realization_policy_sha256=approval.realization_policy_sha256,
            scenario_catalog_sha256=approval.scenario_catalog_sha256,
        )
        digest = _snapshot_digest({**body, "decisions": [asdict(d) for d in decisions]})
        snapshot = VerifiedPreflightSnapshot(**body, decisions=decisions, snapshot_sha256=digest)
        object.__setattr__(self, "_plan", plan)
        object.__setattr__(self, "_snapshot_sha256", digest)
        object.__setattr__(self, "_decision_pins", tuple(d.decision_sha256 for d in decisions))
        object.__setattr__(self, "snapshot", snapshot)
        self.verify_snapshot(snapshot)
        object.__setattr__(self, "blocked_item_ids", tuple(
            d.plan_item_id for d in decisions if not d.eligible
        ))
        object.__setattr__(self, "open_language_item_ids", tuple(
            d.plan_item_id for d in decisions
            if any(dim.dimension == "language" and dim.mode == "unconditioned" for dim in d.dimensions)
        ))

    @property
    def open_language_count(self) -> int:
        """Count open-language targets, including those in a blocked run."""
        return len(self.open_language_item_ids)

    def _verify_decision(self, item: VerifiedPlanItem, body: dict) -> None:
        # The digest covers the entire decision except its own digest field.
        expected = self._decision_pins[item.sequence - 1]
        claimed = body["decision_sha256"]
        payload = {key: value for key, value in body.items() if key != "decision_sha256"}
        if (
            body["plan_sha256"] != item.plan_sha256 or body["item_sha256"] != item.item_sha256
            or body["plan_item_id"] != item.plan_item_id or body["sequence"] != item.sequence
            or claimed != expected or _decision_digest(payload) != expected
        ):
            raise PreflightError("REALIZATION_DECISION_MISMATCH")

    def _validate_snapshot(
        self, candidate: VerifiedPreflightSnapshot, *, scheduled: VerifiedPlanItem | None = None,
    ) -> None:
        if (
            type(candidate) is not VerifiedPreflightSnapshot
            or candidate.snapshot_sha256 != self._snapshot_sha256
            or len(candidate.decisions) != self._plan.target_count
        ):
            raise PreflightError("PREFLIGHT_SNAPSHOT_MISMATCH")
        body = asdict(candidate)
        del body["snapshot_sha256"]
        if scheduled is not None:
            self._verify_decision(scheduled, body["decisions"][scheduled.sequence - 1])
        if _snapshot_digest(body) != self._snapshot_sha256:
            raise PreflightError("PREFLIGHT_DIGEST_MISMATCH")
        if scheduled is None:
            for item, decision in zip(self._plan.items, body["decisions"], strict=True):
                self._verify_decision(item, decision)

    def verify_snapshot(self, candidate: VerifiedPreflightSnapshot) -> VerifiedPreflightSnapshot:
        """Validate the authoritative snapshot even when given a separate valid copy."""
        stored = self.snapshot
        self._validate_snapshot(stored)
        if candidate is not stored:
            self._validate_snapshot(candidate)
        return stored

    def resolve(
        self, handle: PlanItemHandle, *, scheduled_item_id: str, scheduled_sequence: int,
    ) -> RealizationDecision:
        item = self._plan.resolve(
            handle, scheduled_item_id=scheduled_item_id, scheduled_sequence=scheduled_sequence,
        )
        stored = self.snapshot
        self._validate_snapshot(stored, scheduled=item)
        if self.blocked_item_ids:
            raise PreflightError("PREFLIGHT_RUN_BLOCKED")
        decision = stored.decisions[item.sequence - 1]
        if not decision.eligible:
            raise PreflightError("PREFLIGHT_RUN_BLOCKED")
        return decision
