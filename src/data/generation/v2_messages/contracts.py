"""Value contracts for Message Generation Design Revision 3.1.

Only the request and its handle are public inputs. Internal records validate
shape and local consistency, not authenticity. A well-formed digest does not
prove membership in a trusted manifest, catalog, snapshot or attempt ledger.
"""

from typing import Annotated, Literal

from pydantic import ConfigDict, Field
from pydantic.dataclasses import dataclass


_STRICT = ConfigDict(strict=True, extra="forbid", revalidate_instances="always")
_Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
_Identifier = Annotated[str, Field(pattern=r"^\S+$")]
_NonBlank = Annotated[str, Field(pattern=r"\S")]
_Ordinal = Annotated[int, Field(gt=0)]

RealizationMode = Literal["direct", "unconditioned", "catalog_defined", "unsupported"]
RetryDirectiveCode = Literal[
    "RETURN_STRICT_JSON",
    "RETURN_SINGLE_MESSAGE",
    "AVOID_RESPONSE_WRAPPERS",
    "RESTORE_PLANNED_SCRIPT",
    "RESTORE_PLANNED_OBJECTIVES",
    "AVOID_REPETITION",
    "VARY_PHRASING",
    "SELECT_ALTERNATE_COMPATIBLE_SCENARIO",
    "AVOID_PREVIOUS_DUPLICATE",
    "RESPECT_EXISTING_OUTPUT_LIMIT",
]


@dataclass(frozen=True, slots=True, config=_STRICT)
class PlanItemHandle:
    plan_sha256: _Digest
    plan_item_id: _Identifier
    sequence: _Ordinal
    item_sha256: _Digest


@dataclass(frozen=True, slots=True, config=_STRICT)
class MessageGenerationRequest:
    """Identify scheduled work without supplying execution decisions."""

    run_id: _Identifier
    work_item_id: _Identifier
    item_handle: PlanItemHandle


@dataclass(frozen=True, slots=True, config=_STRICT)
class ApprovedPlanReference:
    """Supplied independently by the trusted host, never by a generation request."""

    expected_plan_sha256: _Digest
    expected_manifest_version: _Identifier
    expected_planner_algorithm_version: _Identifier
    expected_target_count: _Ordinal
    approval_reference: _NonBlank


@dataclass(frozen=True, slots=True, config=_STRICT)
class VerifiedPlanItem:
    """Internal projection of a complete manifest entry supplied by the verifier."""

    plan_sha256: _Digest
    plan_item_id: _Identifier
    sequence: _Ordinal
    canonical_item_json: _NonBlank
    item_sha256: _Digest


@dataclass(frozen=True, slots=True, config=_STRICT)
class DimensionRealization:
    dimension: _Identifier
    requested_value: _NonBlank
    mode: RealizationMode
    descriptor_id: _Identifier | None = None
    reason_code: _Identifier | None = None

    def __post_init__(self) -> None:
        if self.mode == "catalog_defined" and self.descriptor_id is None:
            raise ValueError("catalog_defined requires a descriptor_id")


@dataclass(frozen=True, slots=True, config=_STRICT)
class RealizationDecision:
    plan_sha256: _Digest
    plan_item_id: _Identifier
    sequence: _Ordinal
    item_sha256: _Digest
    run_spec_sha256: _Digest
    realization_policy_sha256: _Digest
    descriptor_set_sha256: _Digest
    eligible: bool
    dimensions: Annotated[tuple[DimensionRealization, ...], Field(min_length=1)]
    blocking_reasons: tuple[_Identifier, ...]
    decision_sha256: _Digest

    def __post_init__(self) -> None:
        if self.eligible and self.blocking_reasons:
            raise ValueError("An eligible decision cannot have blocking reasons")
        if not self.eligible and not self.blocking_reasons:
            raise ValueError("An ineligible decision requires a blocking reason")
        if self.eligible and any(d.mode == "unsupported" for d in self.dimensions):
            raise ValueError("An unsupported dimension cannot be eligible")


@dataclass(frozen=True, slots=True, config=_STRICT)
class VerifiedPreflightSnapshot:
    plan_sha256: _Digest
    run_spec_sha256: _Digest
    realization_policy_sha256: _Digest
    scenario_catalog_sha256: _Digest
    decisions: Annotated[tuple[RealizationDecision, ...], Field(min_length=1)]
    snapshot_sha256: _Digest

    def __post_init__(self) -> None:
        seen = set()
        for position, decision in enumerate(self.decisions, start=1):
            if decision.sequence != position or decision.plan_item_id in seen:
                raise ValueError("Decisions must have unique item IDs and contiguous planner order")
            seen.add(decision.plan_item_id)
            if (
                decision.plan_sha256 != self.plan_sha256
                or decision.run_spec_sha256 != self.run_spec_sha256
                or decision.realization_policy_sha256 != self.realization_policy_sha256
            ):
                raise ValueError("Decision does not match the snapshot plan, run specification or policy")


@dataclass(frozen=True, slots=True, config=_STRICT)
class ScenarioSelectionRecord:
    run_id: _Identifier
    run_spec_sha256: _Digest
    plan_sha256: _Digest
    plan_item_id: _Identifier
    sequence: _Ordinal
    item_sha256: _Digest
    preflight_snapshot_sha256: _Digest
    realization_decision_sha256: _Digest
    scenario_catalog_sha256: _Digest
    selection_policy_sha256: _Digest
    content_attempt_number: _Ordinal
    eligible_set_sha256: _Digest
    selection_state_sha256: _Digest
    selected_dimension_ids: tuple[_Identifier, ...]
    selected_scenario_sha256: _Digest
    selection_record_sha256: _Digest


@dataclass(frozen=True, slots=True, config=_STRICT)
class RetryDirective:
    """A correction code and its provenance, with no free-form instructions."""

    code: RetryDirectiveCode
    source_attempt_id: _Identifier
    source_diagnostic_code: _Identifier
    policy_version: _Identifier


@dataclass(frozen=True, slots=True, config=_STRICT)
class ResolvedGenerationExecution:
    """Internal only. The selection record references catalog content by ID and digest."""

    run_id: _Identifier
    run_spec_sha256: _Digest
    work_item_id: _Identifier
    verified_item: VerifiedPlanItem
    realization: RealizationDecision
    scenario: ScenarioSelectionRecord
    preflight_snapshot_sha256: _Digest
    selection_record_sha256: _Digest
    content_attempt_number: _Ordinal
    attempt_seed: Annotated[int, Field(ge=0)]
    retry_directives: tuple[RetryDirective, ...]
    retry_policy_sha256: _Digest
    execution_binding_sha256: _Digest

    def __post_init__(self) -> None:
        if not self.realization.eligible:
            raise ValueError("Execution requires an eligible realization")
        if self.content_attempt_number == 1 and self.retry_directives:
            raise ValueError("The first content attempt cannot have retry directives")
        item = self.verified_item
        for record in (self.realization, self.scenario):
            if (
                record.plan_sha256 != item.plan_sha256
                or record.plan_item_id != item.plan_item_id
                or record.sequence != item.sequence
                or record.item_sha256 != item.item_sha256
                or record.run_spec_sha256 != self.run_spec_sha256
            ):
                raise ValueError("Record does not match the execution item or run specification")
        selection = self.scenario
        if (
            selection.run_id != self.run_id
            or selection.content_attempt_number != self.content_attempt_number
            or selection.preflight_snapshot_sha256 != self.preflight_snapshot_sha256
            or selection.realization_decision_sha256 != self.realization.decision_sha256
            or selection.selection_record_sha256 != self.selection_record_sha256
        ):
            raise ValueError("Selection does not match the execution binding")
