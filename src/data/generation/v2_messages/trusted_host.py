"""Development Only — Not Secure

Operator code owns the host, registry and reviewed artifacts. Workers submit
only requests. This process boundary is a convention: same-user database
replacement, rollback and arbitrary code execution are outside its guarantees.

Legacy policies allow only first-attempt resolution. Execution policies require
the ledger-backed executor and explicitly approved, ordered alternatives.
"""

import hashlib
import json
import sys
from dataclasses import FrozenInstanceError, asdict, replace
from threading import Lock
from typing import Annotated

from pydantic import Field, TypeAdapter, model_validator
from pydantic.dataclasses import dataclass as contract
from pydantic_core import ArgsKwargs

from src.data.generation.v2_planner import GenerationPlan

from .approval import ApprovalAuthority, ApprovedRunReference, _LocalOnly
from .catalog import ApprovedScenarioCatalog, ScenarioCatalog, _ID
from .contracts import (
    ApprovedPlanReference, MessageGenerationRequest, RealizationDecision,
    ResolvedGenerationExecution, RetryDirective, ScenarioSelectionRecord, VerifiedPlanItem,
    _Identifier, _Ordinal, _STRICT,
)
from .execution_policy import ExecutionPolicy, strict_json
from .integrity import (
    VerifiedPlanSnapshot, _ALGORITHM, _ITEM_DOMAIN, _MANIFEST, _canonical, _digest,
)
from .preflight import (
    DescriptorReference, PreflightApproval, PreflightResolver, RealizationPolicy,
    _targets,
)
from .run_spec import RunSpecification


class TrustedHostError(ValueError):
    """A run, artifact or work request does not match the approved bindings."""


@contract(frozen=True, slots=True, config=_STRICT)
class ScheduledScenario:
    work_item_id: _Identifier
    plan_item_id: _Identifier
    descriptor_ids: Annotated[tuple[_ID, ...], Field(min_length=1)]
    alternatives: tuple[Annotated[tuple[_ID, ...], Field(min_length=1)], ...] = ()

    def __post_init__(self) -> None:
        choices = (self.descriptor_ids, *self.alternatives)
        if any(len(set(ids)) != len(ids) for ids in choices):
            raise TrustedHostError("Duplicate descriptor within a selection")
        if len({frozenset(ids) for ids in choices}) != len(choices):
            raise TrustedHostError("Repeated scenario in content retry schedule")

    def choice(self, attempt: int) -> tuple[str, ...]:
        if type(attempt) is not int or not 1 <= attempt <= 1 + len(self.alternatives):
            raise TrustedHostError("No authorized selection for this content attempt")
        return (self.descriptor_ids, *self.alternatives)[attempt - 1]


@contract(frozen=True, slots=True, config=_STRICT)
class SelectionPolicy:
    """Explicit choices in planner and content-attempt order, including 'other' descriptors."""

    schedule: Annotated[tuple[ScheduledScenario, ...], Field(min_length=1)]

    def __post_init__(self) -> None:
        if len({entry.work_item_id for entry in self.schedule}) != len(self.schedule):
            raise TrustedHostError("Duplicate work item")
        if len({entry.plan_item_id for entry in self.schedule}) != len(self.schedule):
            raise TrustedHostError("Duplicate scheduled plan item")

    def to_json(self) -> str:
        return _canonical(asdict(self))

    @classmethod
    def from_json(cls, encoded: str) -> "SelectionPolicy":
        if type(encoded) is not str:
            raise TrustedHostError("Canonical schedule required")
        result = _SCHEDULE.validate_json(encoded)
        if result.to_json() != encoded:
            raise TrustedHostError("Noncanonical schedule")
        return result

    @property
    def sha256(self) -> str:
        payload = asdict(self)
        if any(entry.alternatives for entry in self.schedule):
            return _digest({"domain": "scnlu-v2-ordered-selection-policy-v1", "payload": payload})
        # Preserve every previously approved fixed-schedule digest.
        for row in payload["schedule"]:
            del row["alternatives"]
        return _digest({"domain": "scnlu-v2-fixed-selection-policy-v1", "payload": payload})


_SCHEDULE = TypeAdapter(SelectionPolicy)


@contract(frozen=True, slots=True, config=_STRICT)
class _RetryLimits:
    """Without an explicit execution policy only offline resolution is authorized."""

    max_content_attempts: Annotated[_Ordinal, Field(le=sys.maxsize)] = 1
    execution: ExecutionPolicy | None = None

    @model_validator(mode="before")
    @classmethod
    def require_execution_budget(cls, values):
        # Only legacy offline callers may rely on the old one-attempt default.
        if isinstance(values, ArgsKwargs):
            if values.args:
                return values
            supplied = values.kwargs or {}
        elif isinstance(values, dict):
            supplied = values
        else:
            return values
        if supplied.get("execution") is not None and "max_content_attempts" not in supplied:
            raise TrustedHostError("Explicit content attempt limit required")
        return values


class RetryPolicy(_RetryLimits):
    """The complete operator configuration. Its digest must come from an approved run."""

    __slots__ = ()

    def __init__(self, /, *args, **kwargs):
        if hasattr(self, "max_content_attempts"):
            raise FrozenInstanceError("Cannot reinitialize retry limits")
        super().__init__(*args, **kwargs)

    def __setstate__(self, state):
        raise FrozenInstanceError("Cannot replace retry limits")

    def __reduce__(self):
        return RetryPolicy, (self.max_content_attempts, self.execution)

    def to_json(self) -> str:
        if self.execution is None:
            raise TrustedHostError("Missing execution policy")
        return _canonical({"domain": "scnlu-v2-operator-config-v1", "payload": asdict(self)})

    @classmethod
    def from_json(cls, encoded: str) -> "RetryPolicy":
        if type(encoded) is not str:
            raise TrustedHostError("Canonical operator configuration required")
        body = strict_json(encoded)
        if type(body) is not dict or type(body.get("payload")) is not dict:
            raise TrustedHostError("Invalid operator configuration")
        payload = body["payload"]
        if type(payload.get("execution")) is not dict or "max_content_attempts" not in payload:
            raise TrustedHostError("Explicit operator limits required")
        result = cls(**{**payload, "execution": ExecutionPolicy(**payload["execution"])})
        if result.to_json() != encoded:
            raise TrustedHostError("Invalid version or noncanonical operator configuration")
        return result

    @property
    def sha256(self) -> str:
        payload = {"max_content_attempts": self.max_content_attempts}
        if self.execution is not None:
            payload["execution_policy_sha256"] = self.execution.sha256
            return _digest({"domain": "scnlu-v2-retry-policy-v2", "payload": payload})
        return _digest({"domain": "scnlu-v2-retry-policy-v1", "payload": payload})


def _verify_spec(run_id: str, receipt: ApprovedRunReference, spec: RunSpecification) -> None:
    if type(receipt) is not ApprovedRunReference or type(spec) is not RunSpecification:
        raise TrustedHostError("Registry inputs required")
    encoded = spec.to_json()
    digest = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
    if (
        RunSpecification.from_json(encoded) != spec
        or spec.run_id != run_id or receipt.run_id != run_id
        or digest != receipt.run_spec_sha256 or digest != spec.run_spec_sha256
        or spec.scenario_catalog_sha256 != receipt.scenario_catalog_sha256
    ):
        raise TrustedHostError("Run identity mismatch")


def _verify_selection(
    catalog: ApprovedScenarioCatalog, entry: ScheduledScenario, item: VerifiedPlanItem,
    decision: RealizationDecision,
) -> None:
    if entry.plan_item_id != item.plan_item_id:
        raise TrustedHostError("Selection schedule mismatch")
    raw = json.loads(item.canonical_item_json)
    kinds = {path: kind for path, kind, _ in _targets(raw)}
    segment_intents = {
        f"segments[{index}].dialogue_act": segment["intent"]
        for index, segment in enumerate(raw["segments"])
    }
    required = set()
    for dim in decision.dimensions:
        if dim.mode == "catalog_defined":
            descriptor = catalog.descriptor(dim.descriptor_id)
            if descriptor.dimension != "other_" + kinds[dim.dimension]:
                raise TrustedHostError("Descriptor dimension mismatch")
            if (
                dim.dimension in segment_intents and descriptor.compatible_intents
                and segment_intents[dim.dimension] not in descriptor.compatible_intents
            ):
                raise TrustedHostError("Descriptor incompatible with its segment")
            required.add(descriptor.descriptor_id)

    catalog.validate_combination(entry.descriptor_ids)
    intents = set(segment_intents.values())
    selected_other = set()
    for key in entry.descriptor_ids:
        descriptor = catalog.descriptor(key)
        if descriptor.dimension.startswith("other_"):
            selected_other.add(key)
        if descriptor.dimension == "objective":
            intents.intersection_update((descriptor.value,))
        elif descriptor.dimension == "participant_family":
            intents.intersection_update(("compare_paths",))
        elif descriptor.compatible_intents:
            intents.intersection_update(descriptor.compatible_intents)
    if not intents or selected_other != required:
        raise TrustedHostError("Scenario does not match planned intent or realization")


def _execution(
    spec: RunSpecification, entry: ScheduledScenario, item: VerifiedPlanItem,
    decision: RealizationDecision, snapshot_sha256: str, approval_id: str,
    *, attempt: int = 1, directives: tuple[RetryDirective, ...] = (),
) -> ResolvedGenerationExecution:
    if not 1 <= attempt <= 1 + len(entry.alternatives) or (attempt > 1) != bool(directives):
        raise TrustedHostError("No authorized selection for this content attempt")
    selected = entry.choice(attempt)
    # The ordered policy authorizes exactly one choice at this attempt number.
    scenario = _digest({
        "domain": "scnlu-v2-selected-scenario-v1", "catalog": spec.scenario_catalog_sha256,
        "descriptors": selected, "decision": decision.decision_sha256,
    })
    position = dict(
        run_id=spec.run_id, run_spec_sha256=spec.run_spec_sha256, plan_sha256=spec.plan_sha256,
        plan_item_id=item.plan_item_id, sequence=item.sequence, item_sha256=item.item_sha256,
        preflight_snapshot_sha256=snapshot_sha256, content_attempt_number=attempt,
    )
    state = {**position, "work_item_id": entry.work_item_id}
    selection = dict(
        **position, realization_decision_sha256=decision.decision_sha256,
        scenario_catalog_sha256=spec.scenario_catalog_sha256,
        selection_policy_sha256=spec.selection_policy_sha256,
        eligible_set_sha256=_digest({"domain": "scnlu-v2-eligible-set-v1", "scenarios": [scenario]}),
        selection_state_sha256=_digest({"domain": "scnlu-v2-fixed-selection-state-v1", "payload": state}),
        selected_dimension_ids=selected, selected_scenario_sha256=scenario,
    )
    record = ScenarioSelectionRecord(
        **selection, selection_record_sha256=_digest({
            "domain": "scnlu-v2-scenario-selection-record-v1", "payload": selection,
        }),
    )
    seed = _digest({"domain": "scnlu-v2-attempt-seed-v1", "payload": state})
    execution = dict(
        run_id=spec.run_id, run_spec_sha256=spec.run_spec_sha256, work_item_id=entry.work_item_id,
        preflight_snapshot_sha256=snapshot_sha256, selection_record_sha256=record.selection_record_sha256,
        content_attempt_number=attempt, attempt_seed=int(seed[:16], 16),
        retry_directives=tuple(asdict(d) for d in directives),
        retry_policy_sha256=spec.retry_policy_sha256,
    )
    binding = _digest({
        "domain": "scnlu-v2-execution-binding-v1", "approval_id": approval_id,
        "payload": {**execution, "verified_item": asdict(item), "realization": asdict(decision),
                    "scenario": asdict(record)},
    })
    execution["retry_directives"] = directives
    return ResolvedGenerationExecution(
        **execution, verified_item=item, realization=decision, scenario=record,
        execution_binding_sha256=binding,
    )


class TrustedHost(_LocalOnly):
    """Operator-owned, single-run coordinator. Never pass this object to a worker."""

    __slots__ = (
        "_authority", "_receipt", "_run_id", "_active", "_catalog", "_plan", "_preflight",
        "_selection", "_snapshot_sha256", "_position", "_lock", "_retry", "_ledger", "_accepted",
    )

    def __init__(
        self, *, authority: ApprovalAuthority, run_id: str, plan: GenerationPlan,
        catalog: ScenarioCatalog, realization_policy: RealizationPolicy,
        selection_policy: SelectionPolicy, retry_policy: RetryPolicy,
        descriptors: tuple[DescriptorReference, ...] = (),
    ) -> None:
        if hasattr(self, "_active"):
            raise TrustedHostError("Cannot reinitialize a live host")
        if type(authority) is not ApprovalAuthority or type(run_id) is not str:
            raise TrustedHostError("Registry and run ID required")
        receipt, spec = authority.load_approved(run_id)
        _verify_spec(run_id, receipt, spec)
        if (
            type(plan) is not GenerationPlan or type(catalog) is not ScenarioCatalog
            or type(realization_policy) is not RealizationPolicy
            or type(selection_policy) is not SelectionPolicy or type(retry_policy) is not RetryPolicy
            or type(descriptors) is not tuple or any(type(d) is not DescriptorReference for d in descriptors)
        ):
            raise TrustedHostError("Invalid host artifacts")

        # Revalidate and detach operator inputs before hashing and using them.
        selection = replace(selection_policy)
        realization = replace(realization_policy)
        refs = tuple(replace(ref) for ref in descriptors)
        if selection.sha256 != spec.selection_policy_sha256:
            raise TrustedHostError("Selection policy mismatch")
        retry = replace(retry_policy)
        if retry.sha256 != spec.retry_policy_sha256:
            raise TrustedHostError("Retry policy mismatch")
        verified = VerifiedPlanSnapshot(plan, approval=ApprovedPlanReference(
            spec.plan_sha256, _MANIFEST, _ALGORITHM, len(selection.schedule), receipt.approval_id,
        ))
        approved = ApprovedScenarioCatalog(catalog, expected_catalog_sha256=spec.scenario_catalog_sha256)
        for ref in refs:
            approved.descriptor(ref.descriptor_id, expected_sha256=ref.descriptor_sha256)
        preflight = PreflightResolver(
            verified, policy=realization, descriptors=refs,
            approval=PreflightApproval(
                plan_sha256=spec.plan_sha256, run_spec_sha256=spec.run_spec_sha256,
                realization_policy_sha256=spec.realization_policy_sha256,
                scenario_catalog_sha256=spec.scenario_catalog_sha256,
                descriptor_set_sha256=spec.descriptor_set_sha256,
            ),
        )
        if preflight.blocked_item_ids:
            raise TrustedHostError("Preflight blocked the run")
        for entry, item, decision in zip(
            selection.schedule, verified.items, preflight.snapshot.decisions, strict=True,
        ):
            _verify_selection(approved, entry, item, decision)
            for ids in entry.alternatives:
                _verify_selection(approved, replace(entry, descriptor_ids=ids, alternatives=()), item, decision)

        self._authority, self._receipt, self._run_id = authority, receipt, run_id
        self._catalog, self._plan, self._preflight = approved, verified, preflight
        self._selection = selection
        self._retry = retry
        self._ledger = None
        self._accepted = []
        self._snapshot_sha256 = preflight.snapshot.snapshot_sha256
        self._position = 0
        self._lock = Lock()
        # Activation is last. The authority atomically rechecks that the exact
        # receipt and specification are still approved after offline validation.
        self._active = authority.activate(receipt, spec)

    def _check_active(self) -> RunSpecification:
        spec = self._authority.verify_active(self._active)
        _verify_spec(self._run_id, self._receipt, spec)
        snapshot = self._preflight.snapshot
        if (
            type(self._catalog) is not ApprovedScenarioCatalog
            or self._catalog.scenario_catalog_sha256 != spec.scenario_catalog_sha256
            or self._selection.sha256 != spec.selection_policy_sha256
            or self._retry.sha256 != spec.retry_policy_sha256
            or self._plan.plan_sha256 != spec.plan_sha256
            or self._plan.approval_reference != self._receipt.approval_id
            or snapshot.snapshot_sha256 != self._snapshot_sha256
            or snapshot.plan_sha256 != spec.plan_sha256
            or snapshot.run_spec_sha256 != spec.run_spec_sha256
            or snapshot.scenario_catalog_sha256 != spec.scenario_catalog_sha256
            or snapshot.realization_policy_sha256 != spec.realization_policy_sha256
        ):
            raise TrustedHostError("Active run bindings changed")
        return spec

    def _scheduled(self) -> ScheduledScenario:
        if not 0 <= self._position < len(self._selection.schedule):
            raise TrustedHostError("No pending work")
        return self._selection.schedule[self._position]

    def next_request(self) -> MessageGenerationRequest:
        """Issue the current work request without advancing the schedule."""
        with self._lock:
            self._check_active()
            entry = self._scheduled()
            return MessageGenerationRequest(
                self._run_id, entry.work_item_id, self._plan.handle_for(self._position + 1),
            )

    def _authorize(self, request: MessageGenerationRequest):
        """Both dispatch paths hold the scheduler lock until evidence is consumed."""
        if type(request) is not MessageGenerationRequest:
            raise TrustedHostError("Generation request required")
        request = replace(request)
        entry = self._scheduled()
        if request.run_id != self._run_id or request.work_item_id != entry.work_item_id:
            raise TrustedHostError("Unexpected run or work item")
        schedule = dict(scheduled_item_id=entry.plan_item_id, scheduled_sequence=self._position + 1)
        item = self._plan.resolve(request.item_handle, **schedule)
        decision = self._preflight.resolve(request.item_handle, **schedule)
        raw = json.loads(item.canonical_item_json)
        if (
            _canonical(raw) != item.canonical_item_json
            or _digest({"domain": _ITEM_DOMAIN, "payload": raw}) != decision.item_sha256
            or item.item_sha256 != decision.item_sha256
        ):
            raise TrustedHostError("Scheduled item content mismatch")
        return self._check_active(), entry, item, decision

    def resolve(self, request: MessageGenerationRequest) -> ResolvedGenerationExecution:
        """Offline resolution only. Never let execution-enabled runs skip the ledger."""
        with self._lock:
            if self._retry.execution is not None:
                raise TrustedHostError("Execution requires the attempt ledger")
            spec, entry, item, decision = self._authorize(request)
            result = _execution(spec, entry, item, decision, self._snapshot_sha256, self._receipt.approval_id)
            self._position += 1
            return result

    def complete(self) -> None:
        """Complete an offline-only run; smoke execution completes internally."""
        with self._lock:
            if self._retry.execution is not None:
                raise TrustedHostError("Smoke execution completes through the executor")
            self._complete()

    def _complete(self) -> None:
        self._check_active()
        if self._position != len(self._selection.schedule):
            raise TrustedHostError("Pending work remains")
        self._preflight.verify_snapshot(self._preflight.snapshot)
        if self._retry.execution is not None:
            if self._ledger is None or len(self._accepted) != self._position:
                raise TrustedHostError("Missing execution evidence")
            self._ledger.verify_run(self._run_id, self._accepted)
        self._authority.complete(self._active)
