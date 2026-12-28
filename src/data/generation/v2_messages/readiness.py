"""Development Only — Not Secure. Non-generating, non-activating smoke checks."""

from dataclasses import dataclass

from .approval import ApprovalAuthority
from .ollama import LocalModel, OllamaFailure, inspect_local
from .trusted_host import RetryPolicy, SelectionPolicy, _verify_spec


@dataclass(frozen=True, slots=True)
class ModelReadiness:
    """Diagnostic evidence only. Does not authorize dispatch or replace host preflight."""

    status: str
    model: LocalModel | None = None
    run_spec_sha256: str | None = None


def check_smoke_model(*, authority: ApprovalAuthority, run_id: str, work_item_id: str,
                      operator_json: str, schedule_json: str) -> ModelReadiness:
    """Check policy pins before contacting loopback. Never consume an approval."""
    if type(authority) is not ApprovalAuthority or type(run_id) is not str or type(work_item_id) is not str:
        return ModelReadiness("APPROVAL_INPUTS_REQUIRED")
    try:
        retry = RetryPolicy.from_json(operator_json)
        schedule = SelectionPolicy.from_json(schedule_json)
    except (ValueError, TypeError, RecursionError, OverflowError):
        return ModelReadiness("INVALID_OPERATOR_CONFIG_OR_SCHEDULE")
    try:
        receipt, spec = authority.load_approved(run_id)
        _verify_spec(run_id, receipt, spec)
        if retry.sha256 != spec.retry_policy_sha256 or schedule.sha256 != spec.selection_policy_sha256:
            return ModelReadiness("APPROVED_POLICY_MISMATCH")
        if spec.target_split not in ("train", "validation"):
            return ModelReadiness("NON_TEST_SCOPE_REQUIRED")
        if len(schedule.schedule) != 1 or schedule.schedule[0].work_item_id != work_item_id:
            return ModelReadiness("SINGLE_AUTHORIZED_ITEM_REQUIRED")
        if retry.execution is None or retry.execution.max_physical_requests > 3:
            return ModelReadiness("SMOKE_REQUEST_CAP_EXCEEDED")
        model = inspect_local(retry.execution)
        if authority.load_approved(run_id) != (receipt, spec):
            return ModelReadiness("APPROVAL_CHANGED")
    except OllamaFailure as error:
        return ModelReadiness(error.diagnostic)
    except (ValueError, OSError, OverflowError):
        return ModelReadiness("APPROVAL_OR_CONFIGURATION_INVALID")
    return ModelReadiness("MODEL_VERIFIED", model, spec.run_spec_sha256)
