"""Development Only — Not Secure. Single-item, operator-owned local execution.

Workers supply only a MessageGenerationRequest. No split, corpus, file, model,
retry, policy, selection, approval or serialized execution is a worker input.
After an interrupted process, seal any pending ledger event, fail/revoke the
orphaned approval and review a new run. Never rehydrate an active dispatch.
"""

import hashlib
from dataclasses import asdict

from src.data.v2_normalization import NORMALIZATION_VERSION, verify_runtime

from . import ollama
from .approval import ApprovalAuthority, ApprovalError, ApprovalState, _LocalOnly
from .attempt_ledger import AttemptLedger, text_digest
from .contracts import MessageGenerationRequest
from .execution_policy import ContentError, compile_prompt, corrections, parse_message
from .readiness import check_smoke_model
from .trusted_host import RetryPolicy, SelectionPolicy, TrustedHost, TrustedHostError, _execution


class GenerationError(RuntimeError):
    """Terminal failure. No text may be committed to the caller."""


_SMOKE_GATE = object()


def _retire_failed_active(host: TrustedHost) -> None:
    try:
        host._authority.verify_active(host._active)
    except ApprovalError:
        receipt, state = host._authority.lookup(host._run_id)
        if receipt != host._receipt or state in (ApprovalState.APPROVED, ApprovalState.ACTIVE):
            raise
        return
    host._authority.fail(host._receipt)


def create_smoke_executor(*, authority, run_id, work_item_id, plan, catalog, realization_policy,
                          selection_policy, retry_policy, ledger, descriptors=()):
    """Validate fresh readiness before activating one explicitly scoped smoke run."""
    if (
        type(authority) is not ApprovalAuthority or type(ledger) is not AttemptLedger
        or type(retry_policy) is not RetryPolicy or type(selection_policy) is not SelectionPolicy
        or type(run_id) is not str or type(work_item_id) is not str
    ):
        raise GenerationError("Valid smoke authority, ledger, policies and identifiers are required")
    if retry_policy.execution is None:
        raise GenerationError("Execution policy was not approved")
    receipt, spec = authority.load_approved(run_id)
    readiness = check_smoke_model(
        authority=authority, run_id=run_id, work_item_id=work_item_id,
        operator_json=retry_policy.to_json(), schedule_json=selection_policy.to_json(),
    )
    if (
        readiness.status != "MODEL_VERIFIED" or readiness.model is None
        or readiness.run_spec_sha256 != spec.run_spec_sha256
    ):
        raise GenerationError(f"Smoke readiness denied: {readiness.status}")
    if authority.load_approved(run_id) != (receipt, spec):
        raise GenerationError("Approval changed after readiness")
    host = TrustedHost(
        authority=authority, run_id=run_id, plan=plan, catalog=catalog,
        realization_policy=realization_policy, selection_policy=selection_policy,
        retry_policy=retry_policy, descriptors=descriptors,
    )
    try:
        return host, GenerationExecutor(host, ledger, _gate=_SMOKE_GATE, _model=readiness.model)
    except Exception:
        _retire_failed_active(host)
        raise


def reconcile_interrupted(authority: ApprovalAuthority, ledger: AttemptLedger, run_id: str) -> str | None:
    """Retire an orphaned run after its executor has been stopped; never adopt output."""
    if type(authority) is not ApprovalAuthority or type(ledger) is not AttemptLedger or type(run_id) is not str:
        raise GenerationError("Approval authority, ledger and run ID required")
    receipt, state = authority.lookup(run_id)
    history = ledger.history()
    starts = history[::2]
    if any(start["approval_id"] != receipt.approval_id for start in starts
           if start["request"]["run_id"] == run_id):
        raise GenerationError("Attempt evidence does not match approval")
    if len(history) % 2 and (
        history[-1]["request"]["run_id"] != run_id
        or history[-1]["approval_id"] != receipt.approval_id
    ):
        raise GenerationError("Pending attempt belongs to another approval")
    if state is ApprovalState.COMPLETED:
        raise GenerationError("Completed run cannot be reconciled as interrupted")
    if state in (ApprovalState.APPROVED, ApprovalState.ACTIVE):
        authority.fail(receipt)
    return ledger.recover_interrupted(run_id=run_id, approval_id=receipt.approval_id)


class GenerationExecutor(_LocalOnly):
    """Execute exactly one authorized work item per call, returning original text only."""

    __slots__ = ("_host", "_ledger")

    def __init__(self, host: TrustedHost, ledger: AttemptLedger, *, _gate=None, _model=None):
        if _gate is not _SMOKE_GATE:
            raise GenerationError("Use the smoke-only execution entry point")
        if type(host) is not TrustedHost or type(ledger) is not AttemptLedger:
            raise GenerationError("Live trusted host and attempt ledger required")
        verify_runtime()
        with host._lock:
            spec = host._check_active()
            if (
                spec.target_split not in ("train", "validation")
                or len(host._selection.schedule) != 1 or host._plan.target_count != 1
                or host._retry.execution is None or host._retry.execution.max_physical_requests > 3
            ):
                raise GenerationError("One approved non-test smoke item and a three-request cap are required")
            try:
                model = ollama.inspect_local(host._retry.execution)
            except ollama.OllamaFailure as error:
                raise GenerationError(f"Active smoke readiness denied: {error.diagnostic}") from error
            if type(_model) is not ollama.LocalModel or model != _model:
                raise GenerationError("Smoke readiness evidence changed")
            host._check_active()
            if host._ledger is not None:
                raise GenerationError("Ledger already bound")
            ledger.verify_run(host._run_id, host._accepted)
            host._ledger = ledger
            self._host, self._ledger = host, ledger

    def execute(self, request: MessageGenerationRequest) -> str:
        host = self._host
        with host._lock:
            if host._ledger is not self._ledger:
                raise GenerationError("Ledger binding changed")
            # Malformed, stale or out-of-order worker requests consume nothing.
            spec, entry, item, decision = host._authorize(request)
            try:
                text, digest = self._generate(spec, entry, item, decision)
                accepted = [*host._accepted, (entry.work_item_id, digest)]
                self._ledger.verify_run(spec.run_id, accepted)
                host._check_active()
                host._accepted = accepted
                host._position += 1
                host._complete()
                return text
            except Exception:
                # A failed authorized dispatch cannot be retried as a fresh work item.
                # Do not replace an expiration or revocation with FAILED.
                _retire_failed_active(host)
                raise

    def _generate(self, spec, entry, item, decision):
        host = self._host
        policy = host._retry.execution
        prior = None
        directives = ()
        physical = ambiguous = failures = 0
        for content in range(1, host._retry.max_content_attempts + 1):
            host._check_active()
            if content > len(entry.alternatives) + 1:
                raise GenerationError("No approved replacement selection")
            execution = _execution(
                spec, entry, item, decision, host._snapshot_sha256, host._receipt.approval_id,
                attempt=content, directives=directives,
            )
            descriptors = tuple(
                host._catalog.descriptor(key) for key in execution.scenario.selected_dimension_ids
            )
            prompt, length, script = compile_prompt(execution, descriptors, policy)
            body = ollama.chat_body(policy, prompt, length, execution.attempt_seed)
            evidence = dict(
                request=dict(
                    run_id=spec.run_id, work_item_id=entry.work_item_id,
                    item_handle=dict(plan_sha256=item.plan_sha256, plan_item_id=item.plan_item_id,
                                     sequence=item.sequence, item_sha256=item.item_sha256),
                ),
                approval_id=host._receipt.approval_id, execution=asdict(execution),
                descriptors=[asdict(d) for d in descriptors],
                policy=asdict(policy), execution_policy_sha256=policy.sha256,
                max_content_attempts=host._retry.max_content_attempts,
                normalization=NORMALIZATION_VERSION, prompt=prompt, prompt_sha256=text_digest(prompt),
                request_sha256=hashlib.sha256(body).hexdigest(),
            )
            transport = 0
            while True:
                if physical >= min(policy.max_physical_requests, 3):
                    raise GenerationError("Physical request budget exhausted")
                host._check_active()
                physical += 1
                # Persist the complete authorized order once, before the first dispatch.
                start = dict(evidence, physical=physical, transport=transport, ambiguous=ambiguous)
                if item.sequence == 1 and physical == 1:
                    start["selection_policy_json"] = host._selection.to_json()
                pending = self._ledger._start(start, host._accepted, prior)
                response_digest = None
                candidate = None

                def before_dispatch():
                    self._ledger._verify_pending(pending)
                    host._check_active()

                try:
                    raw, truncated = ollama.chat(policy, body, before_dispatch)
                    response_digest = hashlib.sha256(raw.encode("utf-8", "surrogatepass")).hexdigest()
                    if truncated:
                        raise ContentError("TRUNCATED")
                    candidate = parse_message(raw, policy, length, script)
                    kind, diagnostic = "ACCEPTED", "OK"
                except ContentError as error:
                    kind, diagnostic = "CONTENT", str(error)
                except ollama.OllamaFailure as error:
                    kind, diagnostic = error.kind, error.diagnostic
                except Exception:
                    self._ledger._finish(pending, "FATAL", "DISPATCH_FAILED", response_sha256=response_digest)
                    raise
                try:
                    host._check_active()
                except Exception:
                    self._ledger._finish(pending, "FATAL", "AUTHORIZATION_LOST", response_sha256=response_digest)
                    raise
                prior = self._ledger._finish(
                    pending, kind, diagnostic, candidate=candidate, response_sha256=response_digest,
                )
                if prior.kind == "ACCEPTED":
                    return candidate[0], prior.digest
                if prior.kind == "CONTENT":
                    failures = 0
                    directives = corrections(pending.attempt_id, prior.diagnostic)
                    break
                if prior.kind == "FATAL":
                    raise GenerationError(prior.diagnostic)
                failures += 1
                if failures >= policy.max_consecutive_failures:
                    raise GenerationError("Infrastructure failure limit reached")
                if prior.kind == "UNKNOWN":
                    if ambiguous >= policy.max_ambiguous_redispatches:
                        raise GenerationError("Unknown completion, redispatch denied")
                    ambiguous += 1
                elif prior.kind == "TRANSPORT":
                    if transport >= policy.max_transport_retries:
                        raise GenerationError("Transport retry limit reached")
                    transport += 1
                else:
                    raise TrustedHostError("Invalid retry classification")
                # Both recovery paths reuse the exact frozen request bytes and evidence.
        raise GenerationError("Content attempt limit reached")
