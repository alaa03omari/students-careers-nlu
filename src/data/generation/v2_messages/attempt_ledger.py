"""Development Only — Not Secure. Dedicated local SQLite text-generation evidence.

A start is durable before dispatch. A separate append records its outcome. One
outstanding request is allowed per ledger. After a crash an operator may seal
the orphan as INTERRUPTED, never replay it or restore an ACTIVE approval.
Checksums detect inconsistent evidence, not deliberate same-user rewrites or
rollback of a whole database. Use one persistent ledger for a duplicate scope.
"""

import hashlib
import json
import sqlite3
import time
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from pydantic import TypeAdapter

from src.data.v2_normalization import NORMALIZATION_VERSION, normalize_with_offsets

from .approval import _LocalOnly
from .catalog import ScenarioDescriptor
from .contracts import ResolvedGenerationExecution
from .execution_policy import ExecutionPolicy, compile_prompt, corrections, similarity_at_least
from .integrity import _ITEM_DOMAIN, _canonical, _digest
from .ollama import chat_body
from .preflight import _decision_digest
from .trusted_host import RetryPolicy, SelectionPolicy


class LedgerError(RuntimeError):
    pass


_SCHEMA = (
    "CREATE TABLE events (seq INTEGER PRIMARY KEY, body TEXT NOT NULL, digest TEXT UNIQUE NOT NULL) STRICT",
    "CREATE TABLE head (id INTEGER PRIMARY KEY CHECK(id=1), seq INTEGER NOT NULL, digest TEXT NOT NULL) STRICT",
    "CREATE TRIGGER append_only BEFORE INSERT ON events WHEN NEW.seq != (SELECT seq+1 FROM head) "
    "OR EXISTS(SELECT 1 FROM events WHERE seq=NEW.seq OR digest=NEW.digest) "
    "BEGIN SELECT RAISE(ABORT,'out of sequence'); END",
    "CREATE TRIGGER immutable_update BEFORE UPDATE ON events BEGIN SELECT RAISE(ABORT,'immutable'); END",
    "CREATE TRIGGER immutable_delete BEFORE DELETE ON events BEGIN SELECT RAISE(ABORT,'immutable'); END",
)
_EMPTY = "0" * 64
_APP = 0x56324154
_KINDS = {"ACCEPTED", "CONTENT", "TRANSPORT", "UNKNOWN", "FATAL", "INTERRUPTED"}
_EXECUTION = TypeAdapter(ResolvedGenerationExecution)
_DESCRIPTORS = TypeAdapter(tuple[ScenarioDescriptor, ...])


def _path(path) -> Path:
    def check(candidate):
        parts = [part.casefold() for part in candidate.parts]
        if candidate.suffix.lower() != ".sqlite3" or any(
            part in {"test", "synthetic_runs"} or "synthetic_test" in part for part in parts
        ):
            raise LedgerError("Use a dedicated non-test SQLite ledger")
    path = Path(path).absolute()
    check(path)
    resolved = path.resolve()
    check(resolved)
    return resolved


def text_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _event_digest(seq, previous, body):
    return _digest({"domain": "scnlu-v2-attempt-event-v1", "seq": seq, "previous": previous, "body": body})


@dataclass(frozen=True, slots=True)
class _Pending:
    attempt_id: str
    start_digest: str


@dataclass(frozen=True, slots=True)
class _Outcome:
    kind: str
    diagnostic: str
    digest: str


def _append(db, seq, previous, event):
    body = {**event, "timestamp_ns": time.time_ns()}
    digest = _event_digest(seq + 1, previous, body)
    db.execute("INSERT INTO events VALUES (?, ?, ?)", (seq + 1, _canonical(body), digest))
    if db.execute(
        "UPDATE head SET seq=?, digest=? WHERE id=1 AND seq=? AND digest=?",
        (seq + 1, digest, seq, previous),
    ).rowcount != 1:
        raise LedgerError("Stale ledger head")
    return digest


def _check_schedule(event, resolved, events, schedules):
    run = resolved.run_id
    first = resolved.verified_item.sequence == 1 and event["physical"] == 1
    if first != ("selection_policy_json" in event):
        raise LedgerError("Expected exactly one schedule at run start")
    if run not in schedules:
        origin = next((row for row in events[::2] if row["request"]["run_id"] == run), event)
        if first != (origin is event):
            raise LedgerError("Missing or replayed schedule")
        schedule = SelectionPolicy.from_json(origin["selection_policy_json"])
        schedules[run] = (schedule, schedule.sha256, origin["approval_id"],
                          origin["execution"]["run_spec_sha256"], origin["execution"]["retry_policy_sha256"])
    elif first:
        raise LedgerError("Replayed schedule")
    schedule, digest, approval, spec, retry = schedules[run]
    item = resolved.verified_item
    if (
        digest != resolved.scenario.selection_policy_sha256 or event["approval_id"] != approval
        or resolved.run_spec_sha256 != spec or resolved.retry_policy_sha256 != retry
        or item.sequence > len(schedule.schedule)
    ):
        raise LedgerError("Run or schedule binding mismatch")
    entry = schedule.schedule[item.sequence - 1]
    if (entry.work_item_id != resolved.work_item_id or entry.plan_item_id != item.plan_item_id
            or entry.choice(resolved.content_attempt_number) != resolved.scenario.selected_dimension_ids):
        raise LedgerError("Unauthorized scheduled selection")
    if event["physical"] == 1 and not first:
        previous = next(i for i in range(len(events) - 2, -1, -2) if events[i]["request"]["run_id"] == run)
        if (events[previous + 1]["kind"] != "ACCEPTED"
                or events[previous]["request"]["item_handle"]["sequence"] + 1 != item.sequence):
            raise LedgerError("Skipped or replayed work item")


def _check_start(event, events, schedules=None):
    execution = event["execution"]
    handle = event["request"]["item_handle"]
    item = execution["verified_item"]
    policy = ExecutionPolicy(**event["policy"])
    retry = RetryPolicy(event["max_content_attempts"], execution=policy)
    resolved = _EXECUTION.validate_json(_canonical(execution))
    raw_item = json.loads(item["canonical_item_json"])
    decision = dict(execution["realization"])
    decision_pin = decision.pop("decision_sha256")
    descriptors = _DESCRIPTORS.validate_json(_canonical(event["descriptors"]))
    prompt, length, _ = compile_prompt(resolved, descriptors, policy)
    request = chat_body(policy, prompt, length, resolved.attempt_seed)
    binding = dict(execution)
    expected = binding.pop("execution_binding_sha256")
    selection = dict(binding["scenario"])
    selection_digest = selection.pop("selection_record_sha256")
    if (
        event["kind"] != "START" or event["normalization"] != NORMALIZATION_VERSION
        or any(type(event[k]) is not int for k in ("physical", "transport", "ambiguous"))
        or _canonical(raw_item) != item["canonical_item_json"]
        or _digest({"domain": _ITEM_DOMAIN, "payload": raw_item}) != item["item_sha256"]
        or _decision_digest(decision) != decision_pin
        or event["prompt"] != prompt or event["prompt_sha256"] != text_digest(prompt)
        or event["request_sha256"] != hashlib.sha256(request).hexdigest()
        or resolved.retry_policy_sha256 != retry.sha256
        or resolved.content_attempt_number > retry.max_content_attempts
        or not 1 <= event["physical"] <= policy.max_physical_requests
        or not 0 <= event["transport"] <= policy.max_transport_retries
        or not 0 <= event["ambiguous"] <= policy.max_ambiguous_redispatches
        or event["execution_policy_sha256"] != policy.sha256
        or handle != {key: item[key] for key in ("plan_sha256", "plan_item_id", "sequence", "item_sha256")}
        or any(event["request"][k] != execution[k] for k in ("run_id", "work_item_id"))
        or selection_digest != execution["selection_record_sha256"]
        or selection_digest != _digest({"domain": "scnlu-v2-scenario-selection-record-v1", "payload": selection})
        or expected != _digest({
            "domain": "scnlu-v2-execution-binding-v1", "approval_id": event["approval_id"], "payload": binding,
        })
    ):
        raise LedgerError("Invalid execution evidence")
    if event["physical"] == 1 and (resolved.content_attempt_number != 1 or event["transport"] or event["ambiguous"]):
        raise LedgerError("Invalid initial attempt")
    _check_schedule(event, resolved, events, {} if schedules is None else schedules)
    if event["physical"] == 1:
        return
    if len(events) < 2:
        raise LedgerError("Missing prior attempt")
    last, outcome = events[-2:]
    old = last["execution"]
    kind = outcome["kind"]
    if (
        last["request"] != event["request"] or event["physical"] != last["physical"] + 1
        or last["approval_id"] != event["approval_id"] or old["run_spec_sha256"] != resolved.run_spec_sha256
        or old["retry_policy_sha256"] != resolved.retry_policy_sha256
        or event["ambiguous"] != last["ambiguous"] + (kind == "UNKNOWN")
    ):
        raise LedgerError("Retry lineage mismatch")
    if kind == "CONTENT":
        if (
            event["transport"] or resolved.content_attempt_number != old["content_attempt_number"] + 1
            or resolved.retry_directives != corrections(outcome["attempt_id"], outcome["diagnostic"])
            or old["scenario"]["selected_scenario_sha256"] == selection["selected_scenario_sha256"]
        ):
            raise LedgerError("Invalid content retry")
    elif (
        kind not in {"TRANSPORT", "UNKNOWN"} or last["request_sha256"] != event["request_sha256"]
        or old["execution_binding_sha256"] != expected
        or event["transport"] != last["transport"] + (kind == "TRANSPORT")
    ):
        raise LedgerError("Invalid transport or recovery retry")


class AttemptLedger(_LocalOnly):
    """One shared, append-only duplicate scope. Opening never creates a database."""

    __slots__ = ("_path",)

    def __init__(self, path: str | Path):
        self._path = _path(path)
        with self._transaction():
            pass

    @classmethod
    def create(cls, path: str | Path) -> "AttemptLedger":
        target = _path(path)
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.touch(exist_ok=False)
            with closing(sqlite3.connect(target.as_uri() + "?mode=rw", uri=True)) as db, db:
                db.execute("BEGIN IMMEDIATE")
                db.execute(f"PRAGMA application_id={_APP}")
                db.execute("PRAGMA user_version=1")
                for statement in _SCHEMA:
                    db.execute(statement)
                db.execute("INSERT INTO head VALUES(1, 0, ?)", (_EMPTY,))
        except (OSError, sqlite3.Error) as error:
            raise LedgerError("Cannot create fresh ledger") from error
        return cls(target)

    @contextmanager
    def _transaction(self):
        try:
            with closing(sqlite3.connect(self._path.as_uri() + "?mode=rw", uri=True)) as db, db:
                db.execute("PRAGMA trusted_schema=OFF")
                db.execute("PRAGMA synchronous=FULL")
                db.execute("BEGIN IMMEDIATE")
                if (
                    db.execute("PRAGMA application_id").fetchone() != (_APP,)
                    or db.execute("PRAGMA user_version").fetchone() != (1,)
                    or tuple(r[0] for r in db.execute(
                        "SELECT sql FROM sqlite_schema WHERE sql IS NOT NULL ORDER BY rowid"
                    )) != _SCHEMA
                ):
                    raise LedgerError("Invalid ledger schema")
                events = []
                schedules = {}
                previous = _EMPTY
                for seq, raw, digest in db.execute("SELECT seq, body, digest FROM events ORDER BY seq"):
                    body = json.loads(raw)
                    if (
                        seq != len(events) + 1 or _canonical(body) != raw
                        or digest != _event_digest(seq, previous, body)
                    ):
                        raise LedgerError("Broken attempt history")
                    if seq % 2:
                        _check_start(body, events, schedules)
                    elif (
                        body["attempt_id"] != events[-1]["attempt_id"] or body["kind"] not in _KINDS
                        or body["start_digest"] != previous
                        or (body["kind"] == "ACCEPTED" and (
                            not body["text"] or not body["response_sha256"]
                            or normalize_with_offsets(body["text"]).normalized_text != body["normalized"]
                        ))
                    ):
                        raise LedgerError("Invalid outcome evidence")
                    events.append(body)
                    previous = digest
                if db.execute("SELECT seq, digest FROM head").fetchall() != [(len(events), previous)]:
                    raise LedgerError("Missing ledger evidence")
                yield db, events, previous
        except (sqlite3.Error, KeyError, TypeError, ValueError, RecursionError, OSError) as error:
            raise LedgerError("Invalid or unavailable attempt ledger") from error

    def history(self) -> tuple[dict, ...]:
        """Detached evidence for inspection. Never used to recreate authority."""
        with self._transaction() as (_, events, _):
            return tuple(events)

    @staticmethod
    def _accepted(db, run_id, events):
        return [
            (events[i]["request"]["work_item_id"], digest)
            for i, (digest,) in zip(
                range(0, len(events) - 1, 2),
                db.execute("SELECT digest FROM events WHERE seq%2=0 ORDER BY seq"), strict=True,
            )
            if events[i]["request"]["run_id"] == run_id and events[i + 1]["kind"] == "ACCEPTED"
        ]

    def verify_run(self, run_id, accepted):
        with self._transaction() as (db, events, _):
            if len(events) % 2 or self._accepted(db, run_id, events) != accepted:
                raise LedgerError("Missing or substituted accepted evidence")

    def _verify_pending(self, pending: _Pending) -> None:
        with self._transaction() as (_, events, previous):
            if (len(events) % 2 != 1 or previous != pending.start_digest
                    or events[-1]["attempt_id"] != pending.attempt_id):
                raise LedgerError("No matching durable dispatch evidence")

    def _start(self, evidence, accepted, prior: _Outcome | None) -> _Pending:
        with self._transaction() as (db, events, previous):
            run_id = evidence["request"]["run_id"]
            if len(events) % 2 or self._accepted(db, run_id, events) != accepted:
                raise LedgerError("Unresolved or missing execution evidence")
            if prior is None:
                if any(e["request"]["run_id"] == run_id and
                       e["request"]["work_item_id"] == evidence["request"]["work_item_id"]
                       for e in events[::2]):
                    raise LedgerError("Work item already attempted")
            elif previous != prior.digest or prior.kind not in {"CONTENT", "UNKNOWN", "TRANSPORT"}:
                raise LedgerError("Missing retry evidence")
            start = dict(evidence, kind="START", attempt_id=uuid4().hex)
            _check_start(start, events)
            digest = _append(db, len(events), previous, start)
            return _Pending(start["attempt_id"], digest)

    def _finish(self, pending: _Pending, kind: str, diagnostic: str, *, response_sha256=None,
                candidate=None) -> _Outcome:
        with self._transaction() as (db, events, previous):
            if (not len(events) % 2 or previous != pending.start_digest
                    or events[-1]["attempt_id"] != pending.attempt_id or kind not in _KINDS):
                raise LedgerError("Missing or already finalized attempt")
            result = {}
            if kind == "ACCEPTED":
                text, normalized, warnings = candidate
                if not response_sha256 or not normalized or normalize_with_offsets(text).normalized_text != normalized:
                    raise LedgerError("Invalid acceptance evidence")
                threshold = events[-1]["policy"]["near_duplicate_threshold"]
                existing = [e for e in events[1::2] if e["kind"] == "ACCEPTED"]
                if any(e["text"] == text for e in existing):
                    kind, diagnostic = "CONTENT", "EXACT_DUPLICATE"
                elif any(e["normalized"] == normalized for e in existing):
                    kind, diagnostic = "CONTENT", "NORMALIZED_DUPLICATE"
                else:
                    if any(similarity_at_least(e["normalized"], normalized, threshold) for e in existing):
                        warnings += ("NEAR_DUPLICATE",)
                    result = dict(text=text, normalized=normalized, warnings=warnings)
            event = dict(
                attempt_id=pending.attempt_id, start_digest=previous, kind=kind,
                diagnostic=diagnostic, response_sha256=response_sha256, **result,
            )
            digest = _append(db, len(events), previous, event)
            return _Outcome(kind, diagnostic, digest)

    def recover_interrupted(self, *, run_id: str | None = None, approval_id: str | None = None) -> str | None:
        """After stopping the old executor, seal an uncertain request without redispatch."""
        if (run_id is None) != (approval_id is None):
            raise LedgerError("Both run and approval are required for bound recovery")
        with self._transaction() as (db, events, previous):
            if not len(events) % 2:
                return None
            start = events[-1]
            if run_id is not None and (
                start["request"]["run_id"] != run_id or start["approval_id"] != approval_id
            ):
                raise LedgerError("Pending attempt belongs to another approval")
            _append(db, len(events), previous, dict(
                attempt_id=start["attempt_id"], start_digest=previous, kind="INTERRUPTED",
                diagnostic="UNKNOWN_COMPLETION", response_sha256=None,
            ))
            return start["attempt_id"]
