"""Development Only — Not Secure

The local operator explicitly approves a reviewed RunSpecification. The default
registry lives under LocalAppData, outside the source tree. Keep it and all
SQLite sidecars and backups together in a private, non-synced local directory.
Create a new registry explicitly, never as recovery for a missing registry.

The login name is an audit label, not an authenticated Windows SID. Any code
running as this user can invoke this API, change the clock, rewrite checksums,
or replace/roll back the database. Checksums detect inconsistent storage only.
No OS-level separation or protection against that user is provided.

All timestamps are integer microseconds since the Unix epoch (UTC). Expiration
is inclusive and recorded on access. An interrupted ACTIVE run cannot resume
from disk. Mark it FAILED or REVOKED and approve a new run ID.
"""

import getpass
import json
import os
import sqlite3
import time
from contextlib import closing, contextmanager
from dataclasses import FrozenInstanceError, asdict, dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Iterator
from uuid import uuid4
from weakref import WeakKeyDictionary

from pydantic import Field, TypeAdapter
from pydantic.dataclasses import dataclass as contract

from .contracts import _Digest, _Identifier, _NonBlank, _STRICT
from .integrity import _canonical, _digest
from .run_spec import RunSpecification


class ApprovalError(ValueError):
    """Approval denied or registry unavailable. Never continue generation."""


class ApprovalState(StrEnum):
    APPROVED = "APPROVED"
    ACTIVE = "ACTIVE"
    COMPLETED = "COMPLETED"
    REVOKED = "REVOKED"
    EXPIRED = "EXPIRED"
    FAILED = "FAILED"


_LIVE = (ApprovalState.APPROVED, ApprovalState.ACTIVE)
_Timestamp = Annotated[int, Field(ge=0, le=2**63 - 1)]
_ApprovalID = Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
_ACTIVATION_ID = TypeAdapter(_ApprovalID | None)


@contract(frozen=True, slots=True, kw_only=True, config=_STRICT)
class _ReferenceFields:
    approval_id: _ApprovalID
    run_id: _Identifier
    run_spec_sha256: _Digest
    scenario_catalog_sha256: _Digest
    approved_by: _NonBlank
    approved_at: _Timestamp
    expires_at: _Timestamp

    def __post_init__(self) -> None:
        if self.expires_at <= self.approved_at:
            raise ApprovalError("Approval must expire after issuance")


class ApprovedRunReference(_ReferenceFields):
    """Portable receipt. Only a fresh registry check establishes current status."""

    __slots__ = ()

    def __init__(self, /, **values) -> None:
        if hasattr(self, "approval_id"):
            raise FrozenInstanceError("Cannot reinitialize an approval reference")
        super().__init__(**values)

    def __setstate__(self, state: object) -> None:
        raise FrozenInstanceError("Cannot replace approval reference state")

    def __reduce__(self):
        return ApprovedRunReference.from_json, (self.to_json(),)

    def to_json(self) -> str:
        return _canonical(asdict(self))

    @classmethod
    def from_json(cls, encoded: str) -> "ApprovedRunReference":
        if type(encoded) is not str:
            raise ApprovalError("Expected canonical approval reference text")
        try:
            data = json.loads(encoded)
            if not isinstance(data, dict):
                raise ApprovalError("Expected approval reference object")
            receipt = cls(**data)
        except (ValueError, TypeError, RecursionError) as error:
            raise ApprovalError("Invalid approval reference") from error
        # Exact comparison also rejects duplicate keys.
        if receipt.to_json() != encoded:
            raise ApprovalError("Noncanonical approval reference")
        return receipt


class _LocalOnly:
    __slots__ = ()

    def __reduce_ex__(self, protocol):
        raise TypeError("Live approval objects cannot be copied or serialized")

    def __getstate__(self):
        raise TypeError("Live approval objects have no transferable state")

    def __setstate__(self, state):
        raise TypeError("Live approval objects cannot be restored")


class ActiveRun(_LocalOnly):
    """Opaque handle recognized by identity only in the issuing authority."""

    __slots__ = ("__weakref__",)


_APPLICATION_ID = 0x56324150  # V2AP
_SCHEMA_VERSION = 1
_TABLE = """CREATE TABLE approvals (
    run_id TEXT PRIMARY KEY NOT NULL,
    approval_id TEXT UNIQUE NOT NULL,
    reference_json TEXT NOT NULL,
    spec_json TEXT NOT NULL,
    state TEXT NOT NULL CHECK (state IN ('APPROVED','ACTIVE','COMPLETED','REVOKED','EXPIRED','FAILED')),
    activation_id TEXT UNIQUE,
    activated_at INTEGER,
    changed_at INTEGER NOT NULL,
    record_sha256 TEXT NOT NULL
) STRICT"""


def default_registry_path() -> Path:
    """Return an absolute local path without creating any files."""
    root = os.environ.get("LOCALAPPDATA" if os.name == "nt" else "XDG_STATE_HOME")
    if not root and os.name == "nt":
        raise ApprovalError("LOCALAPPDATA is required for the development registry")
    base = Path(root) if root else Path.home() / ".local" / "state"
    if not base.is_absolute():
        raise ApprovalError("Expected an absolute local state directory")
    return base / "StudentsCareersNLU" / "development" / "approvals.sqlite3"


def _now() -> int:
    return time.time_ns() // 1000


def _snapshot(spec: RunSpecification) -> RunSpecification:
    if type(spec) is not RunSpecification:
        raise ApprovalError("RunSpecification required")
    return RunSpecification.from_json(spec.to_json())


def _checksum(columns: dict) -> str:
    return _digest({"domain": "scnlu-v2-approval-record-v1", "payload": columns})


@dataclass(frozen=True, slots=True)
class _Record:
    reference: ApprovedRunReference
    spec: RunSpecification
    state: ApprovalState
    changed_at: int
    activation_id: str | None = None
    activated_at: int | None = None

    def columns(self) -> dict:
        values = dict(
            run_id=self.reference.run_id, approval_id=self.reference.approval_id,
            reference_json=self.reference.to_json(), spec_json=self.spec.to_json(),
            state=self.state.value, activation_id=self.activation_id,
            activated_at=self.activated_at, changed_at=self.changed_at,
        )
        return {**values, "record_sha256": _checksum(values)}

    @classmethod
    def read(cls, row: sqlite3.Row) -> "_Record":
        values = dict(row)
        checksum = values.pop("record_sha256")
        if checksum != _checksum(values):
            raise ApprovalError("Approval record checksum mismatch")
        ref = ApprovedRunReference.from_json(row["reference_json"])
        spec = RunSpecification.from_json(row["spec_json"])
        if (
            row["approval_id"] != ref.approval_id or row["run_id"] != ref.run_id
            or spec.run_id != ref.run_id or spec.run_spec_sha256 != ref.run_spec_sha256
            or spec.scenario_catalog_sha256 != ref.scenario_catalog_sha256
        ):
            raise ApprovalError("Stored run binding mismatch")
        state = ApprovalState(row["state"])
        changed, activated = row["changed_at"], row["activated_at"]
        activation_id = _ACTIVATION_ID.validate_python(row["activation_id"], strict=True)
        if (
            changed < ref.approved_at
            or (changed >= ref.expires_at) != (state == ApprovalState.EXPIRED)
            or (activation_id is None) != (activated is None)
            or (activated is not None and not ref.approved_at <= activated <= changed)
            or (activated is not None and activated >= ref.expires_at)
            or (state == ApprovalState.APPROVED and (changed != ref.approved_at or activated is not None))
            or (state == ApprovalState.ACTIVE and activated != changed)
            or (state == ApprovalState.COMPLETED and activated is None)
        ):
            raise ApprovalError("Invalid approval history")
        return cls(ref, spec, state, changed, activation_id, activated)


class ApprovalAuthority(_LocalOnly):
    """Development Only — Not Secure. Open an existing local registry."""

    __slots__ = ("_path", "_sessions")

    def __init__(self, path: str | Path | None = None) -> None:
        self._path = (default_registry_path() if path is None else Path(path)).resolve()
        self._sessions: WeakKeyDictionary[ActiveRun, tuple[ApprovedRunReference, str]] = WeakKeyDictionary()
        with self._transaction():
            pass

    @classmethod
    def create(cls, path: str | Path | None = None) -> "ApprovalAuthority":
        """Explicit first-time provisioning. Never overwrite or adopt an existing file."""
        target = (default_registry_path() if path is None else Path(path)).resolve()
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.touch(exist_ok=False)
            with closing(sqlite3.connect(target.as_uri() + "?mode=rw", uri=True)) as db, db:
                db.execute("BEGIN IMMEDIATE")
                db.execute(_TABLE)
                db.execute(f"PRAGMA application_id = {_APPLICATION_ID}")
                db.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")
        except (OSError, sqlite3.Error) as error:
            raise ApprovalError("Cannot create a fresh approval registry") from error
        return cls(target)

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        # Reserve the writer before reading state or the clock, including on
        # verification, which may have to persist expiration.
        try:
            with closing(sqlite3.connect(self._path.as_uri() + "?mode=rw", uri=True)) as db, db:
                db.execute("PRAGMA trusted_schema = OFF")
                db.execute("PRAGMA synchronous = FULL")
                db.execute("BEGIN IMMEDIATE")
                if (
                    db.execute("PRAGMA application_id").fetchone()[0] != _APPLICATION_ID
                    or db.execute("PRAGMA user_version").fetchone()[0] != _SCHEMA_VERSION
                    or db.execute("SELECT sql FROM sqlite_schema WHERE sql IS NOT NULL").fetchall()
                    != [(_TABLE,)]
                ):
                    raise ApprovalError("Invalid approval registry schema")
                db.row_factory = sqlite3.Row
                yield db
        except ApprovalError:
            raise
        except (sqlite3.Error, OSError, ValueError, TypeError, RecursionError) as error:
            raise ApprovalError("Approval registry unavailable or malformed") from error

    def approve(self, spec: RunSpecification, *, expires_at: int) -> ApprovedRunReference:
        """Explicit operator decision. The caller supplies a reviewed spec, never a catalog."""
        reviewed = _snapshot(spec)
        with self._transaction() as db:
            ref = ApprovedRunReference(
                approval_id=uuid4().hex, run_id=reviewed.run_id,
                run_spec_sha256=reviewed.run_spec_sha256,
                scenario_catalog_sha256=reviewed.scenario_catalog_sha256,
                approved_by=getpass.getuser(), approved_at=_now(), expires_at=expires_at,
            )
            record = _Record(ref, reviewed, ApprovalState.APPROVED, ref.approved_at)
            try:
                db.execute(
                    "INSERT INTO approvals VALUES (:run_id, :approval_id, :reference_json, "
                    ":spec_json, :state, :activation_id, :activated_at, :changed_at, :record_sha256)",
                    record.columns(),
                )
            except sqlite3.IntegrityError as error:
                raise ApprovalError("Duplicate run or approval ID") from error
        return ref

    @staticmethod
    def _transition(db: sqlite3.Connection, record: _Record, state: ApprovalState, now: int) -> _Record:
        updated = replace(
            record, state=state, changed_at=now,
            activation_id=uuid4().hex if state == ApprovalState.ACTIVE else record.activation_id,
            activated_at=now if state == ApprovalState.ACTIVE else record.activated_at,
        )
        result = db.execute(
            "UPDATE approvals SET state=:state, activation_id=:activation_id, "
            "activated_at=:activated_at, changed_at=:changed_at, "
            "record_sha256=:record_sha256 WHERE run_id=:run_id AND approval_id=:approval_id "
            "AND state=:previous",
            {**updated.columns(), "previous": record.state.value},
        )
        if result.rowcount != 1:
            raise ApprovalError("Stale approval")
        return updated

    @staticmethod
    def _load(db: sqlite3.Connection, run_id: str) -> tuple[_Record, int]:
        if type(run_id) is not str:
            raise ApprovalError("Invalid run ID")
        row = db.execute("SELECT * FROM approvals WHERE run_id=?", (run_id,)).fetchone()
        if row is None:
            raise ApprovalError("Missing run approval")
        record = _Record.read(row)
        now = _now()
        if now < record.changed_at:
            raise ApprovalError("Clock predates latest approval event")
        if record.state in _LIVE and now >= record.reference.expires_at:
            record = ApprovalAuthority._transition(db, record, ApprovalState.EXPIRED, now)
        return record, now

    def lookup(self, run_id: str) -> tuple[ApprovedRunReference, ApprovalState]:
        """Read a receipt and current status for inspection, including terminal runs."""
        with self._transaction() as db:
            record, _ = self._load(db, run_id)
            return record.reference, record.state

    def load_approved(self, run_id: str) -> tuple[ApprovedRunReference, RunSpecification]:
        """Load both inputs to activation from one verified, unconsumed registry row."""
        with self._transaction() as db:
            record, _ = self._load(db, run_id)
        # Leave the transaction before denying access so expiration is persisted.
        if record.state != ApprovalState.APPROVED:
            raise ApprovalError(f"Run is {record.state.value}")
        return record.reference, record.spec

    @contextmanager
    def _checked(self, reference: ApprovedRunReference, allowed: tuple[ApprovalState, ...]):
        if type(reference) is not ApprovedRunReference:
            raise ApprovalError("Approval reference required")
        receipt = ApprovedRunReference.from_json(reference.to_json())
        with self._transaction() as db:
            record, now = self._load(db, receipt.run_id)
            if record.state in allowed:
                if record.reference != receipt:
                    raise ApprovalError("Approval reference mismatch")
                yield db, record, now
                return
        # Commit any lazy expiration even though the requested operation failed.
        raise ApprovalError(f"Run is {record.state.value}")

    def activate(self, reference: ApprovedRunReference, spec: RunSpecification) -> ActiveRun:
        expected = _snapshot(spec)
        with self._checked(reference, (ApprovalState.APPROVED,)) as (db, record, now):
            if record.spec != expected:
                raise ApprovalError("Run specification mismatch")
            active = self._transition(db, record, ApprovalState.ACTIVE, now)
            if active.activation_id is None:
                raise ApprovalError("Missing activation ID")
        handle = ActiveRun()
        # Keep the receipt read from SQLite, independent of the caller's object.
        self._sessions[handle] = (record.reference, active.activation_id)
        return handle

    @contextmanager
    def _active(self, handle: ActiveRun):
        session = self._sessions.get(handle) if type(handle) is ActiveRun else None
        if session is None:
            raise ApprovalError("Live activation required")
        reference, activation_id = session
        with self._checked(reference, (ApprovalState.ACTIVE,)) as (db, record, now):
            if record.activation_id != activation_id:
                raise ApprovalError("Activation mismatch")
            yield db, record, now

    def verify_active(self, handle: ActiveRun) -> RunSpecification:
        """Recheck before each execution and return a freshly validated stored spec."""
        with self._active(handle) as (_, record, _):
            return record.spec

    def complete(self, handle: ActiveRun) -> None:
        with self._active(handle) as (db, record, now):
            self._transition(db, record, ApprovalState.COMPLETED, now)
        self._sessions.pop(handle, None)

    def revoke(self, reference: ApprovedRunReference) -> None:
        with self._checked(reference, _LIVE) as (db, record, now):
            self._transition(db, record, ApprovalState.REVOKED, now)

    def fail(self, reference: ApprovedRunReference) -> None:
        with self._checked(reference, _LIVE) as (db, record, now):
            self._transition(db, record, ApprovalState.FAILED, now)
