"""SQLite foundation for the isolated Schema V2 record store.

The production and synthetic-test databases use the same nine-table schema,
but carry distinct SQLite application IDs and cannot be opened through this
module under the other store kind. This module provides storage primitives
only; it does not implement generation, review, approval, or promotion flows.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Literal

from pydantic import BaseModel

from src.data.v2_draft_schemas import DatasetRecordDraftV2
from src.data.v2_schemas import DatasetRecordV2

StoreKind = Literal["production", "synthetic_test"]
TransactionMode = Literal["DEFERRED", "IMMEDIATE", "EXCLUSIVE"]

SCHEMA_VERSION = 3  # Store DDL version. Annotation schema remains 2.0.
CANONICALIZATION_VERSION = "v2-json-sha256-v1"
PRODUCTION_APPLICATION_ID = 0x56325052  # ASCII "V2PR"
SYNTHETIC_TEST_APPLICATION_ID = 0x56325354  # ASCII "V2ST"

_APPLICATION_IDS: dict[str, int] = {
    "production": PRODUCTION_APPLICATION_ID,
    "synthetic_test": SYNTHETIC_TEST_APPLICATION_ID,
}


class V2StoreError(RuntimeError):
    """The database is not a supported V2 store."""


class StoreKindMismatchError(V2StoreError):
    """The database file was initialized for a different store kind."""


def _store_kind(value: str) -> StoreKind:
    if value not in _APPLICATION_IDS:
        raise ValueError("store_kind must be 'production' or 'synthetic_test'")
    return value  # type: ignore[return-value]


def _valid_final(kind, raw, digest, record_id, split, version, original_hash, normalized_hash):
    """SQLite predicate for the immutable reviewed bytes, including direct SQL writes."""
    if type(raw) is not str:
        return False
    try:
        record = DatasetRecordV2.model_validate_json(raw)
        canonical = canonical_final_json(record)
        return (
            canonical == raw.encode("utf-8") and hashlib.sha256(canonical).hexdigest() == digest
            and record.id == record_id
            and (record.split.value == "test") == (kind == "synthetic_test")
            and (split is None or record.split.value == split)
            and (version is None or version == record.normalization_version)
            and (original_hash is None or original_hash == hashlib.sha256(record.text.encode()).hexdigest())
            and (normalized_hash is None or normalized_hash == hashlib.sha256(record.normalized_text.encode()).hexdigest())
        )
    except (TypeError, ValueError, RuntimeError):
        return False


def _configure_connection(
    connection: sqlite3.Connection,
    store_kind: StoreKind,
    *,
    busy_timeout_ms: int,
) -> None:
    connection.row_factory = sqlite3.Row
    connection.create_function(
        "v2_store_kind", 0, lambda: store_kind, deterministic=True
    )
    connection.create_function("v2_valid_final", 8, _valid_final)
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA recursive_triggers = ON")
    connection.execute("PRAGMA synchronous = FULL")
    connection.execute(f"PRAGMA busy_timeout = {busy_timeout_ms}")


@contextmanager
def transaction(
    connection: sqlite3.Connection,
    mode: TransactionMode = "IMMEDIATE",
) -> Iterator[sqlite3.Connection]:
    """Run one explicit SQLite transaction and roll it back on any failure."""
    if mode not in {"DEFERRED", "IMMEDIATE", "EXCLUSIVE"}:
        raise ValueError("Unsupported SQLite transaction mode")
    if connection.in_transaction:
        raise V2StoreError("Nested transactions are not supported")

    connection.execute(f"BEGIN {mode}")
    try:
        yield connection
        connection.commit()
    except BaseException:
        if connection.in_transaction:
            connection.rollback()
        raise


_TABLE_DDL = (
    """
    CREATE TABLE v2_dataset_catalog (
        dataset_id TEXT PRIMARY KEY NOT NULL,
        dataset_name TEXT NOT NULL CHECK (length(trim(dataset_name)) > 0),
        release_no INTEGER NOT NULL CHECK (
            typeof(release_no) = 'integer' AND release_no > 0
        ),
        store_kind TEXT NOT NULL CHECK (store_kind IN ('production', 'synthetic_test')),
        schema_version TEXT NOT NULL CHECK (schema_version = '2.0'),
        normalization_version TEXT NOT NULL
            CHECK (length(trim(normalization_version)) > 0),
        parent_dataset_id TEXT,
        release_state TEXT NOT NULL CHECK (release_state IN ('building', 'sealed')),
        provenance_json TEXT NOT NULL,
        provenance_sha256 TEXT NOT NULL CHECK (
            length(provenance_sha256) = 64
            AND provenance_sha256 NOT GLOB '*[^0-9a-f]*'
        ),
        created_at TEXT NOT NULL CHECK (length(trim(created_at)) > 0),
        UNIQUE (dataset_name, release_no),
        UNIQUE (dataset_id, normalization_version),
        FOREIGN KEY (parent_dataset_id)
            REFERENCES v2_dataset_catalog(dataset_id) ON DELETE RESTRICT
    )
    """,
    """
    CREATE TABLE v2_records (
        record_id TEXT PRIMARY KEY NOT NULL,
        run_uuid TEXT NOT NULL CHECK (
            length(run_uuid) = 36
            AND substr(run_uuid, 9, 1) = '-'
            AND substr(run_uuid, 14, 1) = '-'
            AND substr(run_uuid, 19, 1) = '-'
            AND substr(run_uuid, 24, 1) = '-'
            AND lower(run_uuid) = run_uuid
            AND length(replace(run_uuid, '-', '')) = 32
            AND replace(run_uuid, '-', '') NOT GLOB '*[^0-9a-f]*'
        ),
        run_sequence INTEGER NOT NULL CHECK (
            typeof(run_sequence) = 'integer' AND run_sequence > 0
        ),
        creation_idempotency_key TEXT NOT NULL UNIQUE
            CHECK (length(trim(creation_idempotency_key)) > 0),
        next_segment_sequence INTEGER NOT NULL DEFAULT 1 CHECK (
            typeof(next_segment_sequence) = 'integer' AND next_segment_sequence > 0
        ),
        next_slot_sequence INTEGER NOT NULL DEFAULT 1 CHECK (
            typeof(next_slot_sequence) = 'integer' AND next_slot_sequence > 0
        ),
        next_comparison_sequence INTEGER NOT NULL DEFAULT 1
            CHECK (
                typeof(next_comparison_sequence) = 'integer'
                AND next_comparison_sequence > 0
            ),
        next_participant_sequence INTEGER NOT NULL DEFAULT 1
            CHECK (
                typeof(next_participant_sequence) = 'integer'
                AND next_participant_sequence > 0
            ),
        created_at TEXT NOT NULL CHECK (length(trim(created_at)) > 0),
        UNIQUE (run_uuid, run_sequence),
        CHECK (record_id = 'v2r_' || run_uuid || '_' || CAST(run_sequence AS TEXT))
    )
    """,
    """
    CREATE TABLE v2_draft_revisions (
        revision_id TEXT PRIMARY KEY NOT NULL,
        record_id TEXT NOT NULL,
        revision_no INTEGER NOT NULL CHECK (
            typeof(revision_no) = 'integer' AND revision_no > 0
        ),
        schema_version TEXT NOT NULL CHECK (schema_version = '2.0'),
        payload_json TEXT NOT NULL,
        payload_sha256 TEXT NOT NULL CHECK (
            length(payload_sha256) = 64
            AND payload_sha256 NOT GLOB '*[^0-9a-f]*'
        ),
        canonicalization_version TEXT NOT NULL
            CHECK (canonicalization_version = 'v2-json-sha256-v1'),
        parent_revision_id TEXT,
        correction_json TEXT,
        change_reason TEXT,
        created_by TEXT NOT NULL CHECK (length(trim(created_by)) > 0),
        created_at TEXT NOT NULL CHECK (length(trim(created_at)) > 0),
        idempotency_key TEXT NOT NULL UNIQUE CHECK (length(trim(idempotency_key)) > 0),
        UNIQUE (record_id, revision_no),
        UNIQUE (record_id, revision_id),
        UNIQUE (record_id, revision_id, schema_version),
        UNIQUE (revision_id, record_id, schema_version),
        FOREIGN KEY (record_id) REFERENCES v2_records(record_id) ON DELETE RESTRICT,
        FOREIGN KEY (record_id, parent_revision_id)
            REFERENCES v2_draft_revisions(record_id, revision_id) ON DELETE RESTRICT
    )
    """,
    """
    CREATE TABLE v2_review_snapshots (
        review_snapshot_id TEXT PRIMARY KEY NOT NULL,
        record_id TEXT NOT NULL,
        revision_id TEXT NOT NULL,
        review_cycle_no INTEGER NOT NULL CHECK (
            typeof(review_cycle_no) = 'integer' AND review_cycle_no > 0
        ),
        payload_kind TEXT NOT NULL CHECK (payload_kind IN ('draft', 'final')),
        schema_version TEXT NOT NULL CHECK (schema_version = '2.0'),
        payload_json TEXT NOT NULL,
        payload_sha256 TEXT NOT NULL CHECK (
            length(payload_sha256) = 64
            AND payload_sha256 NOT GLOB '*[^0-9a-f]*'
        ),
        canonicalization_version TEXT NOT NULL
            CHECK (canonicalization_version = 'v2-json-sha256-v1'),
        review_policy_version TEXT NOT NULL
            CHECK (length(trim(review_policy_version)) > 0),
        created_at TEXT NOT NULL CHECK (length(trim(created_at)) > 0),
        UNIQUE (revision_id, review_cycle_no),
        UNIQUE (
            review_snapshot_id, record_id, revision_id, schema_version,
            payload_sha256, canonicalization_version, payload_kind
        ),
        FOREIGN KEY (record_id, revision_id, schema_version)
            REFERENCES v2_draft_revisions(record_id, revision_id, schema_version)
            ON DELETE RESTRICT
    )
    """,
    """
    CREATE TABLE v2_review_decisions (
        decision_id TEXT PRIMARY KEY NOT NULL,
        review_snapshot_id TEXT NOT NULL,
        record_id TEXT NOT NULL,
        revision_id TEXT NOT NULL,
        schema_version TEXT NOT NULL CHECK (schema_version = '2.0'),
        payload_sha256 TEXT NOT NULL CHECK (
            length(payload_sha256) = 64
            AND payload_sha256 NOT GLOB '*[^0-9a-f]*'
        ),
        canonicalization_version TEXT NOT NULL
            CHECK (canonicalization_version = 'v2-json-sha256-v1'),
        payload_kind TEXT NOT NULL CHECK (payload_kind IN ('draft', 'final')),
        reviewer TEXT NOT NULL CHECK (length(trim(reviewer)) > 0),
        decision_status TEXT NOT NULL
            CHECK (decision_status IN ('approved', 'rejected', 'needs_revision')),
        reason TEXT NOT NULL DEFAULT '',
        checks_json TEXT NOT NULL,
        created_at TEXT NOT NULL CHECK (length(trim(created_at)) > 0),
        idempotency_key TEXT NOT NULL UNIQUE CHECK (length(trim(idempotency_key)) > 0),
        UNIQUE (review_snapshot_id, reviewer),
        UNIQUE (
            decision_id, review_snapshot_id, record_id, revision_id, schema_version,
            payload_sha256, canonicalization_version, payload_kind, decision_status
        ),
        FOREIGN KEY (
            review_snapshot_id, record_id, revision_id, schema_version,
            payload_sha256, canonicalization_version, payload_kind
        ) REFERENCES v2_review_snapshots (
            review_snapshot_id, record_id, revision_id, schema_version,
            payload_sha256, canonicalization_version, payload_kind
        ) ON DELETE RESTRICT
    )
    """,
    """
    CREATE TABLE v2_approved_snapshots (
        approved_snapshot_id TEXT PRIMARY KEY NOT NULL,
        review_snapshot_id TEXT NOT NULL UNIQUE,
        decision_id TEXT NOT NULL,
        record_id TEXT NOT NULL,
        revision_id TEXT NOT NULL,
        schema_version TEXT NOT NULL CHECK (schema_version = '2.0'),
        payload_sha256 TEXT NOT NULL CHECK (
            length(payload_sha256) = 64
            AND payload_sha256 NOT GLOB '*[^0-9a-f]*'
        ),
        canonicalization_version TEXT NOT NULL
            CHECK (canonicalization_version = 'v2-json-sha256-v1'),
        payload_kind TEXT NOT NULL DEFAULT 'final' CHECK (payload_kind = 'final'),
        decision_status TEXT NOT NULL DEFAULT 'approved'
            CHECK (decision_status = 'approved'),
        approved_at TEXT NOT NULL CHECK (length(trim(approved_at)) > 0),
        UNIQUE (approved_snapshot_id, record_id, payload_sha256),
        UNIQUE (review_snapshot_id, revision_id, schema_version, payload_sha256),
        FOREIGN KEY (
            review_snapshot_id, record_id, revision_id, schema_version,
            payload_sha256, canonicalization_version, payload_kind
        ) REFERENCES v2_review_snapshots (
            review_snapshot_id, record_id, revision_id, schema_version,
            payload_sha256, canonicalization_version, payload_kind
        ) ON DELETE RESTRICT,
        FOREIGN KEY (
            decision_id, review_snapshot_id, record_id, revision_id, schema_version,
            payload_sha256, canonicalization_version, payload_kind, decision_status
        ) REFERENCES v2_review_decisions (
            decision_id, review_snapshot_id, record_id, revision_id, schema_version,
            payload_sha256, canonicalization_version, payload_kind, decision_status
        ) ON DELETE RESTRICT
    )
    """,
    """
    CREATE TABLE v2_promotions (
        promotion_id TEXT PRIMARY KEY NOT NULL,
        dataset_id TEXT NOT NULL,
        idempotency_key TEXT NOT NULL UNIQUE CHECK (length(trim(idempotency_key)) > 0),
        request_sha256 TEXT NOT NULL CHECK (
            length(request_sha256) = 64
            AND request_sha256 NOT GLOB '*[^0-9a-f]*'
        ),
        committed_at TEXT NOT NULL CHECK (length(trim(committed_at)) > 0),
        UNIQUE (promotion_id, dataset_id),
        FOREIGN KEY (dataset_id) REFERENCES v2_dataset_catalog(dataset_id)
            ON DELETE RESTRICT
    )
    """,
    """
    CREATE TABLE v2_promotion_items (
        promotion_id TEXT NOT NULL,
        dataset_id TEXT NOT NULL,
        approved_snapshot_id TEXT NOT NULL,
        record_id TEXT NOT NULL,
        payload_sha256 TEXT NOT NULL CHECK (
            length(payload_sha256) = 64
            AND payload_sha256 NOT GLOB '*[^0-9a-f]*'
        ),
        split TEXT NOT NULL CHECK (split IN ('train', 'validation', 'test')),
        PRIMARY KEY (promotion_id, approved_snapshot_id),
        UNIQUE (promotion_id, record_id),
        UNIQUE (promotion_id, approved_snapshot_id, record_id, payload_sha256),
        FOREIGN KEY (promotion_id, dataset_id)
            REFERENCES v2_promotions(promotion_id, dataset_id) ON DELETE RESTRICT,
        FOREIGN KEY (approved_snapshot_id, record_id, payload_sha256)
            REFERENCES v2_approved_snapshots(
                approved_snapshot_id, record_id, payload_sha256
            ) ON DELETE RESTRICT
    )
    """,
    """
    CREATE TABLE v2_dataset_memberships (
        dataset_id TEXT NOT NULL,
        record_id TEXT NOT NULL,
        approved_snapshot_id TEXT NOT NULL,
        payload_sha256 TEXT NOT NULL CHECK (
            length(payload_sha256) = 64
            AND payload_sha256 NOT GLOB '*[^0-9a-f]*'
        ),
        split TEXT NOT NULL CHECK (split IN ('train', 'validation', 'test')),
        normalization_version TEXT NOT NULL
            CHECK (length(trim(normalization_version)) > 0),
        original_text_sha256 TEXT NOT NULL CHECK (
            length(original_text_sha256) = 64
            AND original_text_sha256 NOT GLOB '*[^0-9a-f]*'
        ),
        normalized_text_sha256 TEXT NOT NULL CHECK (
            length(normalized_text_sha256) = 64
            AND normalized_text_sha256 NOT GLOB '*[^0-9a-f]*'
        ),
        introduced_by_promotion_id TEXT NOT NULL,
        PRIMARY KEY (dataset_id, record_id),
        UNIQUE (dataset_id, approved_snapshot_id),
        UNIQUE (dataset_id, original_text_sha256),
        UNIQUE (dataset_id, normalized_text_sha256),
        FOREIGN KEY (dataset_id, normalization_version)
            REFERENCES v2_dataset_catalog(dataset_id, normalization_version)
            ON DELETE RESTRICT,
        FOREIGN KEY (record_id) REFERENCES v2_records(record_id) ON DELETE RESTRICT,
        FOREIGN KEY (approved_snapshot_id, record_id, payload_sha256)
            REFERENCES v2_approved_snapshots(
                approved_snapshot_id, record_id, payload_sha256
            ) ON DELETE RESTRICT,
        FOREIGN KEY (
            introduced_by_promotion_id, approved_snapshot_id, record_id, payload_sha256
        ) REFERENCES v2_promotion_items (
            promotion_id, approved_snapshot_id, record_id, payload_sha256
        ) ON DELETE RESTRICT
    )
    """,
)

_INDEX_DDL = (
    "CREATE INDEX idx_v2_records_run ON v2_records(run_uuid, run_sequence)",
    "CREATE INDEX idx_v2_revisions_record_order ON v2_draft_revisions(record_id, revision_no DESC)",
    "CREATE INDEX idx_v2_revisions_parent ON v2_draft_revisions(record_id, parent_revision_id)",
    "CREATE INDEX idx_v2_revisions_payload_hash ON v2_draft_revisions(payload_sha256)",
    "CREATE INDEX idx_v2_review_snapshots_revision ON v2_review_snapshots(revision_id, review_cycle_no DESC)",
    "CREATE INDEX idx_v2_review_snapshots_payload_hash ON v2_review_snapshots(payload_sha256)",
    "CREATE INDEX idx_v2_review_decisions_snapshot ON v2_review_decisions(review_snapshot_id, created_at)",
    "CREATE INDEX idx_v2_review_decisions_status ON v2_review_decisions(decision_status, created_at)",
    "CREATE INDEX idx_v2_approved_snapshots_record ON v2_approved_snapshots(record_id, revision_id)",
    "CREATE INDEX idx_v2_promotions_dataset ON v2_promotions(dataset_id, committed_at)",
    "CREATE INDEX idx_v2_promotion_items_approved ON v2_promotion_items(approved_snapshot_id)",
    "CREATE INDEX idx_v2_memberships_split ON v2_dataset_memberships(dataset_id, split)",
)

_TRIGGER_DDL = (
    """
    CREATE TRIGGER trg_v2_catalog_store_kind_insert
    BEFORE INSERT ON v2_dataset_catalog
    WHEN NEW.store_kind != v2_store_kind() OR NEW.release_state != 'building'
    BEGIN
        SELECT RAISE(ABORT, 'dataset release must match this store and start building');
    END
    """,
    """
    CREATE TRIGGER trg_v2_catalog_parent_insert
    BEFORE INSERT ON v2_dataset_catalog
    WHEN NEW.parent_dataset_id IS NOT NULL AND NOT EXISTS (
        SELECT 1 FROM v2_dataset_catalog parent
        WHERE parent.dataset_id = NEW.parent_dataset_id
          AND parent.store_kind = NEW.store_kind
          AND parent.dataset_name = NEW.dataset_name
          AND parent.release_no < NEW.release_no
          AND parent.release_state = 'sealed'
    )
    BEGIN
        SELECT RAISE(ABORT, 'parent release must be sealed and match the store and dataset');
    END
    """,
    """
    CREATE TRIGGER trg_v2_catalog_update_only_seal
    BEFORE UPDATE ON v2_dataset_catalog
    WHEN NOT (
        OLD.release_state = 'building'
        AND NEW.release_state = 'sealed'
        AND NEW.dataset_id IS OLD.dataset_id
        AND NEW.dataset_name IS OLD.dataset_name
        AND NEW.release_no IS OLD.release_no
        AND NEW.store_kind IS OLD.store_kind
        AND NEW.schema_version IS OLD.schema_version
        AND NEW.normalization_version IS OLD.normalization_version
        AND NEW.parent_dataset_id IS OLD.parent_dataset_id
        AND NEW.provenance_json IS OLD.provenance_json
        AND NEW.provenance_sha256 IS OLD.provenance_sha256
        AND NEW.created_at IS OLD.created_at
    )
    BEGIN
        SELECT RAISE(ABORT, 'dataset releases may only transition from building to sealed');
    END
    """,
    """
    CREATE TRIGGER trg_v2_catalog_no_delete
    BEFORE DELETE ON v2_dataset_catalog
    BEGIN
        SELECT RAISE(ABORT, 'dataset releases are immutable and cannot be deleted');
    END
    """,
    """
    CREATE TRIGGER trg_v2_approval_valid_insert
    BEFORE INSERT ON v2_approved_snapshots
    WHEN NOT EXISTS (
        SELECT 1 FROM v2_review_snapshots reviewed
        WHERE reviewed.review_snapshot_id = NEW.review_snapshot_id
          AND reviewed.payload_kind = 'final'
          AND v2_valid_final(v2_store_kind(), reviewed.payload_json, NEW.payload_sha256,
                             NEW.record_id, NULL, NULL, NULL, NULL)
    )
    BEGIN
        SELECT RAISE(ABORT, 'invalid final approval payload');
    END
    """,
    """
    CREATE TRIGGER trg_v2_promotions_valid_insert
    BEFORE INSERT ON v2_promotions
    WHEN NOT EXISTS (
        SELECT 1 FROM v2_dataset_catalog dataset
        WHERE dataset.dataset_id = NEW.dataset_id
          AND dataset.store_kind = v2_store_kind()
          AND dataset.release_state = 'building'
    )
    BEGIN
        SELECT RAISE(ABORT, 'promotion target must be a building release in this store');
    END
    """,
    """
    CREATE TRIGGER trg_v2_promotion_items_valid_insert
    BEFORE INSERT ON v2_promotion_items
    WHEN NOT EXISTS (
        SELECT 1
        FROM v2_promotions promotion
        JOIN v2_dataset_catalog dataset ON dataset.dataset_id = promotion.dataset_id
        JOIN v2_approved_snapshots approval ON approval.approved_snapshot_id = NEW.approved_snapshot_id
        JOIN v2_review_snapshots reviewed USING (review_snapshot_id)
        WHERE promotion.promotion_id = NEW.promotion_id
          AND promotion.dataset_id = NEW.dataset_id
          AND dataset.store_kind = v2_store_kind()
          AND dataset.release_state = 'building'
          AND v2_valid_final(v2_store_kind(), reviewed.payload_json, NEW.payload_sha256,
                             NEW.record_id, NEW.split, dataset.normalization_version, NULL, NULL)
          AND (
              (dataset.store_kind = 'production'
                  AND NEW.split IN ('train', 'validation'))
              OR (dataset.store_kind = 'synthetic_test' AND NEW.split = 'test')
          )
    )
    BEGIN
        SELECT RAISE(ABORT, 'promotion item split or store kind is not permitted');
    END
    """,
    """
    CREATE TRIGGER trg_v2_membership_valid_insert
    BEFORE INSERT ON v2_dataset_memberships
    WHEN NOT EXISTS (
        SELECT 1 FROM v2_dataset_catalog dataset
        JOIN v2_promotion_items item ON item.promotion_id = NEW.introduced_by_promotion_id
            AND item.approved_snapshot_id = NEW.approved_snapshot_id
        JOIN v2_approved_snapshots approval ON approval.approved_snapshot_id = item.approved_snapshot_id
        JOIN v2_review_snapshots reviewed USING (review_snapshot_id)
        WHERE dataset.dataset_id = NEW.dataset_id
          AND dataset.store_kind = v2_store_kind()
          AND dataset.release_state = 'building'
          AND dataset.normalization_version = NEW.normalization_version
          AND item.split = NEW.split
          AND v2_valid_final(v2_store_kind(), reviewed.payload_json, NEW.payload_sha256,
                             NEW.record_id, NEW.split, NEW.normalization_version,
                             NEW.original_text_sha256, NEW.normalized_text_sha256)
          AND (item.dataset_id = NEW.dataset_id OR EXISTS (
              SELECT 1 FROM v2_dataset_memberships parent
              WHERE parent.dataset_id = dataset.parent_dataset_id
                AND parent.record_id = NEW.record_id
                AND parent.approved_snapshot_id = NEW.approved_snapshot_id
                AND parent.introduced_by_promotion_id = NEW.introduced_by_promotion_id
                AND parent.payload_sha256 = NEW.payload_sha256
                AND parent.split = NEW.split
          ))
          AND (
              (dataset.store_kind = 'production'
                  AND NEW.split IN ('train', 'validation'))
              OR (dataset.store_kind = 'synthetic_test' AND NEW.split = 'test')
          )
    )
    BEGIN
        SELECT RAISE(ABORT, 'membership split or store kind is not permitted');
    END
    """,
    """
    CREATE TRIGGER trg_v2_membership_no_update
    BEFORE UPDATE ON v2_dataset_memberships
    BEGIN
        SELECT RAISE(ABORT, 'dataset memberships are immutable');
    END
    """,
    """
    CREATE TRIGGER trg_v2_membership_no_delete
    BEFORE DELETE ON v2_dataset_memberships
    BEGIN
        SELECT RAISE(ABORT, 'dataset memberships are immutable');
    END
    """,
    """
    CREATE TRIGGER trg_v2_records_counters_monotonic
    BEFORE UPDATE ON v2_records
    WHEN NEW.record_id IS NOT OLD.record_id
      OR NEW.run_uuid IS NOT OLD.run_uuid
      OR NEW.run_sequence IS NOT OLD.run_sequence
      OR NEW.creation_idempotency_key IS NOT OLD.creation_idempotency_key
      OR NEW.created_at IS NOT OLD.created_at
      OR NEW.next_segment_sequence < OLD.next_segment_sequence
      OR NEW.next_slot_sequence < OLD.next_slot_sequence
      OR NEW.next_comparison_sequence < OLD.next_comparison_sequence
      OR NEW.next_participant_sequence < OLD.next_participant_sequence
    BEGIN
        SELECT RAISE(ABORT, 'record identity is immutable and ID counters cannot decrease');
    END
    """,
    """
    CREATE TRIGGER trg_v2_records_no_delete
    BEFORE DELETE ON v2_records
    BEGIN
        SELECT RAISE(ABORT, 'record identities are permanent');
    END
    """,
)

for _table_name in (
    "v2_draft_revisions",
    "v2_review_snapshots",
    "v2_review_decisions",
    "v2_approved_snapshots",
    "v2_promotions",
    "v2_promotion_items",
):
    _TRIGGER_DDL += (
        f"""
        CREATE TRIGGER trg_{_table_name}_no_update
        BEFORE UPDATE ON {_table_name}
        BEGIN
            SELECT RAISE(ABORT, '{_table_name} rows are immutable');
        END
        """,
        f"""
        CREATE TRIGGER trg_{_table_name}_no_delete
        BEFORE DELETE ON {_table_name}
        BEGIN
            SELECT RAISE(ABORT, '{_table_name} rows are immutable');
        END
        """,
    )

_EXPECTED_TABLES = {
    "v2_dataset_catalog",
    "v2_records",
    "v2_draft_revisions",
    "v2_review_snapshots",
    "v2_review_decisions",
    "v2_approved_snapshots",
    "v2_promotions",
    "v2_promotion_items",
    "v2_dataset_memberships",
}
_EXPECTED_INDEXES = {
    statement.split("CREATE INDEX ", 1)[1].split(" ON ", 1)[0]
    for statement in _INDEX_DDL
}
_EXPECTED_TRIGGERS = {
    f"trg_{table_name}_{action}"
    for table_name in (
        "v2_draft_revisions",
        "v2_review_snapshots",
        "v2_review_decisions",
        "v2_approved_snapshots",
        "v2_promotions",
        "v2_promotion_items",
    )
    for action in ("no_update", "no_delete")
} | {
    "trg_v2_catalog_store_kind_insert",
    "trg_v2_catalog_parent_insert",
    "trg_v2_catalog_update_only_seal",
    "trg_v2_catalog_no_delete",
    "trg_v2_approval_valid_insert",
    "trg_v2_promotions_valid_insert",
    "trg_v2_promotion_items_valid_insert",
    "trg_v2_membership_valid_insert",
    "trg_v2_membership_no_update",
    "trg_v2_membership_no_delete",
    "trg_v2_records_counters_monotonic",
    "trg_v2_records_no_delete",
}


def _normalize_schema_sql(sql: str) -> str:
    """Normalize insignificant whitespace while retaining SQL literals."""
    return " ".join(sql.strip().rstrip(";").split())


def _named_ddl(statement: str, object_type: str) -> tuple[str, str]:
    match = re.search(
        rf"\bCREATE\s+{re.escape(object_type)}\s+([A-Za-z_][A-Za-z0-9_]*)\b",
        statement,
        flags=re.IGNORECASE,
    )
    if match is None:
        raise RuntimeError(f"Could not identify {object_type} in schema DDL")
    return match.group(1), _normalize_schema_sql(statement)


_EXPECTED_SCHEMA_DEFINITIONS = {
    **{
        ("table", name): definition
        for name, definition in (
            _named_ddl(statement, "TABLE") for statement in _TABLE_DDL
        )
    },
    **{
        ("index", name): definition
        for name, definition in (
            _named_ddl(statement, "INDEX") for statement in _INDEX_DDL
        )
    },
    **{
        ("trigger", name): definition
        for name, definition in (
            _named_ddl(statement, "TRIGGER") for statement in _TRIGGER_DDL
        )
    },
}


def _verify_schema(connection: sqlite3.Connection, store_kind: StoreKind) -> None:
    application_id = connection.execute("PRAGMA application_id").fetchone()[0]
    if application_id != _APPLICATION_IDS[store_kind]:
        raise StoreKindMismatchError(
            f"Database application_id does not match {store_kind!r} store"
        )
    version = connection.execute("PRAGMA user_version").fetchone()[0]
    if version != SCHEMA_VERSION:
        raise V2StoreError(
            f"Unsupported V2 store schema version {version}; expected {SCHEMA_VERSION}"
        )

    objects = connection.execute(
        "SELECT type, name, sql FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'"
    ).fetchall()
    tables = {row["name"] for row in objects if row["type"] == "table"}
    indexes = {row["name"] for row in objects if row["type"] == "index"}
    triggers = {row["name"] for row in objects if row["type"] == "trigger"}
    if tables != _EXPECTED_TABLES:
        raise V2StoreError("V2 store has a missing or unexpected table")
    if not _EXPECTED_INDEXES.issubset(indexes):
        raise V2StoreError("V2 store is missing a required index")
    if triggers != _EXPECTED_TRIGGERS:
        raise V2StoreError("V2 store is missing a required trigger")

    actual_definitions = {
        (row["type"], row["name"]): _normalize_schema_sql(row["sql"])
        for row in objects
        if row["type"] in {"table", "index", "trigger"} and row["sql"] is not None
    }
    for object_key, expected_sql in _EXPECTED_SCHEMA_DEFINITIONS.items():
        if actual_definitions.get(object_key) != expected_sql:
            object_type, object_name = object_key
            raise V2StoreError(
                f"V2 store has a missing or mismatched {object_type}: {object_name}"
            )


def initialize_v2_store(
    path: str | Path,
    store_kind: StoreKind,
    *,
    timeout: float = 30.0,
) -> Path:
    """Create a new V2 store or verify an existing compatible one."""
    kind = _store_kind(store_kind)
    if timeout <= 0:
        raise ValueError("timeout must be positive")
    database_path = Path(path).expanduser().resolve()
    database_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(
        str(database_path), timeout=timeout, isolation_level=None
    )
    try:
        _configure_connection(
            connection, kind, busy_timeout_ms=int(timeout * 1000)
        )
        application_id = connection.execute("PRAGMA application_id").fetchone()[0]
        version = connection.execute("PRAGMA user_version").fetchone()[0]
        user_objects = connection.execute(
            "SELECT COUNT(*) FROM sqlite_master "
            "WHERE name NOT LIKE 'sqlite_%'"
        ).fetchone()[0]

        if application_id == _APPLICATION_IDS[kind] and version == SCHEMA_VERSION:
            _verify_schema(connection, kind)
            return database_path
        if application_id != 0 and application_id != _APPLICATION_IDS[kind]:
            raise StoreKindMismatchError(
                "Refusing to initialize a database assigned to another store kind"
            )
        if application_id != 0 or version != 0 or user_objects:
            raise V2StoreError(
                "Refusing to initialize a non-empty or differently versioned database"
            )

        with transaction(connection, "IMMEDIATE"):
            for statement in _TABLE_DDL:
                connection.execute(statement)
            for statement in _INDEX_DDL:
                connection.execute(statement)
            for statement in _TRIGGER_DDL:
                connection.execute(statement)
            connection.execute(
                f"PRAGMA application_id = {_APPLICATION_IDS[kind]}"
            )
            connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

        _verify_schema(connection, kind)
        return database_path
    finally:
        connection.close()


def connect_v2_store(
    path: str | Path,
    store_kind: StoreKind,
    *,
    timeout: float = 30.0,
) -> sqlite3.Connection:
    """Open a previously initialized store and verify its physical kind."""
    kind = _store_kind(store_kind)
    if timeout <= 0:
        raise ValueError("timeout must be positive")
    database_path = Path(path).expanduser().resolve()
    if not database_path.is_file():
        raise FileNotFoundError(database_path)
    connection = sqlite3.connect(
        str(database_path), timeout=timeout, isolation_level=None
    )
    try:
        _configure_connection(
            connection, kind, busy_timeout_ms=int(timeout * 1000)
        )
        _verify_schema(connection, kind)
    except BaseException:
        connection.close()
        raise
    return connection


def canonical_json_bytes(
    model: BaseModel,
    *,
    payload_kind: Literal["draft", "final"],
) -> bytes:
    """Serialize an already validated Pydantic model using the V2 contract."""
    if not isinstance(model, BaseModel):
        raise TypeError("Canonical V2 payloads must be Pydantic models")
    if payload_kind not in {"draft", "final"}:
        raise ValueError("payload_kind must be 'draft' or 'final'")
    if payload_kind == "final" and not isinstance(model, DatasetRecordV2):
        raise TypeError("Final V2 payloads must be DatasetRecordV2 models")

    payload = model.model_dump(
        mode="json",
        exclude_unset=(payload_kind == "draft"),
    )
    if isinstance(model, DatasetRecordV2):
        DatasetRecordV2.model_validate(payload)
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return canonical.encode("utf-8")


def canonical_draft_json(record: DatasetRecordDraftV2) -> bytes:
    if not isinstance(record, DatasetRecordDraftV2):
        raise TypeError("record must be a DatasetRecordDraftV2")
    return canonical_json_bytes(record, payload_kind="draft")


def canonical_final_json(record: DatasetRecordV2) -> bytes:
    if not isinstance(record, DatasetRecordV2):
        raise TypeError("record must be a DatasetRecordV2")
    return canonical_json_bytes(record, payload_kind="final")


def payload_sha256(
    model: BaseModel,
    *,
    payload_kind: Literal["draft", "final"],
) -> str:
    return hashlib.sha256(
        canonical_json_bytes(model, payload_kind=payload_kind)
    ).hexdigest()


def draft_payload_sha256(record: DatasetRecordDraftV2) -> str:
    return hashlib.sha256(canonical_draft_json(record)).hexdigest()


def final_payload_sha256(record: DatasetRecordV2) -> str:
    return hashlib.sha256(canonical_final_json(record)).hexdigest()
