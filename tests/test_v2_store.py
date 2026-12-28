import hashlib
import json
import math
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pydantic import BaseModel, ConfigDict

from src.data import v2_store
from src.data.v2_draft_schemas import DatasetRecordDraftV2
from src.data.v2_schemas import DatasetRecordV2
from src.data.v2_store import (
    CANONICALIZATION_VERSION,
    SCHEMA_VERSION,
    StoreKindMismatchError,
    V2StoreError,
    canonical_draft_json,
    canonical_final_json,
    canonical_json_bytes,
    connect_v2_store,
    draft_payload_sha256,
    final_payload_sha256,
    initialize_v2_store,
    payload_sha256,
    transaction,
)


_TABLES = {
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
_INDEXES = {
    "idx_v2_records_run",
    "idx_v2_revisions_record_order",
    "idx_v2_revisions_parent",
    "idx_v2_revisions_payload_hash",
    "idx_v2_review_snapshots_revision",
    "idx_v2_review_snapshots_payload_hash",
    "idx_v2_review_decisions_snapshot",
    "idx_v2_review_decisions_status",
    "idx_v2_approved_snapshots_record",
    "idx_v2_promotions_dataset",
    "idx_v2_promotion_items_approved",
    "idx_v2_memberships_split",
}


def insert_catalog(connection, dataset_id="dataset-1", store_kind="production"):
    connection.execute(
        """
        INSERT INTO v2_dataset_catalog (
            dataset_id, dataset_name, release_no, store_kind, schema_version,
            normalization_version, parent_dataset_id, release_state,
            provenance_json, provenance_sha256, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, NULL, 'building', ?, ?, ?)
        """,
        (
            dataset_id,
            "students-careers-v2",
            1,
            store_kind,
            "2.0",
            "scnlu-norm-v2;ucd=16.0.0;whitespace=ws-set-v1",
            '{"source":"test"}',
            "0" * 64,
            "2026-01-01T00:00:00Z",
        ),
    )


def insert_record(connection, suffix="1"):
    run_uuid = f"00000000-0000-4000-8000-{int(suffix):012x}"
    record_id = f"v2r_{run_uuid}_{int(suffix)}"
    connection.execute(
        """
        INSERT INTO v2_records (
            record_id, run_uuid, run_sequence, creation_idempotency_key, created_at
        ) VALUES (?, ?, ?, ?, ?)
        """,
        (
            record_id,
            run_uuid,
            int(suffix),
            f"create-{suffix}",
            "2026-01-01T00:00:00Z",
        ),
    )
    return record_id


def insert_revision(connection, record_id, *, revision_id="revision-1", revision_no=1):
    connection.execute(
        """
        INSERT INTO v2_draft_revisions (
            revision_id, record_id, revision_no, schema_version, payload_json,
            payload_sha256, canonicalization_version, parent_revision_id,
            correction_json, change_reason, created_by, created_at, idempotency_key
        ) VALUES (?, ?, ?, '2.0', ?, ?, ?, NULL, NULL, NULL, ?, ?, ?)
        """,
        (
            revision_id,
            record_id,
            revision_no,
            '{"schema_version":"2.0"}',
            "a" * 64,
            CANONICALIZATION_VERSION,
            "generator",
            "2026-01-01T00:00:00Z",
            f"revision-request-{revision_id}",
        ),
    )


def reviewed_json(connection, record_id):
    payload = final_payload()
    payload["id"] = record_id
    if connection.execute("SELECT v2_store_kind()").fetchone()[0] == "synthetic_test":
        payload["split"] = "test"
    return canonical_final_json(DatasetRecordV2.model_validate(payload)).decode()


def reviewed_digest(connection, record_id):
    return hashlib.sha256(reviewed_json(connection, record_id).encode()).hexdigest()


def insert_review_snapshot(
    connection,
    record_id,
    *,
    revision_id="revision-1",
    snapshot_id="snapshot-1",
    schema_version="2.0",
    payload_sha256_value=None,
    payload_json=None,
    payload_kind="final",
    cycle_no=1,
):
    connection.execute(
        """
        INSERT INTO v2_review_snapshots (
            review_snapshot_id, record_id, revision_id, review_cycle_no,
            payload_kind, schema_version, payload_json, payload_sha256,
            canonicalization_version, review_policy_version, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'one-human-v1', ?)
        """,
        (
            snapshot_id,
            record_id,
            revision_id,
            cycle_no,
            payload_kind,
            schema_version,
            payload_json if payload_json is not None else reviewed_json(connection, record_id),
            payload_sha256_value or reviewed_digest(connection, record_id),
            CANONICALIZATION_VERSION,
            "2026-01-01T00:00:00Z",
        ),
    )


def insert_decision(
    connection,
    record_id,
    *,
    decision_id="decision-1",
    snapshot_id="snapshot-1",
    revision_id="revision-1",
    schema_version="2.0",
    payload_sha256_value=None,
    payload_kind="final",
    status="approved",
):
    connection.execute(
        """
        INSERT INTO v2_review_decisions (
            decision_id, review_snapshot_id, record_id, revision_id, schema_version,
            payload_sha256, canonicalization_version, payload_kind, reviewer,
            decision_status, reason, checks_json, created_at, idempotency_key
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'Reviewer A', ?, '', '[]', ?, ?)
        """,
        (
            decision_id,
            snapshot_id,
            record_id,
            revision_id,
            schema_version,
            payload_sha256_value or reviewed_digest(connection, record_id),
            CANONICALIZATION_VERSION,
            payload_kind,
            status,
            "2026-01-01T00:00:00Z",
            f"decision-request-{decision_id}",
        ),
    )


def insert_approval(
    connection,
    record_id,
    *,
    approval_id="approval-1",
    decision_id="decision-1",
    snapshot_id="snapshot-1",
    revision_id="revision-1",
    schema_version="2.0",
    payload_sha256_value=None,
):
    connection.execute(
        """
        INSERT INTO v2_approved_snapshots (
            approved_snapshot_id, review_snapshot_id, decision_id, record_id,
            revision_id, schema_version, payload_sha256, canonicalization_version,
            payload_kind, decision_status, approved_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'final', 'approved', ?)
        """,
        (
            approval_id,
            snapshot_id,
            decision_id,
            record_id,
            revision_id,
            schema_version,
            payload_sha256_value or reviewed_digest(connection, record_id),
            CANONICALIZATION_VERSION,
            "2026-01-01T00:00:00Z",
        ),
    )


def insert_promotion(connection, dataset_id="dataset-1", promotion_id="promotion-1"):
    connection.execute(
        """
        INSERT INTO v2_promotions (
            promotion_id, dataset_id, idempotency_key, request_sha256, committed_at
        ) VALUES (?, ?, ?, ?, ?)
        """,
        (
            promotion_id,
            dataset_id,
            f"promotion-request-{promotion_id}",
            "c" * 64,
            "2026-01-01T00:00:00Z",
        ),
    )


def insert_promotion_item(
    connection,
    *,
    promotion_id="promotion-1",
    dataset_id="dataset-1",
    approval_id="approval-1",
    record_id="v2r_00000000-0000-4000-8000-000000000001_1",
    split="train",
):
    connection.execute(
        """
        INSERT INTO v2_promotion_items (
            promotion_id, dataset_id, approved_snapshot_id, record_id,
            payload_sha256, split
        ) VALUES (?, ?, ?, ?, ?, ?)
        """,
        (promotion_id, dataset_id, approval_id, record_id, reviewed_digest(connection, record_id), split),
    )


def insert_membership(
    connection,
    *,
    dataset_id="dataset-1",
    approval_id="approval-1",
    record_id="v2r_00000000-0000-4000-8000-000000000001_1",
    split="train",
    promotion_id="promotion-1",
    original_hash=hashlib.sha256(b"x").hexdigest(),
    normalized_hash=hashlib.sha256(b"x").hexdigest(),
):
    connection.execute(
        """
        INSERT INTO v2_dataset_memberships (
            dataset_id, record_id, approved_snapshot_id, payload_sha256, split,
            normalization_version, original_text_sha256, normalized_text_sha256,
            introduced_by_promotion_id
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            dataset_id,
            record_id,
            approval_id,
            reviewed_digest(connection, record_id),
            split,
            "scnlu-norm-v2;ucd=16.0.0;whitespace=ws-set-v1",
            original_hash,
            normalized_hash,
            promotion_id,
        ),
    )


def insert_approved_chain(connection, *, store_kind="production", split="train"):
    insert_catalog(connection, store_kind=store_kind)
    record_id = insert_record(connection)
    insert_revision(connection, record_id)
    insert_review_snapshot(connection, record_id)
    insert_decision(connection, record_id)
    insert_approval(connection, record_id)
    insert_promotion(connection)
    insert_promotion_item(connection, record_id=record_id, split=split)
    return record_id


def draft_payload(*, explicit_null_owner=True):
    text = "x"
    slot = {
        "slot_id": "slot-1",
        "name": "major",
        "value": "x",
        "start": 0,
        "end": 1,
    }
    unresolved = []
    if explicit_null_owner:
        slot["segment_id"] = None
    else:
        unresolved = [{
            "field_path": "slots[0].segment_id",
            "reason": "Semantic ownership has not been resolved.",
        }]
    return {
        "schema_version": "2.0",
        "id": "draft-1",
        "text": text,
        "normalization_version": "scnlu-norm-v2;ucd=16.0.0;whitespace=ws-set-v1",
        "normalized_text": text,
        "emotion": ["neutral"],
        "dialect": "not_applicable",
        "language": "english",
        "script_style": "latin_script",
        "orthography": "standard_english",
        "segments": [{
            "segment_id": "segment-1",
            "start": 0,
            "end": 1,
            "intent": "no_task",
            "dialogue_act": "statement",
        }],
        "slots": [slot],
        "comparisons": [],
        "split": "train",
        "unresolved_items": unresolved,
    }


def final_payload():
    text = "x"
    return {
        "schema_version": "2.0",
        "id": "v2r_00000000-0000-4000-8000-000000000001_1",
        "text": text,
        "normalization_version": "scnlu-norm-v2;ucd=16.0.0;whitespace=ws-set-v1",
        "normalized_text": text,
        "emotion": ["neutral"],
        "dialect": "not_applicable",
        "language": "english",
        "script_style": "latin_script",
        "orthography": "standard_english",
        "segments": [{
            "segment_id": "segment-1",
            "start": 0,
            "end": 1,
            "intent": "no_task",
            "dialogue_act": "statement",
        }],
        "slots": [],
        "comparisons": [],
        "split": "train",
    }


class V2StoreTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.database_path = self.root / "v2-production.sqlite3"
        initialize_v2_store(self.database_path, "production")

    def tearDown(self):
        self.temporary_directory.cleanup()

    def connect(self, store_kind="production"):
        return connect_v2_store(self.database_path, store_kind)

    def test_initialization_reopening_and_connection_configuration(self):
        connection = self.connect()
        self.assertEqual(connection.execute("PRAGMA foreign_keys").fetchone()[0], 1)
        self.assertEqual(connection.execute("PRAGMA recursive_triggers").fetchone()[0], 1)
        self.assertEqual(connection.execute("PRAGMA synchronous").fetchone()[0], 2)
        self.assertEqual(connection.execute("PRAGMA busy_timeout").fetchone()[0], 30000)
        self.assertEqual(connection.execute("PRAGMA user_version").fetchone()[0], SCHEMA_VERSION)
        connection.close()

    def test_older_version_is_rejected_without_rewriting_the_database(self):
        db = sqlite3.connect(self.database_path)
        try:
            db.execute("PRAGMA user_version=2")
            db.commit()
        finally:
            db.close()
        before = self.database_path.read_bytes()
        with self.assertRaisesRegex(V2StoreError, "Unsupported V2 store schema version 2"):
            connect_v2_store(self.database_path, "production")
        with self.assertRaisesRegex(V2StoreError, "differently versioned"):
            initialize_v2_store(self.database_path, "production")
        self.assertEqual(self.database_path.read_bytes(), before)

    def test_version_two_database_with_distinct_schema_is_unchanged(self):
        path = self.root / "version-two-synthetic.sqlite3"
        connection = sqlite3.connect(path)
        try:
            connection.execute(
                f"PRAGMA application_id={v2_store._APPLICATION_IDS['production']}"
            )
            connection.execute("PRAGMA user_version=2")
            connection.execute("CREATE TABLE old_sentinel (value TEXT NOT NULL)")
            connection.execute("INSERT INTO old_sentinel VALUES ('preserve me')")
            connection.commit()
        finally:
            connection.close()
        before = path.read_bytes()
        with self.assertRaisesRegex(V2StoreError, "Unsupported V2 store schema version 2"):
            connect_v2_store(path, "production")
        with self.assertRaisesRegex(V2StoreError, "differently versioned"):
            initialize_v2_store(path, "production")
        self.assertEqual(path.read_bytes(), before)
        connection = sqlite3.connect(path)
        try:
            self.assertEqual(connection.execute("PRAGMA user_version").fetchone()[0], 2)
            self.assertEqual(
                connection.execute("SELECT value FROM old_sentinel").fetchall(),
                [("preserve me",)],
            )
        finally:
            connection.close()

    def test_integer_contracts_reject_fractional_and_non_integer_values(self):
        connection = self.connect()
        integer_columns = (
            ("v2_dataset_catalog", "release_no"),
            ("v2_records", "run_sequence"),
            ("v2_records", "next_segment_sequence"),
            ("v2_records", "next_slot_sequence"),
            ("v2_records", "next_comparison_sequence"),
            ("v2_records", "next_participant_sequence"),
            ("v2_draft_revisions", "revision_no"),
            ("v2_review_snapshots", "review_cycle_no"),
        )
        record_id = insert_record(connection)
        insert_revision(connection, record_id)
        insert_review_snapshot(connection, record_id)

        for table, column in integer_columns:
            with self.subTest(table=table, column=column, value=1.5):
                if table == "v2_records" and column == "run_sequence":
                    run_uuid = "00000000-0000-4000-8000-000000000002"
                    sql = (
                        "INSERT INTO v2_records (record_id, run_uuid, run_sequence, "
                        "creation_idempotency_key, created_at) VALUES (?, ?, ?, ?, ?)"
                    )
                    values = (f"v2r_{run_uuid}_1.5", run_uuid, 1.5, "bad-frac", "now")
                elif table == "v2_dataset_catalog":
                    sql = (
                        "INSERT INTO v2_dataset_catalog (dataset_id, dataset_name, "
                        "release_no, store_kind, schema_version, normalization_version, "
                        "release_state, provenance_json, provenance_sha256, created_at) "
                        "VALUES ('bad-frac', 'frac', ?, 'production', '2.0', 'norm', "
                        "'building', '{}', ?, 'now')"
                    )
                    values = (1.5, "0" * 64)
                elif table == "v2_records":
                    sql = f"UPDATE {table} SET {column}=? WHERE record_id=?"
                    values = (1.5, record_id)
                elif table == "v2_draft_revisions":
                    sql = f"UPDATE {table} SET {column}=? WHERE revision_id='revision-1'"
                    values = (1.5,)
                else:
                    sql = f"UPDATE {table} SET {column}=? WHERE review_snapshot_id='snapshot-1'"
                    values = (1.5,)
                with self.assertRaises(sqlite3.IntegrityError):
                    connection.execute(sql, values)

            with self.subTest(table=table, column=column, value="not-an-int"):
                if table == "v2_records" and column == "run_sequence":
                    run_uuid = "00000000-0000-4000-8000-000000000003"
                    sql = (
                        "INSERT INTO v2_records (record_id, run_uuid, run_sequence, "
                        "creation_idempotency_key, created_at) VALUES (?, ?, ?, ?, ?)"
                    )
                    values = (f"v2r_{run_uuid}_bad", run_uuid, "bad", "bad-text", "now")
                elif table == "v2_dataset_catalog":
                    sql = (
                        "INSERT INTO v2_dataset_catalog (dataset_id, dataset_name, "
                        "release_no, store_kind, schema_version, normalization_version, "
                        "release_state, provenance_json, provenance_sha256, created_at) "
                        "VALUES ('bad-text', 'text', ?, 'production', '2.0', 'norm', "
                        "'building', '{}', ?, 'now')"
                    )
                    values = ("not-an-int", "0" * 64)
                elif table == "v2_records":
                    sql = f"UPDATE {table} SET {column}=? WHERE record_id=?"
                    values = ("not-an-int", record_id)
                elif table == "v2_draft_revisions":
                    sql = f"UPDATE {table} SET {column}=? WHERE revision_id='revision-1'"
                    values = ("not-an-int",)
                else:
                    sql = f"UPDATE {table} SET {column}=? WHERE review_snapshot_id='snapshot-1'"
                    values = ("not-an-int",)
                with self.assertRaises(sqlite3.IntegrityError):
                    connection.execute(sql, values)
        connection.close()

        initialize_v2_store(self.database_path, "production")
        reopened = self.connect()
        self.assertEqual(reopened.execute("PRAGMA application_id").fetchone()[0], 0x56325052)
        reopened.close()

    def test_all_nine_tables_and_required_indexes_exist(self):
        connection = self.connect()
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            )
        }
        indexes = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='index'"
            )
        }
        self.assertEqual(tables, _TABLES)
        self.assertTrue(_INDEXES.issubset(indexes))
        connection.close()

    def test_foreign_keys_are_enabled_and_enforced(self):
        connection = self.connect()
        with self.assertRaises(sqlite3.IntegrityError):
            insert_revision(connection, "missing-record")
        connection.close()

    def test_record_identity_format_and_child_counters_are_preserved(self):
        connection = self.connect()
        record_id = insert_record(connection)
        self.assertEqual(record_id, "v2r_00000000-0000-4000-8000-000000000001_1")
        connection.execute(
            "UPDATE v2_records SET next_slot_sequence=next_slot_sequence+1 "
            "WHERE record_id=?",
            (record_id,),
        )
        self.assertEqual(
            connection.execute(
                "SELECT next_slot_sequence FROM v2_records WHERE record_id=?",
                (record_id,),
            ).fetchone()[0],
            2,
        )
        with self.assertRaises(sqlite3.IntegrityError):
            connection.execute(
                "UPDATE v2_records SET next_slot_sequence=1 WHERE record_id=?",
                (record_id,),
            )
        with self.assertRaises(sqlite3.IntegrityError):
            connection.execute("DELETE FROM v2_records WHERE record_id=?", (record_id,))
        connection.close()

    def test_composite_foreign_keys_bind_review_decisions_to_exact_snapshot(self):
        connection = self.connect()
        record_id = insert_record(connection)
        insert_revision(connection, record_id)

        for index, mismatch in enumerate((
            {"revision_id": "another-revision"},
            {"schema_version": "2.1"},
        )):
            values = {"snapshot_id": f"bad-snapshot-{index}", **mismatch}
            with self.subTest(snapshot_mismatch=mismatch), self.assertRaises(sqlite3.IntegrityError):
                insert_review_snapshot(connection, record_id, **values)

        insert_review_snapshot(connection, record_id)

        mismatches = (
            {"revision_id": "another-revision"},
            {"payload_sha256_value": "c" * 64},
            {"schema_version": "2.1"},
            {"payload_kind": "draft"},
        )
        for index, mismatch in enumerate(mismatches):
            values = {
                "decision_id": f"bad-decision-{index}",
                **mismatch,
            }
            with self.subTest(mismatch=mismatch), self.assertRaises(sqlite3.IntegrityError):
                insert_decision(connection, record_id, **values)

        insert_decision(connection, record_id)
        approval_mismatches = (
            {"revision_id": "another-revision"},
            {"payload_sha256_value": "c" * 64},
            {"schema_version": "2.1"},
        )
        for index, mismatch in enumerate(approval_mismatches):
            values = {
                "approval_id": f"bad-approval-{index}",
                **mismatch,
            }
            with self.subTest(approval_mismatch=mismatch), self.assertRaises(sqlite3.IntegrityError):
                insert_approval(connection, record_id, **values)

        insert_review_snapshot(
            connection,
            record_id,
            snapshot_id="snapshot-2",
            cycle_no=2,
        )
        insert_decision(
            connection,
            record_id,
            decision_id="decision-2",
            snapshot_id="snapshot-2",
        )
        with self.assertRaises(sqlite3.IntegrityError):
            insert_approval(
                connection,
                record_id,
                approval_id="bad-decision-reference",
                decision_id="decision-2",
            )
        connection.close()

    def test_immutable_revision_review_decision_and_approval_rows(self):
        connection = self.connect()
        insert_catalog(connection)
        record_id = insert_record(connection)
        insert_revision(connection, record_id)
        insert_review_snapshot(connection, record_id)
        insert_decision(connection, record_id)
        insert_approval(connection, record_id)
        insert_promotion(connection)
        insert_promotion_item(connection, record_id=record_id)

        rows = (
            ("v2_draft_revisions", "revision_id", "revision-1", "created_at"),
            ("v2_review_snapshots", "review_snapshot_id", "snapshot-1", "created_at"),
            ("v2_review_decisions", "decision_id", "decision-1", "created_at"),
            ("v2_approved_snapshots", "approved_snapshot_id", "approval-1", "approved_at"),
            ("v2_promotions", "promotion_id", "promotion-1", "committed_at"),
            ("v2_promotion_items", "promotion_id", "promotion-1", "split"),
        )
        for table, key, value, timestamp_column in rows:
            with self.subTest(table=table, action="update"), self.assertRaises(sqlite3.IntegrityError):
                connection.execute(
                    f"UPDATE {table} SET {timestamp_column} = 'changed' WHERE {key} = ?",
                    (value,),
                )
            with self.subTest(table=table, action="delete"), self.assertRaises(sqlite3.IntegrityError):
                connection.execute(f"DELETE FROM {table} WHERE {key} = ?", (value,))
        connection.close()

    def test_sealed_release_rejects_membership_changes(self):
        connection = self.connect()
        record_id = insert_approved_chain(connection)
        insert_membership(connection, record_id=record_id)
        connection.execute(
            "UPDATE v2_dataset_catalog SET release_state='sealed' WHERE dataset_id='dataset-1'"
        )

        with self.assertRaises(sqlite3.IntegrityError):
            insert_membership(connection, record_id=record_id)
        with self.assertRaises(sqlite3.IntegrityError):
            connection.execute(
                "UPDATE v2_dataset_memberships SET split='validation' "
                "WHERE dataset_id='dataset-1' AND record_id=?",
                (record_id,),
            )
        with self.assertRaises(sqlite3.IntegrityError):
            connection.execute(
                "DELETE FROM v2_dataset_memberships WHERE dataset_id='dataset-1' AND record_id=?",
                (record_id,),
            )
        with self.assertRaises(sqlite3.IntegrityError):
            connection.execute(
                "UPDATE v2_dataset_catalog SET release_no=2 WHERE dataset_id='dataset-1'"
            )
        connection.close()

    def test_replace_cannot_bypass_record_history_catalog_or_membership_triggers(self):
        connection = self.connect()
        record_id = insert_record(connection)
        connection.execute(
            "UPDATE v2_records SET next_slot_sequence=2 WHERE record_id=?",
            (record_id,),
        )
        before_record = tuple(
            connection.execute(
                "SELECT * FROM v2_records WHERE record_id=?", (record_id,)
            ).fetchone()
        )
        with self.assertRaises(sqlite3.IntegrityError):
            connection.execute(
                "INSERT OR REPLACE INTO v2_records (record_id, run_uuid, run_sequence, "
                "creation_idempotency_key, created_at) VALUES (?, ?, 1, ?, 'changed')",
                (record_id, "00000000-0000-4000-8000-000000000001", "replaced-record"),
            )
        self.assertEqual(
            tuple(connection.execute(
                "SELECT * FROM v2_records WHERE record_id=?", (record_id,)
            ).fetchone()),
            before_record,
        )

        insert_revision(connection, record_id)
        insert_review_snapshot(connection, record_id)
        insert_decision(connection, record_id)
        insert_approval(connection, record_id)
        replace_statements = (
            (
                "INSERT OR REPLACE INTO v2_draft_revisions "
                "(revision_id, record_id, revision_no, schema_version, payload_json, "
                "payload_sha256, canonicalization_version, created_by, created_at, idempotency_key) "
                "VALUES ('revision-1', ?, 1, '2.0', '{}', ?, ?, 'replacement', 'changed', 'replace-r')",
                (record_id, "f" * 64, CANONICALIZATION_VERSION),
                "SELECT * FROM v2_draft_revisions WHERE revision_id='revision-1'",
            ),
            (
                "INSERT OR REPLACE INTO v2_review_snapshots "
                "(review_snapshot_id, record_id, revision_id, review_cycle_no, payload_kind, "
                "schema_version, payload_json, payload_sha256, canonicalization_version, "
                "review_policy_version, created_at) VALUES ('snapshot-1', ?, 'revision-1', 1, "
                "'final', '2.0', '{}', ?, ?, 'replacement-policy', 'changed')",
                (record_id, "f" * 64, CANONICALIZATION_VERSION),
                "SELECT * FROM v2_review_snapshots WHERE review_snapshot_id='snapshot-1'",
            ),
            (
                "INSERT OR REPLACE INTO v2_review_decisions "
                "(decision_id, review_snapshot_id, record_id, revision_id, schema_version, "
                "payload_sha256, canonicalization_version, payload_kind, reviewer, decision_status, "
                "checks_json, created_at, idempotency_key) VALUES ('decision-1', 'snapshot-1', ?, "
                "'revision-1', '2.0', ?, ?, 'final', 'Reviewer A', 'approved', '[]', 'changed', 'replace-d')",
                (record_id, reviewed_digest(connection, record_id), CANONICALIZATION_VERSION),
                "SELECT * FROM v2_review_decisions WHERE decision_id='decision-1'",
            ),
            (
                "INSERT OR REPLACE INTO v2_approved_snapshots "
                "(approved_snapshot_id, review_snapshot_id, decision_id, record_id, revision_id, "
                "schema_version, payload_sha256, canonicalization_version, payload_kind, "
                "decision_status, approved_at) VALUES ('approval-1', 'snapshot-1', 'decision-1', ?, "
                "'revision-1', '2.0', ?, ?, 'final', 'approved', 'changed')",
                (record_id, reviewed_digest(connection, record_id), CANONICALIZATION_VERSION),
                "SELECT * FROM v2_approved_snapshots WHERE approved_snapshot_id='approval-1'",
            ),
        )
        for statement, parameters, query in replace_statements:
            original_row = tuple(connection.execute(query).fetchone())
            with self.subTest(statement=statement.split()[3]), self.assertRaises(sqlite3.IntegrityError):
                connection.execute(statement, parameters)
            self.assertEqual(tuple(connection.execute(query).fetchone()), original_row)

        insert_catalog(connection)
        connection.execute(
            "UPDATE v2_dataset_catalog SET release_state='sealed' WHERE dataset_id='dataset-1'"
        )
        catalog_before = tuple(connection.execute(
            "SELECT * FROM v2_dataset_catalog WHERE dataset_id='dataset-1'"
        ).fetchone())
        with self.assertRaises(sqlite3.IntegrityError):
            connection.execute(
                "INSERT OR REPLACE INTO v2_dataset_catalog "
                "(dataset_id, dataset_name, release_no, store_kind, schema_version, "
                "normalization_version, release_state, provenance_json, provenance_sha256, created_at) "
                "VALUES ('dataset-1', 'changed-name', 1, 'production', '2.0', 'norm', "
                "'building', '{}', ?, 'changed')",
                ("0" * 64,),
            )
        catalog_after = tuple(connection.execute(
            "SELECT * FROM v2_dataset_catalog WHERE dataset_id='dataset-1'"
        ).fetchone())
        self.assertEqual(catalog_after, catalog_before)
        connection.close()

    def test_replace_cannot_change_membership_in_building_release(self):
        connection = self.connect()
        record_id = insert_approved_chain(connection)
        insert_membership(connection, record_id=record_id)
        before = tuple(
            connection.execute(
                "SELECT * FROM v2_dataset_memberships WHERE dataset_id='dataset-1'"
            ).fetchone()
        )
        with self.assertRaises(sqlite3.IntegrityError):
            connection.execute(
                "INSERT OR REPLACE INTO v2_dataset_memberships "
                "(dataset_id, record_id, approved_snapshot_id, payload_sha256, split, "
                "normalization_version, original_text_sha256, normalized_text_sha256, "
                "introduced_by_promotion_id) VALUES ('dataset-1', ?, 'approval-1', ?, "
                "'validation', 'scnlu-norm-v2;ucd=16.0.0;whitespace=ws-set-v1', ?, ?, 'promotion-1')",
                (record_id, reviewed_digest(connection, record_id), "f" * 64, "e" * 64),
            )
        self.assertEqual(
            tuple(connection.execute(
                "SELECT * FROM v2_dataset_memberships WHERE dataset_id='dataset-1'"
            ).fetchone()),
            before,
        )
        connection.close()

    def test_production_store_rejects_test_split(self):
        connection = self.connect()
        record_id = insert_approved_chain(connection)
        with self.assertRaises(sqlite3.IntegrityError):
            insert_promotion_item(connection, record_id=record_id, split="test")
        with self.assertRaises(sqlite3.IntegrityError):
            insert_membership(connection, record_id=record_id, split="test")
        connection.close()

    def test_promotion_and_inherited_membership_must_match_record_split(self):
        connection = self.connect()
        record_id = insert_approved_chain(connection)
        with self.assertRaises(sqlite3.IntegrityError):
            insert_promotion_item(connection, record_id=record_id, split="validation")
        with self.assertRaises(sqlite3.IntegrityError):
            insert_membership(connection, record_id=record_id, split="validation")
        insert_membership(connection, record_id=record_id)
        connection.execute(
            "UPDATE v2_dataset_catalog SET release_state='sealed' WHERE dataset_id='dataset-1'"
        )
        connection.execute(
            "INSERT INTO v2_dataset_catalog "
            "(dataset_id, dataset_name, release_no, store_kind, schema_version, "
            "normalization_version, parent_dataset_id, release_state, provenance_json, "
            "provenance_sha256, created_at) "
            "SELECT 'dataset-2', dataset_name, 2, store_kind, schema_version, "
            "normalization_version, dataset_id, 'building', provenance_json, "
            "provenance_sha256, created_at FROM v2_dataset_catalog WHERE dataset_id='dataset-1'"
        )
        with self.assertRaises(sqlite3.IntegrityError):
            insert_membership(connection, dataset_id="dataset-2", record_id=record_id, split="validation")
        insert_membership(connection, dataset_id="dataset-2", record_id=record_id)
        connection.close()

    def test_approval_rejects_inconsistent_normalization_in_reviewed_bytes(self):
        for field in ("normalization_version", "normalized_text"):
            with self.subTest(field=field):
                path = self.root / f"{field}.sqlite3"
                initialize_v2_store(path, "production")
                connection = connect_v2_store(path, "production")
                record_id = insert_record(connection)
                insert_revision(connection, record_id)
                payload = final_payload()
                payload["id"] = record_id
                payload[field] = "incorrect"
                raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                digest = hashlib.sha256(raw.encode()).hexdigest()
                insert_review_snapshot(connection, record_id, payload_json=raw, payload_sha256_value=digest)
                insert_decision(connection, record_id, payload_sha256_value=digest)
                with self.assertRaises(sqlite3.IntegrityError):
                    insert_approval(connection, record_id, payload_sha256_value=digest)
                connection.close()

    def test_synthetic_test_store_rejects_train_and_validation_splits(self):
        synthetic_path = self.root / "v2-synthetic-test.sqlite3"
        initialize_v2_store(synthetic_path, "synthetic_test")
        connection = connect_v2_store(synthetic_path, "synthetic_test")
        record_id = insert_approved_chain(connection, store_kind="synthetic_test", split="test")
        for split in ("train", "validation"):
            with self.subTest(split=split), self.assertRaises(sqlite3.IntegrityError):
                insert_promotion_item(connection, record_id=record_id, split=split)
            with self.subTest(membership_split=split), self.assertRaises(sqlite3.IntegrityError):
                insert_membership(connection, record_id=record_id, split=split)
        connection.close()

    def test_store_kind_marker_prevents_opening_one_file_as_both_stores(self):
        synthetic_path = self.root / "v2-synthetic-test.sqlite3"
        initialize_v2_store(synthetic_path, "synthetic_test")
        with self.assertRaises(StoreKindMismatchError):
            connect_v2_store(synthetic_path, "production")
        with self.assertRaises(StoreKindMismatchError):
            initialize_v2_store(synthetic_path, "production")

    def test_transaction_rolls_back_all_changes_on_failure(self):
        connection = self.connect()
        with self.assertRaisesRegex(RuntimeError, "force rollback"):
            with transaction(connection):
                insert_catalog(connection)
                raise RuntimeError("force rollback")
        count = connection.execute(
            "SELECT COUNT(*) FROM v2_dataset_catalog"
        ).fetchone()[0]
        self.assertEqual(count, 0)
        connection.close()

    def test_nested_transaction_is_rejected_and_propagation_rolls_back_outer(self):
        connection = self.connect()
        with self.assertRaises(V2StoreError):
            with transaction(connection):
                insert_catalog(connection)
                with transaction(connection):
                    self.fail("nested transaction body must not run")
        self.assertEqual(
            connection.execute("SELECT COUNT(*) FROM v2_dataset_catalog").fetchone()[0],
            0,
        )
        connection.close()

    def test_connection_configuration_failures_close_opened_connections(self):
        opened_connections = []

        def fail_configuration(connection, *args, **kwargs):
            opened_connections.append(connection)
            raise RuntimeError("configuration failed")

        with patch.object(v2_store, "_configure_connection", side_effect=fail_configuration):
            with self.assertRaisesRegex(RuntimeError, "configuration failed"):
                initialize_v2_store(self.root / "init-failure.sqlite3", "production")
            with self.assertRaisesRegex(RuntimeError, "configuration failed"):
                connect_v2_store(self.database_path, "production")

        self.assertEqual(len(opened_connections), 2)
        for connection in opened_connections:
            with self.assertRaises(sqlite3.ProgrammingError):
                connection.execute("SELECT 1")

    def test_canonical_json_is_deterministic_across_mapping_order(self):
        payload = final_payload()
        first = DatasetRecordV2.model_validate(payload)
        second = DatasetRecordV2.model_validate(dict(reversed(list(payload.items()))))
        self.assertEqual(
            canonical_json_bytes(first, payload_kind="final"),
            canonical_json_bytes(second, payload_kind="final"),
        )

    def test_canonical_json_encodes_non_ascii_text_as_utf8(self):
        payload = final_payload()
        payload["text"] = payload["normalized_text"] = "مرحبا 😀"
        payload["segments"][0]["end"] = len(payload["text"])
        record = DatasetRecordV2.model_validate(payload)
        encoded = canonical_json_bytes(record, payload_kind="final")
        self.assertIn("مرحبا 😀".encode("utf-8"), encoded)
        self.assertNotIn(b"\\u", encoded)

    def test_reopen_rejects_required_schema_object_with_same_name_but_wrong_ddl(self):
        connection = self.connect()
        connection.close()
        raw = sqlite3.connect(str(self.database_path), isolation_level=None)
        raw.execute("DROP TRIGGER trg_v2_membership_valid_insert")
        raw.execute(
            "CREATE TRIGGER trg_v2_membership_valid_insert "
            "BEFORE INSERT ON v2_dataset_memberships BEGIN SELECT 1; END"
        )
        raw.close()

        with self.assertRaisesRegex(V2StoreError, "mismatched trigger"):
            connect_v2_store(self.database_path, "production")

    def test_reopen_rejects_required_index_with_same_name_but_wrong_ddl(self):
        connection = self.connect()
        connection.close()
        raw = sqlite3.connect(str(self.database_path), isolation_level=None)
        raw.execute("DROP INDEX idx_v2_memberships_split")
        raw.execute(
            "CREATE INDEX idx_v2_memberships_split ON v2_dataset_memberships(record_id)"
        )
        raw.close()

        with self.assertRaisesRegex(V2StoreError, "mismatched index"):
            connect_v2_store(self.database_path, "production")

    def test_draft_serialization_preserves_omitted_and_explicit_null(self):
        explicit = DatasetRecordDraftV2.model_validate(draft_payload(explicit_null_owner=True))
        missing = DatasetRecordDraftV2.model_validate(draft_payload(explicit_null_owner=False))

        explicit_json = json.loads(canonical_draft_json(explicit))
        missing_json = json.loads(canonical_draft_json(missing))
        self.assertIn("segment_id", explicit_json["slots"][0])
        self.assertIsNone(explicit_json["slots"][0]["segment_id"])
        self.assertNotIn("segment_id", missing_json["slots"][0])
        self.assertNotEqual(draft_payload_sha256(explicit), draft_payload_sha256(missing))

    def test_final_serialization_includes_required_fields(self):
        record = DatasetRecordV2.model_validate(final_payload())
        decoded = json.loads(canonical_final_json(record))
        self.assertEqual(set(decoded), set(final_payload()))
        self.assertEqual(decoded["schema_version"], "2.0")
        self.assertEqual(len(final_payload_sha256(record)), 64)

    def test_final_serialization_and_hash_revalidate_mutated_models(self):
        record = DatasetRecordV2.model_validate(final_payload())
        for changed in (
            record.model_copy(update={"normalized_text": "wrong"}),
            record.model_copy(update={"normalization_version": "wrong"}),
        ):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                canonical_final_json(changed)
            with self.assertRaises(ValueError):
                final_payload_sha256(changed)

    def test_generic_model_cannot_bypass_final_record_validation(self):
        class GenericPayload(BaseModel):
            model_config = ConfigDict(extra="allow")

        payload = final_payload()
        payload["normalized_text"] = "incorrect"
        model = GenericPayload.model_validate(payload)
        with self.assertRaises(TypeError):
            canonical_json_bytes(model, payload_kind="final")
        with self.assertRaises(TypeError):
            payload_sha256(model, payload_kind="final")

    def test_non_finite_numbers_are_rejected(self):
        class NumericPayload(BaseModel):
            value: float

        model = NumericPayload(value=math.nan)
        with self.assertRaises(ValueError):
            canonical_json_bytes(model, payload_kind="draft")

    def test_hash_changes_when_payload_or_schema_version_changes(self):
        class VersionedPayload(BaseModel):
            schema_version: str
            value: str

        original = DatasetRecordV2.model_validate(final_payload())
        changed_content = original.model_copy(update={"id": "different"})
        changed_version = VersionedPayload(schema_version="2.1", value="same")
        original_hash = payload_sha256(original, payload_kind="final")
        self.assertNotEqual(original_hash, payload_sha256(changed_content, payload_kind="final"))
        with self.assertRaises(TypeError):
            payload_sha256(changed_version, payload_kind="final")


if __name__ == "__main__":
    unittest.main()
