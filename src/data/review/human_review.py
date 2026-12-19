"""Review draft batches and safely promote explicit human approvals."""

import argparse
import json
import os
import sqlite3
import tempfile
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from src.data.generation.quality import validate_generated_batch
from src.data.normalization import normalize_text
from src.data.prepare_batch import create_record
from src.data.review.risk_review import ROOT, _check_splits, _digest, _read_jsonl
from src.data.validate_dataset import DatasetRecord
from src.data.validate_drafts import DraftRecord
from src.models.arabert_data import load_approved


PLAN_NAME = "risk_based_20261219"
DECISIONS = {"approved", "rejected", "needs_revision"}
CORRECTION_FIELDS = {"intent", "language", "slots", "comparison_type"}
CHECKS = ("intent", "slots", "entity_boundaries", "language", "naturalness")


def _now():
    return datetime.now(timezone.utc).isoformat()


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _paths(root):
    root = Path(root).resolve()
    paths = {
        "root": root,
        "drafts": root / "data" / "drafts" / "generated_drafts.jsonl",
        "dataset": root / "data" / "raw" / "dataset.jsonl",
        "plan": root / "data" / "review" / PLAN_NAME / "plan.jsonl",
        "manifest": root / "data" / "review" / PLAN_NAME / "manifest.json",
        "template": root / "data" / "review" / PLAN_NAME / "human_reviews.jsonl",
        "ledger": root / "data" / "review" / "human_review_ledger.sqlite3",
    }
    if any(path.resolve() != path for key, path in paths.items() if key != "root"):
        raise ValueError("Review input and output paths must not resolve through symlinks")
    return paths


def _load_plan(paths):
    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    draft_bytes, drafts = _read_jsonl(paths["drafts"])
    _check_splits(drafts, "drafts")
    if _digest(draft_bytes) != manifest["source_sha256"]["data/drafts/generated_drafts.jsonl"]:
        raise ValueError("Drafts changed since the review plan was created")
    _, plan_rows = _read_jsonl(paths["plan"])
    _, template_rows = _read_jsonl(paths["template"])
    drafts_by_line = {line: (raw, record) for line, raw, record in drafts}
    plan = {}
    for _, _, item in plan_rows:
        line = item.get("source_line")
        review_id = item.get("review_id")
        if (not isinstance(line, int) or line not in drafts_by_line
                or review_id != f"draft_line_{line}" or review_id in plan
                or not isinstance(item.get("batch"), int) or item["batch"] < 1):
            raise ValueError("Invalid or duplicate review plan item")
        raw, record = drafts_by_line[line]
        if item.get("source_sha256") != _digest(raw.encode("utf-8")) or item.get("record") != record:
            raise ValueError(f"Review plan no longer matches draft: {review_id}")
        plan[review_id] = item
    if len(plan) != len(drafts) or len(plan) != manifest["draft_count"]:
        raise ValueError("Review plan does not cover the original drafts")
    template = {}
    for _, _, item in template_rows:
        review_id = item.get("review_id")
        if review_id in template or review_id not in plan:
            raise ValueError("Review template contains unexpected or duplicate records")
        if item.get("source_sha256") != plan[review_id]["source_sha256"]:
            raise ValueError(f"Review template does not match plan: {review_id}")
        fields = (
            "reviewer", "intent_correct", "slots_correct", "entity_boundaries_correct",
            "language_correct", "naturalness_ok", "corrected_intent", "corrected_slots",
            "rejection_reason",
        )
        if (item.get("status") != "pending" or item.get("notes")
                or any(item.get(field) is not None for field in fields)):
            raise ValueError("Review template contains human input; reconcile it before using the CLI")
        template[review_id] = item
    if set(template) != set(plan):
        raise ValueError("Review template does not cover the plan")
    return plan


def _connect(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys=ON")
    connection.execute("PRAGMA synchronous=FULL")
    connection.executescript("""
        CREATE TABLE IF NOT EXISTS decisions (
            id INTEGER PRIMARY KEY,
            review_id TEXT NOT NULL,
            reviewer TEXT NOT NULL,
            reviewed_at TEXT NOT NULL,
            status TEXT NOT NULL,
            reason TEXT NOT NULL,
            source_sha256 TEXT NOT NULL,
            original_json TEXT NOT NULL,
            corrections_json TEXT NOT NULL,
            corrected_json TEXT,
            final_record_json TEXT,
            checks_json TEXT NOT NULL,
            validation_json TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS promotions (
            id TEXT PRIMARY KEY,
            state TEXT NOT NULL,
            created_at TEXT NOT NULL,
            committed_at TEXT,
            before_sha256 TEXT NOT NULL,
            before_bytes BLOB NOT NULL,
            after_sha256 TEXT NOT NULL,
            append_json TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS promotion_items (
            promotion_id TEXT NOT NULL REFERENCES promotions(id),
            review_id TEXT NOT NULL UNIQUE,
            decision_id INTEGER NOT NULL REFERENCES decisions(id),
            PRIMARY KEY (promotion_id, review_id)
        );
    """)
    return connection


def _pending(connection):
    return connection.execute(
        "SELECT * FROM promotions WHERE state = 'prepared' ORDER BY created_at"
    ).fetchall()


def _assert_no_pending(connection):
    if _pending(connection):
        raise RuntimeError("An interrupted promotion needs recovery; run the recover command")


def _latest(connection):
    return {
        row["review_id"]: dict(row)
        for row in connection.execute("""
            SELECT d.* FROM decisions d
            JOIN (SELECT review_id, MAX(id) AS id FROM decisions GROUP BY review_id) latest
            ON latest.id = d.id
        """)
    }


def _validate_candidate(original, corrections, record_id):
    if not isinstance(corrections, dict) or set(corrections) - CORRECTION_FIELDS:
        raise ValueError("Corrections may contain only intent, language, slots and comparison_type")
    corrected = {**original, **json.loads(_json(corrections))}
    if corrected.get("split") not in {"train", "validation"}:
        raise ValueError("Only train/validation records may be reviewed")
    slots = corrected.get("slots")
    if not isinstance(slots, list):
        raise ValueError("Slots must be a list")
    explicit = []
    draft_slots = []
    for slot in slots:
        if not isinstance(slot, dict) or set(slot) not in (
            {"name", "value"}, {"name", "value", "start", "end"},
        ):
            raise ValueError("Slots require name/value and optionally both normalized offsets")
        explicit.append("start" in slot)
        if "start" in slot and (type(slot["start"]) is not int or type(slot["end"]) is not int):
            raise ValueError("Normalized slot offsets must be integers")
        draft_slots.append({"name": slot["name"], "value": slot["value"]})
    if any(explicit) and not all(explicit):
        raise ValueError("Provide normalized offsets for all slots or none")
    draft = {**corrected, "slots": draft_slots}
    DraftRecord.model_validate(draft)
    errors = validate_generated_batch(
        [draft], expected_intent=draft["intent"], expected_language=draft["language"],
        expected_count=1, comparison_type=draft.get("comparison_type"),
    )
    if errors:
        raise ValueError("Quality validation failed: " + "; ".join(errors))
    if explicit and all(explicit):
        normalized = normalize_text(draft["text"])
        final = DatasetRecord.model_validate({
            "id": record_id, "text": draft["text"], "normalized_text": normalized,
            "intent": draft["intent"], "language": draft["language"], "split": draft["split"],
            "slots": [{
                "name": slot["name"], "value": normalize_text(slot["value"]),
                "start": slot["start"], "end": slot["end"],
            } for slot in slots],
        })
    else:
        final = create_record(
            record_id, draft["text"], draft["language"], draft["intent"],
            draft_slots, draft["split"],
        )
    ordered = sorted(final.slots, key=lambda slot: (slot.start, slot.end))
    if any(left.end > right.start for left, right in zip(ordered, ordered[1:])):
        raise ValueError("Slot offsets must not overlap")
    return corrected, final.model_dump(mode="json")


def list_batch(root, batch):
    paths = _paths(root)
    plan = _load_plan(paths)
    if batch < 1:
        raise ValueError("Batch must be a positive integer")
    selected = [item for item in plan.values() if item["batch"] == batch]
    if not selected:
        raise ValueError(f"Unknown batch: {batch}")
    latest = {}
    promoted = set()
    if paths["ledger"].exists():
        with closing(_connect(paths["ledger"])) as connection:
            latest = _latest(connection)
            promoted = {
                row["review_id"] for row in connection.execute("""
                    SELECT i.review_id FROM promotion_items i
                    JOIN promotions p ON p.id = i.promotion_id WHERE p.state = 'committed'
                """)
            }
    return [{
        "review_id": item["review_id"], "risk_score": item["risk_score"],
        "intent": item["record"]["intent"], "language": item["record"]["language"],
        "split": item["record"]["split"],
        "status": latest.get(item["review_id"], {}).get("status", "pending"),
        "promoted": item["review_id"] in promoted,
    } for item in selected]


def show_record(root, review_id):
    paths = _paths(root)
    plan = _load_plan(paths)
    if review_id not in plan:
        raise ValueError(f"Unknown review ID: {review_id}")
    history = []
    if paths["ledger"].exists():
        with closing(_connect(paths["ledger"])) as connection:
            history = [dict(row) for row in connection.execute(
                "SELECT * FROM decisions WHERE review_id = ? ORDER BY id",
                (review_id,),
            )]
            for entry in history:
                for key in ("original_json", "corrections_json", "corrected_json",
                            "final_record_json", "checks_json", "validation_json"):
                    if entry[key] is not None:
                        entry[key] = json.loads(entry[key])
    return {"plan_item": plan[review_id], "decision_history": history}


def decide(root, review_id, reviewer, status, reason="", corrections=None, confirm=False):
    paths = _paths(root)
    plan = _load_plan(paths)
    if review_id not in plan:
        raise ValueError(f"Unknown review ID: {review_id}")
    if not isinstance(reviewer, str) or not reviewer.strip():
        raise ValueError("A reviewer identity is required")
    if status not in DECISIONS:
        raise ValueError("Unsupported human decision")
    if not isinstance(reason, str):
        raise ValueError("Reason must be a string")
    if status != "approved" and not reason.strip():
        raise ValueError("Rejection or revision requires a reason")
    if status == "approved" and not confirm:
        raise ValueError("Approval requires explicit confirmation of all review checks")
    correction_data = {} if corrections is None else corrections
    if not isinstance(correction_data, dict) or set(correction_data) - CORRECTION_FIELDS:
        raise ValueError("Invalid correction fields")
    item = plan[review_id]
    corrected = final = None
    validation = {"valid": True, "error": None}
    try:
        record_id = "HUM-" + item["source_sha256"]
        corrected, final = _validate_candidate(item["record"], correction_data, record_id)
    except ValueError as error:
        if status == "approved":
            raise
        corrected = {**item["record"], **correction_data}
        validation = {"valid": False, "error": str(error)}
    with closing(_connect(paths["ledger"])) as connection:
        connection.execute("BEGIN IMMEDIATE")
        _assert_no_pending(connection)
        if connection.execute(
            "SELECT 1 FROM promotion_items WHERE review_id = ?", (review_id,)
        ).fetchone():
            raise ValueError("A promoted record cannot be reviewed again through this workflow")
        cursor = connection.execute("""
            INSERT INTO decisions (
                review_id, reviewer, reviewed_at, status, reason, source_sha256,
                original_json, corrections_json, corrected_json, final_record_json, checks_json,
                validation_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            review_id, reviewer.strip(), _now(), status, reason.strip(), item["source_sha256"],
            _json(item["record"]), _json(correction_data),
            _json(corrected) if corrected is not None else None,
            _json(final) if final is not None else None,
            _json(list(CHECKS) if status == "approved" else []),
            _json(validation),
        ))
        connection.commit()
        return cursor.lastrowid


def _combined_dataset(original_bytes, new_records):
    prefix = original_bytes
    if prefix and not prefix.endswith(b"\n"):
        prefix += b"\n"
    return prefix + "".join(_json(record) + "\n" for record in new_records).encode("utf-8")


def _check_duplicates(approved, additions):
    ids = {record.id for record in approved}
    messages = {record.normalized_text.casefold() for record in approved}
    for raw in additions:
        record = DatasetRecord.model_validate(raw)
        if record.split.value not in {"train", "validation"}:
            raise ValueError("Only train/validation records may be promoted")
        key = record.normalized_text.casefold()
        if record.id in ids:
            raise ValueError(f"Duplicate approved record ID: {record.id}")
        if key in messages:
            raise ValueError(f"Duplicate normalized message or split leakage: {record.id}")
        ids.add(record.id)
        messages.add(key)


def _atomic_replace(path, data):
    descriptor, temporary = tempfile.mkstemp(prefix=".human-review-", suffix=".tmp", dir=path.parent)
    temporary_path = Path(temporary)
    try:
        with os.fdopen(descriptor, "wb") as file:
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _finish_promotion(connection, paths, promotion_id):
    connection.execute("BEGIN IMMEDIATE")
    row = connection.execute(
        "SELECT * FROM promotions WHERE id = ?", (promotion_id,)
    ).fetchone()
    if row is not None and row["state"] == "committed":
        connection.commit()
        return promotion_id
    if row is None or row["state"] != "prepared":
        raise ValueError("Promotion is not pending recovery")
    if _digest(row["before_bytes"]) != row["before_sha256"]:
        raise RuntimeError("Prepared promotion's saved original does not match its hash")
    current = paths["dataset"].read_bytes()
    current_hash = _digest(current)
    if current_hash == row["before_sha256"]:
        approved, approved_hash = load_approved(paths["root"])
        if approved_hash != current_hash:
            raise RuntimeError("Approved dataset changed during promotion")
        additions = json.loads(row["append_json"])
        _check_duplicates(approved, additions)
        combined = _combined_dataset(current, additions)
        if _digest(combined) != row["after_sha256"]:
            raise RuntimeError("Prepared promotion does not match its stored hash")
        if _digest(paths["dataset"].read_bytes()) != current_hash:
            raise RuntimeError("Approved dataset changed during promotion")
        _atomic_replace(paths["dataset"], combined)
        if _digest(paths["dataset"].read_bytes()) != row["after_sha256"]:
            raise RuntimeError("Promoted dataset does not match the prepared hash")
    elif current_hash != row["after_sha256"]:
        raise RuntimeError("Approved dataset differs from both promotion states; manual recovery required")
    connection.execute(
        "UPDATE promotions SET state = 'committed', committed_at = ? WHERE id = ?",
        (_now(), promotion_id),
    )
    connection.commit()
    return promotion_id


def promote(root, batch):
    paths = _paths(root)
    plan = _load_plan(paths)
    if batch < 1:
        raise ValueError("Batch must be a positive integer")
    batch_items = [item for item in plan.values() if item["batch"] == batch]
    if not batch_items:
        raise ValueError(f"Unknown batch: {batch}")
    with closing(_connect(paths["ledger"])) as connection:
        connection.execute("BEGIN IMMEDIATE")
        _assert_no_pending(connection)
        latest = _latest(connection)
        already_promoted = {
            row["review_id"] for row in connection.execute("SELECT review_id FROM promotion_items")
        }
        selected = [
            item for item in batch_items
            if item["review_id"] in latest
            and latest[item["review_id"]]["status"] == "approved"
            and item["review_id"] not in already_promoted
        ]
        if not selected:
            raise ValueError("No unpromoted human approvals in this batch")
        additions = []
        for item in selected:
            decision = latest[item["review_id"]]
            if (decision["source_sha256"] != item["source_sha256"]
                    or decision["original_json"] != _json(item["record"])
                    or json.loads(decision["checks_json"]) != list(CHECKS)
                    or not decision["reviewer"].strip()):
                raise ValueError(f"Invalid approval provenance: {item['review_id']}")
            corrections = json.loads(decision["corrections_json"])
            corrected, final = _validate_candidate(
                item["record"], corrections, "HUM-" + item["source_sha256"],
            )
            if (decision["corrected_json"] != _json(corrected)
                    or decision["final_record_json"] != _json(final)
                    or not json.loads(decision["validation_json"])["valid"]):
                raise ValueError(f"Approval no longer validates: {item['review_id']}")
            additions.append(final)
        approved, approved_hash = load_approved(paths["root"])
        original_bytes = paths["dataset"].read_bytes()
        if _digest(original_bytes) != approved_hash:
            raise RuntimeError("Approved dataset changed during promotion preparation")
        _check_duplicates(approved, additions)
        combined = _combined_dataset(original_bytes, additions)
        promotion_id = uuid.uuid4().hex
        connection.execute("""
            INSERT INTO promotions (
                id, state, created_at, before_sha256, before_bytes, after_sha256, append_json
            ) VALUES (?, 'prepared', ?, ?, ?, ?, ?)
        """, (promotion_id, _now(), approved_hash, original_bytes, _digest(combined), _json(additions)))
        for item in selected:
            connection.execute(
                "INSERT INTO promotion_items (promotion_id, review_id, decision_id) VALUES (?, ?, ?)",
                (promotion_id, item["review_id"], latest[item["review_id"]]["id"]),
            )
        connection.commit()
        _finish_promotion(connection, paths, promotion_id)
        return {"promotion_id": promotion_id, "promoted": len(additions)}


def recover(root):
    paths = _paths(root)
    if not paths["ledger"].exists():
        raise ValueError("No review ledger exists")
    with closing(_connect(paths["ledger"])) as connection:
        pending = _pending(connection)
        if len(pending) != 1:
            raise ValueError(f"Expected one interrupted promotion, found {len(pending)}")
        return _finish_promotion(connection, paths, pending[0]["id"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("list", help="List a review batch")
    listing.add_argument("--batch", type=int, required=True)
    show = commands.add_parser("show", help="Show a record and its review history")
    show.add_argument("--review-id", required=True)
    decision = commands.add_parser("decide", help="Record a human decision")
    decision.add_argument("--review-id", required=True)
    decision.add_argument("--reviewer", required=True)
    decision.add_argument("--status", choices=sorted(DECISIONS), required=True)
    decision.add_argument("--reason", default="")
    decision.add_argument("--corrections", type=Path)
    decision.add_argument("--confirm", action="store_true", help="Attest all five checks for approval")
    promotion = commands.add_parser("promote", help="Promote approved records from one batch")
    promotion.add_argument("--batch", type=int, required=True)
    commands.add_parser("recover", help="Finish an interrupted promotion")
    args = parser.parse_args(argv)
    if args.command == "list":
        result = list_batch(ROOT, args.batch)
    elif args.command == "show":
        result = show_record(ROOT, args.review_id)
    elif args.command == "decide":
        corrections = None
        if args.corrections is not None:
            protected = (ROOT / "data" / "test").resolve()
            if args.corrections.resolve().is_relative_to(protected):
                raise ValueError("Corrections cannot be read from protected test data")
            corrections = json.loads(args.corrections.read_text(encoding="utf-8"))
        result = {"decision_id": decide(
            ROOT, args.review_id, args.reviewer, args.status, args.reason, corrections, args.confirm,
        )}
    elif args.command == "promote":
        result = promote(ROOT, args.batch)
    else:
        result = {"recovered_promotion_id": recover(ROOT)}
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
