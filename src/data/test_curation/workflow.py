import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from src.data.generation.config import (
    COMPARISON_COUNTS,
    COMPARISON_LANGUAGE_COUNTS,
    DATASET_PATH,
    INTENTS,
    PROTECTED_TEST_PATH,
    SPLIT_COUNTS,
    TEST_CANDIDATES_PATH,
    TEST_MANIFEST_PATH,
    TEST_REVIEWS_PATH,
)
from src.data.generation.manager import classify_comparison_type
from src.data.normalization import normalize_text
from src.data.prepare_batch import find_slot_offsets
from src.data.validate_dataset import (
    DatasetRecord,
    Slot,
    load_dataset,
    validate_records,
)
from .schemas import (
    ReviewStatus,
    TestCandidate,
    TestReview,
)


def compute_candidate_sha256(candidate: TestCandidate) -> str:
    payload = candidate.model_dump(
        mode="json",
        exclude={"candidate_sha256"},
    )
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _load_model_jsonl(
    path: Path,
    model_type: type[TestCandidate] | type[TestReview],
    label: str,
    allow_missing: bool = False,
) -> tuple[list[Any], list[str]]:
    records = []
    errors = []
    if path.exists():
        with path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue

                try:
                    raw_record = json.loads(line)
                except json.JSONDecodeError as error:
                    errors.append(
                        f"{label} line {line_number}: invalid JSON: {error.msg}"
                    )
                    continue

                try:
                    records.append(model_type.model_validate(raw_record))
                except ValidationError as error:
                    errors.append(
                        f"{label} line {line_number}: {error}"
                    )

    batch_found = False
    for batch_path in sorted(path.parent.glob(".test-bulk-*.json")):
        try:
            batch = json.loads(batch_path.read_text(encoding="utf-8"))
            if (
                not isinstance(batch, dict)
                or set(batch) != {"version", "candidates_file", "reviews_file", "candidates", "reviews"}
                or batch["version"] != 1
                or not isinstance(batch["candidates_file"], str)
                or not isinstance(batch["reviews_file"], str)
                or not isinstance(batch["candidates"], list)
                or not isinstance(batch["reviews"], list)
            ):
                raise ValueError("Invalid bulk-import file structure.")
            path_key = "candidates_file" if model_type is TestCandidate else "reviews_file"
            records_key = "candidates" if model_type is TestCandidate else "reviews"
            if batch[path_key] != path.name:
                continue
            batch_found = True
            for raw_record in batch[records_key]:
                records.append(model_type.model_validate(raw_record))
        except (OSError, ValueError, ValidationError) as error:
            errors.append(f"Bulk-import file {batch_path.name}: {error}")

    if not path.exists() and not batch_found and not allow_missing:
        errors.append(f"Missing {label} file: {path}")

    return records, errors


def _expected_test_distribution() -> dict[str, Any]:
    intent_language = Counter()
    comparison_type_language = Counter()

    for intent in INTENTS:
        if intent == "compare_paths":
            for comparison_type, split_targets in COMPARISON_COUNTS.items():
                for language, count in (
                    COMPARISON_LANGUAGE_COUNTS[comparison_type]["test"].items()
                ):
                    intent_language[(intent, language)] += count
                    comparison_type_language[
                        (comparison_type, language)
                    ] += count
        else:
            for language, split_targets in SPLIT_COUNTS.items():
                intent_language[(intent, language)] += split_targets["test"]

    return {
        "total": sum(intent_language.values()),
        "by_intent": dict(
            Counter(intent for intent, _ in intent_language.elements())
        ),
        "by_language": dict(
            Counter(language for _, language in intent_language.elements())
        ),
        "by_intent_language": {
            f"{intent}/{language}": count
            for (intent, language), count in sorted(intent_language.items())
        },
        "by_comparison_type": dict(
            Counter(
                comparison_type
                for comparison_type, _ in comparison_type_language.elements()
            )
        ),
        "by_comparison_type_language": {
            f"{comparison_type}/{language}": count
            for (comparison_type, language), count in sorted(
                comparison_type_language.items()
            )
        },
    }


def _distribution_dict(
    records: list[DatasetRecord],
) -> dict[str, Any]:
    by_intent = Counter()
    by_language = Counter()
    by_intent_language = Counter()
    by_comparison_type = Counter(
        {
            comparison_type: 0
            for comparison_type in COMPARISON_COUNTS
        }
    )
    by_comparison_type_language = Counter(
        {
            (comparison_type, language): 0
            for comparison_type in COMPARISON_COUNTS
            for language in SPLIT_COUNTS
        }
    )

    for record in records:
        intent = record.intent.value
        language = record.language.value
        by_intent[intent] += 1
        by_language[language] += 1
        by_intent_language[(intent, language)] += 1

        if intent == "compare_paths":
            comparison_type = classify_comparison_type(
                record.model_dump(mode="json")
            )
            by_comparison_type[comparison_type] += 1
            by_comparison_type_language[
                (comparison_type, language)
            ] += 1

    return {
        "total": len(records),
        "by_intent": dict(by_intent),
        "by_language": dict(by_language),
        "by_intent_language": {
            f"{intent}/{language}": count
            for (intent, language), count in sorted(
                by_intent_language.items()
            )
        },
        "by_comparison_type": dict(by_comparison_type),
        "by_comparison_type_language": {
            f"{comparison_type}/{language}": count
            for (comparison_type, language), count in sorted(
                by_comparison_type_language.items()
            )
        },
    }


def _candidate_to_dataset_record(
    candidate: TestCandidate,
) -> DatasetRecord:
    normalized_text = normalize_text(candidate.text)
    offsets = find_slot_offsets(
        normalized_text,
        [slot.value for slot in candidate.slots],
    )

    slots = [
        Slot(
            name=slot.name,
            value=offset["value"],
            start=offset["start"],
            end=offset["end"],
        )
        for slot, offset in zip(candidate.slots, offsets)
    ]

    return DatasetRecord.model_validate({
        "id": candidate.candidate_id,
        "text": candidate.text,
        "normalized_text": normalized_text,
        "language": candidate.target_language.value,
        "intent": candidate.target_intent.value,
        "slots": [
            slot.model_dump(mode="json")
            for slot in slots
        ],
        "split": "test",
    })


def _normalized_message(record: dict[str, Any]) -> str | None:
    message = record.get("normalized_text") or record.get("text")
    if not isinstance(message, str) or not message.strip():
        return None
    return normalize_text(message).casefold()


def _existing_data_errors(
    approved_path: Path,
) -> tuple[list[dict[str, Any]], list[str]]:
    errors = []
    approved_records = []

    try:
        raw_approved = load_dataset(approved_path)
    except (OSError, json.JSONDecodeError) as error:
        errors.append(
            f"Cannot read approved dataset {approved_path}: {error}"
        )
        raw_approved = []

    validated_approved, approved_errors = validate_records(raw_approved)
    for error in approved_errors:
        errors.append(
            f"Approved dataset record {error['record_id']}: "
            f"{error['error']}"
        )

    for record in validated_approved:
        if record.split.value == "test":
            errors.append(
                "Approved dataset contains protected test record "
                f"{record.id}."
            )
        elif record.split.value in {"train", "validation"}:
            approved_records.append(record.model_dump(mode="json"))

    return approved_records, errors


def _duplicate_and_leakage_errors(
    promoted_records: list[DatasetRecord],
    approved_records: list[dict[str, Any]],
) -> list[str]:
    errors = []
    seen_ids = {}
    message_occurrences = {}

    for record in approved_records:
        record_id = record.get("id")
        if isinstance(record_id, str):
            seen_ids.setdefault(record_id, []).append("approved")

    for record in promoted_records:
        record_id = record.id
        seen_ids.setdefault(record_id, []).append("promoted")

    for record_id, sources in seen_ids.items():
        if len(sources) > 1:
            errors.append(
                f"Duplicate record ID '{record_id}' across {sources}."
            )

    for source, record, split in (
        [
            ("approved", record, record["split"])
            for record in approved_records
        ]
        + [
            ("promoted", record.model_dump(mode="json"), "test")
            for record in promoted_records
        ]
    ):
        message = _normalized_message(record)
        if message is None or split not in {
            "train",
            "validation",
            "test",
        }:
            continue

        message_occurrences.setdefault(message, []).append(
            (source, split)
        )

    for occurrences in message_occurrences.values():
        splits = {split for _, split in occurrences}
        if len(splits) > 1:
            errors.append(
                "Split leakage for a normalized message "
                f"across splits {sorted(splits)}."
            )
        elif len(occurrences) > 1:
            errors.append(
                "Duplicate normalized message "
                f"in split {next(iter(splits))}."
            )

    return errors


def _prepare_file(path: Path, contents: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    temporary_path = Path(temporary_name)

    try:
        with os.fdopen(descriptor, "wb") as file:
            file.write(contents)
            file.flush()
            os.fsync(file.fileno())
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise
    return temporary_path


def _publish(
    protected_test_path: Path,
    manifest_path: Path,
    protected_bytes: bytes,
    manifest: dict[str, Any],
) -> None:
    if protected_test_path.resolve() == manifest_path.resolve():
        raise ValueError("Protected test and manifest paths must differ.")
    if protected_test_path.exists() or manifest_path.exists():
        raise FileExistsError(
            "Protected test or manifest already exists; neither will be overwritten."
        )

    protected_temp = _prepare_file(protected_test_path, protected_bytes)
    manifest_temp = None
    try:
        manifest_bytes = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        manifest_temp = _prepare_file(manifest_path, manifest_bytes)
        # Hard links create each destination atomically without replacing it.
        # The manifest is the commit marker and is published last.
        os.link(protected_temp, protected_test_path)
        os.link(manifest_temp, manifest_path)
    finally:
        protected_temp.unlink(missing_ok=True)
        if manifest_temp is not None:
            manifest_temp.unlink(missing_ok=True)


def verify_published_test(protected_test_path: Path, manifest_path: Path) -> bool:
    with manifest_path.open("r", encoding="utf-8") as file:
        manifest = json.load(file)
    if not isinstance(manifest, dict) or manifest.get("status") != "PASS":
        raise ValueError("Manifest is not a PASS manifest.")
    expected = manifest.get("protected_test_sha256")
    if not isinstance(expected, str) or len(expected) != 64:
        raise ValueError("Manifest is missing the protected test SHA-256.")
    actual = hashlib.sha256(protected_test_path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError("Protected test SHA-256 does not match the manifest.")
    return True


def curate_protected_test(
    candidates_path: Path = TEST_CANDIDATES_PATH,
    reviews_path: Path = TEST_REVIEWS_PATH,
    protected_test_path: Path = PROTECTED_TEST_PATH,
    manifest_path: Path = TEST_MANIFEST_PATH,
    approved_path: Path = DATASET_PATH,
    publish: bool = False,
) -> dict[str, Any]:
    errors = []
    incomplete = []

    candidates, candidate_errors = _load_model_jsonl(
        candidates_path,
        TestCandidate,
        "Candidate",
    )
    reviews, review_errors = _load_model_jsonl(
        reviews_path,
        TestReview,
        "Review",
    )
    errors.extend(candidate_errors)
    errors.extend(review_errors)

    candidates_by_id = {}
    for candidate in candidates:
        if candidate.candidate_id in candidates_by_id:
            errors.append(
                f"Duplicate candidate ID: {candidate.candidate_id}"
            )
            continue
        candidates_by_id[candidate.candidate_id] = candidate

        expected_hash = compute_candidate_sha256(candidate)
        if candidate.candidate_sha256 != expected_hash:
            errors.append(
                f"Candidate {candidate.candidate_id} SHA-256 mismatch."
            )

    reviews_by_candidate = {}
    review_ids = set()
    for review in reviews:
        if review.review_id in review_ids:
            errors.append(f"Duplicate review ID: {review.review_id}")
            continue
        review_ids.add(review.review_id)

        if review.candidate_id in reviews_by_candidate:
            errors.append(
                f"Multiple reviews for candidate {review.candidate_id}."
            )
            continue

        candidate = candidates_by_id.get(review.candidate_id)
        if candidate is None:
            errors.append(
                f"Review {review.review_id} references unknown candidate "
                f"{review.candidate_id}."
            )
            continue

        if review.candidate_sha256 != candidate.candidate_sha256:
            errors.append(
                f"Review {review.review_id} SHA-256 mismatch for "
                f"candidate {review.candidate_id}."
            )
            continue

        if review.reviewer.strip().casefold() == candidate.author.strip().casefold():
            errors.append(f"Review {review.review_id} must have a different reviewer from the author.")
            continue
        if review.reviewed_at < candidate.created_at:
            errors.append(f"Review {review.review_id} predates its candidate.")
            continue

        reviews_by_candidate[review.candidate_id] = review

    approved_candidates = []
    for candidate_id, candidate in candidates_by_id.items():
        review = reviews_by_candidate.get(candidate_id)
        if review is None:
            incomplete.append(
                f"Candidate {candidate_id} has no review."
            )
            continue

        if review.status != ReviewStatus.APPROVED:
            incomplete.append(
                f"Candidate {candidate_id} has status "
                f"{review.status.value}."
            )
            continue

        approved_candidates.append(candidate)

    promoted_records = []
    for candidate in approved_candidates:
        try:
            promoted_records.append(
                _candidate_to_dataset_record(candidate)
            )
        except (KeyError, TypeError, ValueError) as error:
            errors.append(
                f"Candidate {candidate.candidate_id} cannot be promoted: "
                f"{error}"
            )

    approved_records, existing_errors = _existing_data_errors(approved_path)
    errors.extend(existing_errors)
    errors.extend(
        _duplicate_and_leakage_errors(
            promoted_records,
            approved_records,
        )
    )

    target = _expected_test_distribution()
    actual = _distribution_dict(promoted_records)

    if not errors:
        if actual["total"] == target["total"] and actual == target:
            status = "PASS"
        elif actual["total"] < target["total"]:
            status = "INCOMPLETE"
        else:
            status = "FAILED"
            errors.append(
                "Protected test target or distribution is not exact."
            )

    else:
        status = "FAILED"

    protected_bytes = "".join(
        json.dumps(record.model_dump(mode="json"), ensure_ascii=False) + "\n"
        for record in promoted_records
    ).encode("utf-8")
    manifest = {
        "status": status,
        "target": target,
        "actual": actual,
        "candidate_count": len(candidates),
        "approved_candidate_count": len(approved_candidates),
        "validated_candidate_count": len(promoted_records),
        "protected_test_sha256": (
            hashlib.sha256(protected_bytes).hexdigest() if status == "PASS" else None
        ),
        "leakage_check": {
            "checked": ["approved_train_validation", "protected_test"],
            "not_checked": ["train_validation_drafts"],
            "method": "exact_normalized_casefold",
        },
        "review_status_counts": {
            status.value: count
            for status, count in Counter(
                review.status for review in reviews
            ).items()
        },
        "errors": errors,
        "incomplete": incomplete,
    }

    if publish and status == "PASS":
        input_paths = {path.resolve() for path in (candidates_path, reviews_path, approved_path)}
        if protected_test_path.resolve() in input_paths or manifest_path.resolve() in input_paths:
            raise ValueError("Output paths must differ from input paths.")
        _publish(protected_test_path, manifest_path, protected_bytes, manifest)

    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Curate and promote protected test records."
    )
    parser.add_argument("--candidates", type=Path, default=TEST_CANDIDATES_PATH)
    parser.add_argument("--reviews", type=Path, default=TEST_REVIEWS_PATH)
    parser.add_argument(
        "--protected-test",
        type=Path,
        default=PROTECTED_TEST_PATH,
    )
    parser.add_argument("--manifest", type=Path, default=TEST_MANIFEST_PATH)
    parser.add_argument("--approved", type=Path, default=DATASET_PATH)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--publish", action="store_true", help="Publish only a passing set; never overwrite.")
    actions.add_argument("--verify", action="store_true", help="Verify an existing PASS manifest and output hash.")
    args = parser.parse_args()

    if args.verify:
        verify_published_test(args.protected_test, args.manifest)
        print("PASS manifest and protected test SHA-256 match.")
        return 0

    manifest = curate_protected_test(
        candidates_path=args.candidates,
        reviews_path=args.reviews,
        protected_test_path=args.protected_test,
        manifest_path=args.manifest,
        approved_path=args.approved,
        publish=args.publish,
    )
    if not args.publish:
        print("Validation only; no protected test or manifest was written.")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0 if manifest["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
