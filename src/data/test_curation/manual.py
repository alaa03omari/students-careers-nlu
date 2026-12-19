import argparse
import json
import os
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from src.data.generation.config import (
    PROJECT_ROOT,
    PROTECTED_TEST_PATH,
    TEST_CANDIDATES_PATH,
    TEST_MANIFEST_PATH,
    TEST_REVIEWS_PATH,
)

from .schemas import (
    ComparisonType,
    IntentType,
    LanguageType,
    ReviewStatus,
    TestCandidate,
    TestReview,
)
from .workflow import (
    _candidate_to_dataset_record,
    _load_model_jsonl,
    _prepare_file,
    compute_candidate_sha256,
)

BATCH_01_TEMPLATE = TEST_CANDIDATES_PATH.parent / "batch-01.jsonl"
BATCH_01_PROGRESS = TEST_CANDIDATES_PATH.parent / "batch-01-authored.jsonl"


@contextmanager
def _lock(directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / ".curation.lock"
    descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        os.close(descriptor)
        yield
    finally:
        path.unlink()


def _load(path: Path, model: type[TestCandidate] | type[TestReview]):
    records, errors = _load_model_jsonl(path, model, model.__name__, allow_missing=True)
    if errors:
        raise ValueError("\n".join(errors))
    return records


def _batch_template(path: Path) -> list[dict]:
    candidates = []
    seen = set()
    fields = {
        "candidate_id", "target_intent", "target_language",
        "target_comparison_type", "text", "slots", "author",
        "created_at", "source", "human_authored",
    }
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
                if not isinstance(entry, dict) or set(entry) != {"candidate", "review"}:
                    raise ValueError("Expected candidate and review fields.")
                candidate = entry["candidate"]
                if not isinstance(candidate, dict) or set(candidate) != fields:
                    raise ValueError("Unexpected candidate fields.")
                candidate_id = candidate["candidate_id"]
                if not isinstance(candidate_id, str) or not candidate_id.strip():
                    raise ValueError("Candidate ID must not be empty.")
                if candidate_id in seen:
                    raise ValueError(f"Duplicate candidate ID: {candidate_id}")
                intent = IntentType(candidate["target_intent"])
                LanguageType(candidate["target_language"])
                comparison = candidate["target_comparison_type"]
                if intent == IntentType.COMPARE_PATHS:
                    ComparisonType(comparison)
                elif comparison is not None:
                    raise ValueError("Comparison type is only valid for compare_paths.")
                if (
                    entry["review"] is not None
                    or any(candidate[field] != "" for field in ("text", "author", "created_at", "source"))
                    or candidate["slots"] != []
                    or candidate["human_authored"] is not False
                ):
                    raise ValueError("Template contains existing annotations or review; do not overwrite them.")
                seen.add(candidate_id)
                candidates.append(candidate)
            except (TypeError, ValueError) as error:
                raise ValueError(f"Template line {line_number}: {error}") from error
    if not candidates:
        raise ValueError("Template contains no candidates.")
    return candidates


def _batch_progress(path: Path, template: list[dict]) -> list[TestCandidate]:
    if not path.exists():
        return []
    expected = {item["candidate_id"]: item for item in template}
    saved = []
    seen = set()
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
                if not isinstance(entry, dict) or set(entry) != {"candidate", "review"} or entry["review"] is not None:
                    raise ValueError("Progress must contain unreviewed candidates.")
                candidate = TestCandidate.model_validate(entry["candidate"])
                original = expected.get(candidate.candidate_id)
                if original is None or candidate.candidate_id in seen:
                    raise ValueError("Unknown or duplicate candidate ID.")
                for field in ("target_intent", "target_language", "target_comparison_type"):
                    if getattr(candidate, field) != original[field]:
                        raise ValueError(f"Progress does not match template {field}.")
                if candidate.candidate_sha256 != compute_candidate_sha256(candidate):
                    raise ValueError("Candidate SHA-256 mismatch.")
                _candidate_to_dataset_record(candidate)
                seen.add(candidate.candidate_id)
                saved.append(candidate)
            except (TypeError, ValueError) as error:
                raise ValueError(f"Progress line {line_number}: {error}") from error
    return saved


def author_batch(
    template_path: Path = BATCH_01_TEMPLATE,
    progress_path: Path = BATCH_01_PROGRESS,
) -> tuple[int, int]:
    if template_path.parent.resolve() != progress_path.parent.resolve():
        raise ValueError("Template and progress files must share a directory.")
    if template_path.resolve() == progress_path.resolve():
        raise ValueError("Template and progress files must be separate.")
    protected_paths = (TEST_CANDIDATES_PATH, TEST_REVIEWS_PATH, PROTECTED_TEST_PATH, TEST_MANIFEST_PATH)
    if (
        progress_path.resolve() in {path.resolve() for path in protected_paths}
        or any(
            progress_path.resolve().is_relative_to((PROJECT_ROOT / "data" / name).resolve())
            for name in ("drafts", "raw", "review")
        )
    ):
        raise ValueError("Progress must not overwrite an existing dataset or review ledger.")

    def prompt(message: str) -> str:
        value = input(message)
        if value.strip() == ":quit":
            raise EOFError
        return value

    with _lock(progress_path.parent):
        template = _batch_template(template_path)
        saved = _batch_progress(progress_path, template)
        completed = {candidate.candidate_id for candidate in saved}
        expected_bytes = progress_path.read_bytes() if progress_path.exists() else None
        try:
            for item in template:
                if item["candidate_id"] in completed:
                    continue
                print(
                    f"\n{item['candidate_id']} | {item['target_intent']} | "
                    f"{item['target_language']} ({len(saved)}/{len(template)} complete)"
                )
                while True:
                    text = prompt("Human-authored text: ")
                    author = prompt("Author: ")
                    created_at = prompt("Created at (ISO 8601 with timezone): ")
                    source = prompt("Source: ")
                    slots = []
                    while True:
                        name = prompt("Slot name (Enter when finished): ").strip()
                        if not name:
                            break
                        slots.append({"name": name, "value": prompt("Exact slot text: ")})
                    try:
                        candidate = TestCandidate.model_validate({
                            **item,
                            "text": text,
                            "author": author,
                            "created_at": created_at,
                            "source": source,
                            "slots": slots,
                            "human_authored": True,
                            "candidate_sha256": "0" * 64,
                        })
                        _candidate_to_dataset_record(candidate)
                    except ValueError as error:
                        print(f"Invalid entry; nothing saved: {error}")
                        continue
                    answer = prompt("Independently human-authored, without AI or drafts? Type yes to save: ")
                    if answer.strip().lower() != "yes":
                        print("Not confirmed; nothing saved for this candidate.")
                        return len(saved), len(template)
                    candidate = candidate.model_copy(
                        update={"candidate_sha256": compute_candidate_sha256(candidate)}
                    )
                    data = "".join(
                        json.dumps(
                            {"candidate": record.model_dump(mode="json"), "review": None},
                            ensure_ascii=False,
                        ) + "\n"
                        for record in [*saved, candidate]
                    ).encode("utf-8")
                    current_bytes = progress_path.read_bytes() if progress_path.exists() else None
                    if current_bytes != expected_bytes:
                        raise ValueError("Progress changed externally; no new entry was saved.")
                    temporary = _prepare_file(progress_path, data)
                    try:
                        os.replace(temporary, progress_path)
                    finally:
                        temporary.unlink(missing_ok=True)
                    saved.append(candidate)
                    completed.add(candidate.candidate_id)
                    expected_bytes = data
                    print(f"Saved {candidate.candidate_id}.")
                    break
        except (EOFError, KeyboardInterrupt):
            print("\nStopped; previously saved entries are unchanged.")
        return len(saved), len(template)


def import_batch(
    source_path: Path,
    candidates_path: Path = TEST_CANDIDATES_PATH,
    reviews_path: Path = TEST_REVIEWS_PATH,
) -> tuple[int, int]:
    if candidates_path.parent.resolve() != reviews_path.parent.resolve():
        raise ValueError("Candidate and review files must share a directory.")
    if candidates_path.resolve() == reviews_path.resolve():
        raise ValueError("Candidate and review files must be separate.")
    source = source_path.resolve()
    blocked_roots = [PROJECT_ROOT / "data" / name for name in ("drafts", "raw", "review")]
    blocked_files = (candidates_path, reviews_path, PROTECTED_TEST_PATH, TEST_MANIFEST_PATH)
    if (
        any(source.is_relative_to(root.resolve()) for root in blocked_roots)
        or source in {path.resolve() for path in blocked_files}
        or source.name.startswith(".test-bulk-")
    ):
        raise ValueError("The import source must be a separate, manually authored JSONL file.")

    with _lock(candidates_path.parent):
        existing_candidates = _load(candidates_path, TestCandidate)
        existing_reviews = _load(reviews_path, TestReview)
        candidate_ids = {candidate.candidate_id for candidate in existing_candidates}
        review_ids = {review.review_id for review in existing_reviews}
        reviewed_ids = {review.candidate_id for review in existing_reviews}
        if (
            len(candidate_ids) != len(existing_candidates)
            or len(review_ids) != len(existing_reviews)
            or len(reviewed_ids) != len(existing_reviews)
        ):
            raise ValueError("Existing candidates or reviews contain duplicate IDs.")
        if reviewed_ids - candidate_ids:
            raise ValueError("Existing reviews reference unknown candidates.")

        candidates = []
        reviews = []
        with source_path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                try:
                    entry = json.loads(line)
                    if (
                        not isinstance(entry, dict)
                        or "candidate" not in entry
                        or set(entry) - {"candidate", "review"}
                        or not isinstance(entry["candidate"], dict)
                    ):
                        raise ValueError("Expected an object with candidate and optional review.")
                    candidate_data = dict(entry["candidate"])
                    supplied_hash = candidate_data.pop("candidate_sha256", None)
                    candidate = TestCandidate.model_validate(
                        {**candidate_data, "candidate_sha256": "0" * 64}
                    )
                    digest = compute_candidate_sha256(candidate)
                    if "candidate_sha256" in entry["candidate"] and supplied_hash != digest:
                        raise ValueError("Candidate SHA-256 mismatch.")
                    candidate = candidate.model_copy(update={"candidate_sha256": digest})
                    _candidate_to_dataset_record(candidate)
                    if candidate.candidate_id in candidate_ids:
                        raise ValueError(f"Duplicate candidate ID: {candidate.candidate_id}")
                    candidate_ids.add(candidate.candidate_id)

                    raw_review = entry.get("review")
                    if raw_review is not None:
                        if not isinstance(raw_review, dict):
                            raise ValueError("Review must be an object or null.")
                        review_data = dict(raw_review)
                        if "candidate_id" in review_data and review_data["candidate_id"] != candidate.candidate_id:
                            raise ValueError("Review candidate ID mismatch.")
                        if "candidate_sha256" in review_data and review_data["candidate_sha256"] != digest:
                            raise ValueError("Review candidate SHA-256 mismatch.")
                        review_data.update(candidate_id=candidate.candidate_id, candidate_sha256=digest)
                        review = TestReview.model_validate(review_data)
                        if review.review_id in review_ids:
                            raise ValueError(f"Duplicate review ID: {review.review_id}")
                        if review.candidate_id in reviewed_ids:
                            raise ValueError(f"Candidate already has a review: {review.candidate_id}")
                        if review.reviewer.strip().casefold() == candidate.author.strip().casefold():
                            raise ValueError("Reviewer must be different from the author.")
                        if review.reviewed_at < candidate.created_at:
                            raise ValueError("Review predates its candidate.")
                        if review.status == ReviewStatus.PENDING:
                            raise ValueError("Omit the review until a decision is made.")
                        if review.status != ReviewStatus.APPROVED and not review.reviewer_notes.strip():
                            raise ValueError("Rejected or revision decisions require reviewer_notes.")
                        review_ids.add(review.review_id)
                        reviewed_ids.add(review.candidate_id)
                        reviews.append(review)
                    candidates.append(candidate)
                except (ValueError, TypeError) as error:
                    raise ValueError(f"Import line {line_number}: {error}") from error

        if not candidates:
            raise ValueError("Import file contains no candidates.")
        batch = {
            "version": 1,
            "candidates_file": candidates_path.name,
            "reviews_file": reviews_path.name,
            "candidates": [candidate.model_dump(mode="json") for candidate in candidates],
            "reviews": [review.model_dump(mode="json") for review in reviews],
        }
        destination = candidates_path.parent / f".test-bulk-{uuid.uuid4().hex}.json"
        data = (json.dumps(batch, ensure_ascii=False) + "\n").encode("utf-8")
        temporary = _prepare_file(destination, data)
        try:
            os.link(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
        return len(candidates), len(reviews)


def _append(path: Path, record: TestCandidate | TestReview) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(record.model_dump(mode="json"), ensure_ascii=False) + "\n")
        file.flush()
        os.fsync(file.fileno())


def add_candidate(
    candidate_id: str,
    intent: str,
    language: str,
    comparison_type: str | None,
    text: str,
    slots: list[dict[str, str]],
    author: str,
    source: str,
    candidates_path: Path = TEST_CANDIDATES_PATH,
) -> TestCandidate:
    with _lock(candidates_path.parent):
        candidates = _load(candidates_path, TestCandidate)
        if any(candidate.candidate_id == candidate_id for candidate in candidates):
            raise ValueError(f"Candidate ID already exists: {candidate_id}")
        candidate = TestCandidate(
            candidate_id=candidate_id,
            target_intent=intent,
            target_language=language,
            target_comparison_type=comparison_type,
            text=text,
            slots=slots,
            author=author,
            created_at=datetime.now(timezone.utc),
            source=source,
            human_authored=True,
            candidate_sha256="0" * 64,
        )
        _candidate_to_dataset_record(candidate)
        candidate = candidate.model_copy(
            update={"candidate_sha256": compute_candidate_sha256(candidate)}
        )
        _append(candidates_path, candidate)
        return candidate


def review_candidate(
    candidate_id: str,
    reviewer: str,
    status: ReviewStatus,
    notes: str,
    candidates_path: Path = TEST_CANDIDATES_PATH,
    reviews_path: Path = TEST_REVIEWS_PATH,
) -> TestReview:
    if candidates_path.parent.resolve() != reviews_path.parent.resolve():
        raise ValueError("Candidate and review files must share a directory.")
    if candidates_path.resolve() == reviews_path.resolve():
        raise ValueError("Candidate and review files must be separate.")
    if status == ReviewStatus.PENDING:
        raise ValueError("A review must approve, reject, or request revision.")
    if status != ReviewStatus.APPROVED and not notes.strip():
        raise ValueError("Rejected or revision decisions require notes.")
    with _lock(candidates_path.parent):
        candidates = _load(candidates_path, TestCandidate)
        reviews = _load(reviews_path, TestReview)
        matches = [candidate for candidate in candidates if candidate.candidate_id == candidate_id]
        if len(matches) != 1:
            raise ValueError(f"Expected one candidate with ID {candidate_id}; found {len(matches)}.")
        candidate = matches[0]
        if candidate.candidate_sha256 != compute_candidate_sha256(candidate):
            raise ValueError("Candidate SHA-256 mismatch; do not review modified content.")
        if any(review.candidate_id == candidate_id for review in reviews):
            raise ValueError("Candidate already has a review; create a new candidate ID for revisions.")
        if reviewer.strip().casefold() == candidate.author.strip().casefold():
            raise ValueError("Reviewer must be different from the author.")
        _candidate_to_dataset_record(candidate)
        review = TestReview(
            review_id=uuid.uuid4().hex,
            candidate_id=candidate_id,
            candidate_sha256=candidate.candidate_sha256,
            reviewer=reviewer,
            reviewed_at=datetime.now(timezone.utc),
            status=status,
            independent_review=True,
            reviewer_notes=notes,
        )
        _append(reviews_path, review)
        return review


def main() -> int:
    parser = argparse.ArgumentParser(description="Manually author and independently review protected test candidates.")
    commands = parser.add_subparsers(dest="command", required=True)

    add = commands.add_parser("add", help="Enter a human-authored candidate interactively.")
    add.add_argument("--id", required=True)
    add.add_argument("--intent", required=True)
    add.add_argument("--language", required=True)
    add.add_argument("--comparison-type")
    add.add_argument("--author", required=True)
    add.add_argument("--source", required=True)
    add.add_argument(
        "--attest-human-authored",
        action="store_true",
        required=True,
        help="Attest the text is independently human-authored, not from drafts or an LLM.",
    )

    show = commands.add_parser("show", help="Show a candidate to its independent reviewer.")
    show.add_argument("--id", required=True)

    bulk = commands.add_parser("import", help="Atomically import manually authored JSONL records.")
    bulk.add_argument("--file", type=Path, required=True)

    commands.add_parser("author-batch", help="Manually author or resume the 20-record batch.")

    review = commands.add_parser("review", help="Record one independent human review.")
    review.add_argument("--id", required=True)
    review.add_argument("--reviewer", required=True)
    review.add_argument("--status", required=True, choices=["approved", "rejected", "needs_revision"])
    review.add_argument("--notes", default="")
    review.add_argument(
        "--attest-independent",
        action="store_true",
        required=True,
        help="Attest that the reviewer independently checked the text and all annotations.",
    )

    args = parser.parse_args()
    if args.command == "add":
        text = input("Human-authored message: ")
        slots = []
        while True:
            name = input("Slot name (Enter when finished): ").strip()
            if not name:
                break
            slots.append({"name": name, "value": input("Exact slot text: ")})
        candidate = add_candidate(
            args.id, args.intent, args.language, args.comparison_type,
            text, slots, args.author, args.source,
        )
        print(f"Added {candidate.candidate_id}; SHA-256: {candidate.candidate_sha256}")
    elif args.command == "show":
        candidates = _load(TEST_CANDIDATES_PATH, TestCandidate)
        matches = [candidate for candidate in candidates if candidate.candidate_id == args.id]
        if len(matches) != 1:
            raise ValueError(f"Expected one candidate with ID {args.id}; found {len(matches)}.")
        print(json.dumps(matches[0].model_dump(mode="json"), ensure_ascii=False, indent=2))
    elif args.command == "import":
        candidate_count, review_count = import_batch(args.file)
        print(f"Imported {candidate_count} candidates and {review_count} human reviews.")
    elif args.command == "author-batch":
        complete, total = author_batch()
        if complete:
            print(f"Saved {complete}/{total} entries in {BATCH_01_PROGRESS}.")
        else:
            print(f"No entries saved (0/{total}).")
        print("No records were imported or reviewed.")
    else:
        result = review_candidate(
            args.id, args.reviewer, ReviewStatus(args.status), args.notes,
        )
        print(f"Recorded {result.status.value} review {result.review_id} for {result.candidate_id}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
