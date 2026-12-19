import argparse
import json
import sys
from collections import Counter, defaultdict
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from src.data.generation.manager import classify_comparison_type
from src.data.generation.quality import validate_generated_batch
from src.data.normalization import normalize_text


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DRAFTS_PATH = PROJECT_ROOT / "data" / "drafts" / "generated_drafts.jsonl"
DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "dataset.jsonl"


class SlotType(str, Enum):
    MAJOR = "major"
    UNIVERSITY = "university"
    CITY = "city"
    JOB_TITLE = "job_title"
    DEGREE_LEVEL = "degree_level"
    ADMISSION_YEAR = "admission_year"
    COUNTRY = "country"
    INDUSTRY = "industry"


class IntentType(str, Enum):
    COMPARE_PATHS = "compare_paths"
    ASK_ADMISSION_SCORE = "ask_admission_score"
    ASK_SALARY = "ask_salary"
    ASK_UNIVERSITY_INFO = "ask_university_info"
    ASK_TUITION_FEES = "ask_tuition_fees"
    ASK_SCHOLARSHIP = "ask_scholarship"
    ASK_JOB_REQUIREMENTS = "ask_job_requirements"
    ASK_CAREER_PATH = "ask_career_path"
    ASK_UNIVERSITY_LOCATION = "ask_university_location"
    ASK_MAJOR_COURSES = "ask_major_courses"
    ASK_JOB_OPPORTUNITIES = "ask_job_opportunities"
    OUT_OF_SCOPE = "out_of_scope"


class SplitType(str, Enum):
    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"


class LanguageType(str, Enum):
    JORDANIAN_ARABIC = "jordanian_arabic"
    FORMAL_ARABIC = "formal_arabic"
    CODE_SWITCHING = "code_switching"
    ARABIZI = "arabizi"
    ENGLISH = "english"


class ComparisonType(str, Enum):
    MAJOR_MAJOR = "major_major"
    JOB_JOB = "job_job"
    MAJOR_JOB = "major_job"
    INDUSTRY_INDUSTRY = "industry_industry"
    INDUSTRY_JOB = "industry_job"
    INDUSTRY_MAJOR = "industry_major"


class DraftSlot(BaseModel):
    name: SlotType
    value: str = Field(min_length=1)

    model_config = ConfigDict(extra="forbid")

    @field_validator("value")
    @classmethod
    def validate_value(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Slot value cannot be empty.")
        return value


class DraftRecord(BaseModel):
    text: str = Field(min_length=1)
    intent: IntentType
    language: LanguageType
    slots: list[DraftSlot]
    split: SplitType
    comparison_type: ComparisonType | None = None

    model_config = ConfigDict(extra="forbid")

    @field_validator("text")
    @classmethod
    def validate_text(cls, text: str) -> str:
        if not text.strip():
            raise ValueError("Text cannot be empty.")
        return text

    @model_validator(mode="after")
    def validate_slots(self):
        for slot in self.slots:
            if slot.value not in self.text:
                raise ValueError(
                    f"Slot value '{slot.value}' "
                    "does not appear in the original text."
                )
        return self

    @model_validator(mode="after")
    def validate_comparison_metadata(self):
        if self.intent != IntentType.COMPARE_PATHS:
            if self.comparison_type is not None:
                raise ValueError(
                    "comparison_type is only supported for compare_paths."
                )
            return self

        if self.comparison_type is None:
            raise ValueError(
                "compare_paths requires comparison_type metadata."
            )

        actual_type = classify_comparison_type(
            self.model_dump(mode="json")
        )

        if self.comparison_type.value != actual_type:
            raise ValueError(
                f"comparison_type '{self.comparison_type.value}' "
                f"does not match slot pattern '{actual_type}'."
            )

        return self


def load_jsonl(
    path: Path,
) -> tuple[list[tuple[int, dict[str, Any]]], list[tuple[int, str]]]:
    records = []
    errors = []

    if not path.exists():
        errors.append((0, f"File not found: {path}"))
        return records, errors

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                errors.append(
                    (line_number, f"Invalid JSON: {error.msg}")
                )
                continue

            if not isinstance(record, dict):
                errors.append(
                    (line_number, "JSON value must be an object.")
                )
                continue

            records.append((line_number, record))

    return records, errors


def _category_for_validation_error(error: ValidationError) -> str:
    message = str(error).lower()

    if "comparison_type" in message:
        return "comparison_metadata"
    if "slot value" in message:
        return "slot_text"
    if "comparison" in message or "entities" in message:
        return "comparison_pattern"

    for detail in error.errors():
        location = detail.get("loc", ())
        field = location[0] if location else None

        if field == "intent":
            return "unsupported_intent"
        if field == "language":
            return "unsupported_language"
        if field == "split":
            return "unsupported_split"
        if field == "slots" and len(location) > 2:
            if location[-1] == "name":
                return "unsupported_slot"
            if location[-1] == "value":
                return "slot_text"

    return "schema"


def _category_for_quality_error(error: str) -> str:
    lower = error.lower()

    if "unsupported intent" in lower:
        return "unsupported_intent"
    if "unsupported language" in lower:
        return "unsupported_language"
    if "unsupported slot" in lower:
        return "unsupported_slot"
    if "slot value" in lower or "not found in text" in lower:
        return "slot_text"
    if "direct comparison" in lower:
        return "direct_comparison"
    if "comparison_type" in lower:
        return "comparison_metadata"
    if "requires at least" in lower or "must not contain" in lower:
        return "comparison_pattern"
    if "arabizi" in lower or "jordanian" in lower:
        return "language_quality"
    if "code-switching" in lower:
        return "language_quality"

    return "schema"


def _normalized_message(record: dict[str, Any]) -> str | None:
    message = record.get("normalized_text") or record.get("text")

    if not isinstance(message, str) or not message.strip():
        return None

    return normalize_text(message).casefold()


def _distribution(
    records: list[tuple[int, dict[str, Any]]],
    field: str,
) -> Counter:
    values = Counter()

    for _, record in records:
        value = record.get(field)
        if not isinstance(value, str) or not value:
            value = "<missing>"
        values[value] += 1

    return values


def _record_locations(
    records: list[tuple[int, dict[str, Any]]],
) -> dict[str, list[tuple[int, dict[str, Any]]]]:
    locations = defaultdict(list)

    for line_number, record in records:
        message = _normalized_message(record)
        if message is not None:
            locations[message].append((line_number, record))

    return locations


def _duplicate_message_groups(
    records: list[tuple[int, dict[str, Any]]],
) -> list[tuple[str, list[int]]]:
    locations = _record_locations(records)
    return [
        (message, [line for line, _ in entries])
        for message, entries in locations.items()
        if len(entries) > 1
    ]


def _duplicate_id_groups(
    records: list[tuple[int, dict[str, Any]]],
) -> list[tuple[str, list[int]]]:
    locations = defaultdict(list)

    for line_number, record in records:
        record_id = record.get("id")
        if isinstance(record_id, str) and record_id.strip():
            locations[record_id].append(line_number)

    return [
        (record_id, lines)
        for record_id, lines in locations.items()
        if len(lines) > 1
    ]


def _train_validation_leakage(
    draft_records: list[tuple[int, dict[str, Any]]],
    approved_records: list[tuple[int, dict[str, Any]]],
) -> list[tuple[str, dict[str, list[tuple[str, int]]]]]:
    messages = defaultdict(lambda: defaultdict(list))

    for source, records in (
        ("draft", draft_records),
        ("approved", approved_records),
    ):
        for line_number, record in records:
            split = record.get("split")
            message = _normalized_message(record)
            if split in {"train", "validation"} and message is not None:
                messages[message][split].append((source, line_number))

    return [
        (message, locations)
        for message, locations in messages.items()
        if "train" in locations and "validation" in locations
    ]


def audit_drafts(
    drafts_path: Path = DRAFTS_PATH,
    approved_path: Path = DATASET_PATH,
) -> dict[str, Any]:
    draft_records, draft_load_errors = load_jsonl(drafts_path)
    approved_records, approved_load_errors = load_jsonl(approved_path)

    errors_by_category = defaultdict(list)
    invalid_lines = set()

    def add_error(
        category: str,
        line_number: int,
        message: str,
        mark_invalid: bool = True,
    ) -> None:
        errors_by_category[category].append(
            (line_number, message)
        )
        if mark_invalid and line_number > 0:
            invalid_lines.add(line_number)

    for line_number, message in draft_load_errors:
        add_error("json", line_number, message)

    for line_number, message in approved_load_errors:
        add_error(
            "approved_data",
            line_number,
            message,
            mark_invalid=False,
        )

    for line_number, raw_record in draft_records:
        record_errors = []
        seen_errors = set()

        try:
            DraftRecord.model_validate(raw_record)
        except ValidationError as error:
            category = _category_for_validation_error(error)
            record_errors.append((category, str(error)))

        quality_errors = validate_generated_batch(
            [raw_record],
            expected_intent=raw_record.get("intent"),
            expected_language=raw_record.get("language"),
            expected_count=1,
            comparison_type=raw_record.get("comparison_type"),
        )

        for error in quality_errors:
            record_errors.append(
                (_category_for_quality_error(error), error)
            )

        for category, message in record_errors:
            key = (category, message)
            if key in seen_errors:
                continue
            seen_errors.add(key)
            add_error(category, line_number, message)

        if raw_record.get("split") == "test":
            add_error(
                "protected_test",
                line_number,
                "Draft record belongs to protected test split.",
            )

    internal_duplicates = _duplicate_message_groups(draft_records)
    duplicate_ids = _duplicate_id_groups(draft_records)
    approved_locations = _record_locations(approved_records)
    draft_locations = _record_locations(draft_records)
    cross_duplicates = [
        (message, draft_locations[message], approved_locations[message])
        for message in draft_locations
        if message in approved_locations
    ]
    leakage = _train_validation_leakage(
        draft_records,
        approved_records,
    )

    for record_id, lines in duplicate_ids:
        add_error(
            "duplicate_id",
            lines[0],
            f"Duplicate ID '{record_id}' on lines {lines}.",
        )
        invalid_lines.update(lines)

    for message, lines in internal_duplicates:
        add_error(
            "duplicate_message_internal",
            lines[0],
            f"Duplicate normalized message on lines {lines}: {message}",
        )
        invalid_lines.update(lines)

    for message, draft_locs, approved_locs in cross_duplicates:
        draft_lines = [line for line, _ in draft_locs]
        approved_lines = [line for line, _ in approved_locs]
        add_error(
            "duplicate_message_approved",
            draft_lines[0],
            "Draft message duplicates approved data "
            f"on draft lines {draft_lines}, approved lines "
            f"{approved_lines}: {message}",
        )
        invalid_lines.update(draft_lines)

    for message, locations in leakage:
        train_lines = [
            line for source, line in locations["train"]
        ]
        validation_lines = [
            line for source, line in locations["validation"]
        ]
        add_error(
            "train_validation_leakage",
            train_lines[0],
            "Normalized message appears in train and validation "
            f"(train lines {train_lines}, validation lines "
            f"{validation_lines}): {message}",
        )
        invalid_lines.update(train_lines)
        invalid_lines.update(validation_lines)

    total_records = len(draft_records) + sum(
        1 for line_number, _ in draft_load_errors
        if line_number > 0
    )
    invalid_records = len(invalid_lines)
    valid_records = total_records - invalid_records

    comparison_distribution = Counter()
    for _, record in draft_records:
        if record.get("intent") == "compare_paths":
            comparison_type = record.get("comparison_type")
            if not isinstance(comparison_type, str):
                comparison_type = "<missing>"
            comparison_distribution[comparison_type] += 1

    duplicate_counts = {
        "duplicate_ids": len(duplicate_ids),
        "duplicate_id_records": sum(
            len(lines) - 1 for _, lines in duplicate_ids
        ),
        "internal_duplicate_groups": len(internal_duplicates),
        "internal_duplicate_records": sum(
            len(lines) - 1 for _, lines in internal_duplicates
        ),
        "approved_duplicate_groups": len(cross_duplicates),
        "approved_duplicate_records": sum(
            len(draft_locs)
            for _, draft_locs, _ in cross_duplicates
        ),
        "train_validation_leakage_groups": len(leakage),
        "train_validation_leakage_records": sum(
            len(locations["train"]) + len(locations["validation"])
            for _, locations in leakage
        ),
    }

    status = "PASS" if not errors_by_category else "NEEDS FIX"

    return {
        "drafts_path": drafts_path,
        "approved_path": approved_path,
        "total_records": total_records,
        "valid_records": valid_records,
        "invalid_records": invalid_records,
        "errors_by_category": dict(errors_by_category),
        "intent_distribution": _distribution(draft_records, "intent"),
        "language_distribution": _distribution(draft_records, "language"),
        "split_distribution": _distribution(draft_records, "split"),
        "comparison_distribution": comparison_distribution,
        "duplicate_counts": duplicate_counts,
        "status": status,
    }


def validate_draft_file(
    drafts_path: Path = DRAFTS_PATH,
) -> tuple[list[DraftRecord], list[str]]:
    records, load_errors = load_jsonl(drafts_path)
    valid_records = []
    errors = [
        f"Line {line_number}: {message}"
        for line_number, message in load_errors
    ]

    for line_number, raw_record in records:
        try:
            valid_records.append(DraftRecord.model_validate(raw_record))
        except ValidationError as error:
            errors.append(f"Line {line_number}: {error}")

    return valid_records, errors


def find_duplicate_messages(
    drafts_path: Path = DRAFTS_PATH,
    approved_path: Path = DATASET_PATH,
) -> tuple[
    dict[str, list[int]],
    dict[str, dict[str, list[int]]],
]:
    draft_records, _ = load_jsonl(drafts_path)
    approved_records, _ = load_jsonl(approved_path)

    draft_locations = _record_locations(draft_records)
    approved_locations = _record_locations(approved_records)

    internal = {
        message: [line for line, _ in locations]
        for message, locations in draft_locations.items()
        if len(locations) > 1
    }
    cross = {
        message: {
            "draft_lines": [
                line for line, _ in draft_locations[message]
            ],
            "approved_lines": [
                line for line, _ in approved_locations[message]
            ],
        }
        for message in draft_locations
        if message in approved_locations
    }

    return internal, cross


def _print_distribution(title: str, distribution: Counter) -> None:
    print(f"\n{title}:")
    for value, count in sorted(distribution.items()):
        print(f"{value}: {count}")


def print_audit_report(result: dict[str, Any]) -> None:
    print("Draft Dataset Quality & Validation Audit")
    print("=" * 40)
    print(f"Draft file: {result['drafts_path']}")
    print(f"Approved file: {result['approved_path']}")
    print(f"Total records: {result['total_records']}")
    print(f"Valid records: {result['valid_records']}")
    print(f"Invalid records: {result['invalid_records']}")

    print("\nErrors grouped by category:")
    if result["errors_by_category"]:
        for category, errors in sorted(
            result["errors_by_category"].items()
        ):
            print(f"{category}: {len(errors)}")
            for line_number, message in errors:
                location = (
                    f"Line {line_number}: "
                    if line_number > 0
                    else ""
                )
                print(f"- {location}{message}")
    else:
        print("None")

    _print_distribution(
        "Intent Distribution",
        result["intent_distribution"],
    )
    _print_distribution(
        "Language Distribution",
        result["language_distribution"],
    )
    _print_distribution(
        "Split Distribution",
        result["split_distribution"],
    )
    _print_distribution(
        "Comparison Type Distribution",
        result["comparison_distribution"],
    )

    counts = result["duplicate_counts"]
    print("\nDuplicate Counts:")
    print(f"Duplicate IDs: {counts['duplicate_ids']}")
    print(
        "Duplicate ID records: "
        f"{counts['duplicate_id_records']}"
    )
    print(
        "Internal duplicate message groups: "
        f"{counts['internal_duplicate_groups']}"
    )
    print(
        "Internal duplicate records: "
        f"{counts['internal_duplicate_records']}"
    )
    print(
        "Approved duplicate message groups: "
        f"{counts['approved_duplicate_groups']}"
    )
    print(
        "Approved duplicate records: "
        f"{counts['approved_duplicate_records']}"
    )
    print(
        "Train/validation leakage groups: "
        f"{counts['train_validation_leakage_groups']}"
    )
    print(
        "Train/validation leakage records: "
        f"{counts['train_validation_leakage_records']}"
    )

    print(f"\nFinal status: {result['status']}")


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(
        description="Audit generated draft dataset quality."
    )
    parser.add_argument(
        "--drafts",
        type=Path,
        default=DRAFTS_PATH,
        help="Draft JSONL file.",
    )
    parser.add_argument(
        "--approved",
        type=Path,
        default=DATASET_PATH,
        help="Approved JSONL file.",
    )
    args = parser.parse_args()

    result = audit_drafts(args.drafts, args.approved)
    print_audit_report(result)

    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
