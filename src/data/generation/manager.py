import json
from collections import Counter

from .config import (
    INTENTS,
    SPLIT_COUNTS,
    COMPARISON_COUNTS,
    COMPARISON_LANGUAGE_COUNTS,
    DATASET_PATH,
    DRAFTS_PATH,
    PROTECTED_TEST_PATH,
    TEST_MANIFEST_PATH,
)


COMPARABLE_SLOTS = {"major", "job_title", "industry"}

COMPARISON_TYPE_BY_PAIR = {
    frozenset({"major"}): "major_major",
    frozenset({"job_title"}): "job_job",
    frozenset({"industry"}): "industry_industry",
    frozenset({"major", "job_title"}): "major_job",
    frozenset({"industry", "job_title"}): "industry_job",
    frozenset({"industry", "major"}): "industry_major",
}


def classify_comparison_type(record: dict) -> str:
    """Classify a comparison using distinct annotated entity values."""

    slots = record.get("slots", [])

    entities = {
        slot_name: {
            slot["value"].strip().casefold()
            for slot in slots
            if isinstance(slot, dict)
            and slot.get("name") == slot_name
            and isinstance(slot.get("value"), str)
            and slot["value"].strip()
        }
        for slot_name in COMPARABLE_SLOTS
    }

    active_types = {
        name
        for name, values in entities.items()
        if values
    }

    if not active_types:
        raise ValueError(
            f"No comparable entities in record: {record.get('id', 'unknown')}"
        )

    if len(active_types) > 2:
        raise ValueError(
            f"More than two entity categories in record: "
            f"{record.get('id', 'unknown')}"
        )

    if len(active_types) == 1:
        only_type = next(iter(active_types))
        if len(entities[only_type]) < 2:
            raise ValueError(
                f"Comparison needs two distinct entities: "
                f"{record.get('id', 'unknown')}"
            )

    pair = frozenset(active_types)

    try:
        return COMPARISON_TYPE_BY_PAIR[pair]
    except KeyError as error:
        raise ValueError(
            f"Unsupported comparison type in record: "
            f"{record.get('id', 'unknown')}"
        ) from error


def _read_jsonl(path, source_name: str):
    if not path.exists():
        return

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON in {path}, line {line_number}"
                ) from error

            if not isinstance(record, dict):
                raise ValueError(
                    f"Invalid record in {path}, line {line_number}"
                )

            yield record, line_number


def load_existing_counts() -> Counter:
    """Count approved records and drafts together for capacity planning."""

    counts = Counter()

    for path, source_name in (
        (DATASET_PATH, "approved"),
        (DRAFTS_PATH, "draft"),
    ):
        for record, line_number in _read_jsonl(path, source_name):
            required = ("intent", "language", "split")

            if not all(field in record for field in required):
                raise ValueError(
                    f"{source_name} record at line {line_number} "
                    "is missing intent, language, or split."
                )

            intent = record["intent"]
            language = record["language"]
            split = record["split"]

            if not isinstance(intent, str) or intent not in INTENTS:
                raise ValueError(
                    f"Unsupported intent in {source_name} record "
                    f"at line {line_number}: {intent}"
                )

            if (
                not isinstance(language, str)
                or language not in SPLIT_COUNTS
            ):
                raise ValueError(
                    f"Unsupported language in {source_name} record "
                    f"at line {line_number}: {language}"
                )

            if (
                not isinstance(split, str)
                or split not in {"train", "validation", "test"}
            ):
                raise ValueError(
                    f"Unsupported split in {source_name} record "
                    f"at line {line_number}: {split}"
                )

            if source_name == "draft" and split == "test":
                raise ValueError(
                    f"Draft line {line_number} belongs to protected test."
                )

            key = (intent, language, split)

            if intent == "compare_paths":
                comparison_type = classify_comparison_type(record)
                key += (comparison_type,)

            counts[key] += 1

    return counts


def allocate_language_targets(
    comparison_type: str,
    split: str,
) -> dict[str, int]:
    """Return the explicit language allocation for a comparison target."""

    try:
        allocation = COMPARISON_LANGUAGE_COUNTS[
            comparison_type
        ][split]
    except KeyError as error:
        raise ValueError(
            f"Missing language allocation for "
            f"{comparison_type}/{split}."
        ) from error

    if sum(allocation.values()) != COMPARISON_COUNTS[
        comparison_type
    ][split]:
        raise ValueError(
            f"{comparison_type}/{split} language allocation "
            f"does not match COMPARISON_COUNTS."
        )

    return dict(allocation)


def calculate_generation_plan() -> list[dict]:
    existing_counts = load_existing_counts()
    plan = []

    # Preserve the existing major_major train allocation.
    # Do not generate more major_major train records automatically.
    for comparison_type, split_targets in COMPARISON_COUNTS.items():
        for split, target_count in split_targets.items():
            if comparison_type == "major_major" and split == "train":
                continue

            if split == "test":
                continue

            language_targets = allocate_language_targets(
                comparison_type,
                split,
            )

            for language, target in language_targets.items():
                key = (
                    "compare_paths",
                    language,
                    split,
                    comparison_type,
                )

                current = existing_counts[key]
                missing = max(0, target - current)

                if missing:
                    plan.append({
                        "intent": "compare_paths",
                        "language": language,
                        "split": split,
                        "comparison_type": comparison_type,
                        "target": target,
                        "existing": current,
                        "missing": missing,
                    })

    for intent in INTENTS:
        if intent == "compare_paths":
            continue

        for language, split_targets in SPLIT_COUNTS.items():
            for split, target in split_targets.items():
                if split == "test":
                    continue

                key = (intent, language, split)
                current = existing_counts[key]
                missing = max(0, target - current)

                if missing:
                    plan.append({
                        "intent": intent,
                        "language": language,
                        "split": split,
                        "target": target,
                        "existing": current,
                        "missing": missing,
                    })

    return plan


def _protected_test_manifest_status() -> str:
    if not TEST_MANIFEST_PATH.exists():
        return "MISSING"

    try:
        manifest = json.loads(
            TEST_MANIFEST_PATH.read_text(encoding="utf-8")
        )
        if not isinstance(manifest, dict):
            return "INVALID"

        status = manifest.get("status")
        if status not in {"PASS", "INCOMPLETE", "FAILED"}:
            return "INVALID"

        return status
    except (OSError, json.JSONDecodeError):
        return "INVALID"


def calculate_test_set_status() -> dict:
    existing_counts = Counter()
    manifest_status = _protected_test_manifest_status()

    if manifest_status == "PASS" and PROTECTED_TEST_PATH.exists():
        for record, line_number in _read_jsonl(
            PROTECTED_TEST_PATH,
            "protected_test",
        ):
            intent = record.get("intent")
            language = record.get("language")

            if record.get("split") != "test":
                continue

            if not isinstance(intent, str) or intent not in INTENTS:
                raise ValueError(
                    "Unsupported intent in approved test record "
                    f"at line {line_number}: {intent}"
                )

            if (
                not isinstance(language, str)
                or language not in SPLIT_COUNTS
            ):
                raise ValueError(
                    "Unsupported language in approved test record "
                    f"at line {line_number}: {language}"
                )

            existing_counts[(intent, language)] += 1

    target = (
        sum(counts["test"] for counts in SPLIT_COUNTS.values())
        * len(INTENTS)
    )

    existing = sum(existing_counts.values())

    return {
        "target": target,
        "existing": existing,
        "missing": max(0, target - existing),
        "manifest_status": manifest_status,
    }


def print_generation_plan() -> None:
    plan = calculate_generation_plan()
    test_status = calculate_test_set_status()

    total_missing = sum(item["missing"] for item in plan)

    print(f"Generation tasks: {len(plan)}")
    print(f"Train + Validation missing: {total_missing}")

    print("\nGeneration Plan:")

    for item in plan:
        comparison_type = item.get("comparison_type")

        if comparison_type:
            print(
                f"{item['intent']} | {comparison_type} | "
                f"{item['language']} | {item['split']} | "
                f"Target: {item['target']} | "
                f"Existing: {item['existing']} | "
                f"Missing: {item['missing']}"
            )
        else:
            print(
                f"{item['intent']} | {item['language']} | "
                f"{item['split']} | Target: {item['target']} | "
                f"Existing: {item['existing']} | "
                f"Missing: {item['missing']}"
            )

    print("\nProtected Test Set:")
    print(f"Manifest status: {test_status['manifest_status']}")
    print(f"Target: {test_status['target']}")
    print(f"Existing: {test_status['existing']}")
    print(f"Missing: {test_status['missing']}")


if __name__ == "__main__":
    print_generation_plan()
