
"""Create a stratified semantic-review sample from generated drafts."""

import json
import random
from collections import defaultdict
from pathlib import Path

from src.data.generation.manager import classify_comparison_type


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DRAFTS_PATH = (
    PROJECT_ROOT / "data" / "drafts" / "generated_drafts.jsonl"
)

REVIEW_DIR = PROJECT_ROOT / "data" / "review"
REVIEW_SAMPLE_PATH = REVIEW_DIR / "review_sample.jsonl"

SAMPLE_SIZE = 125
RANDOM_SEED = 42


def load_drafts():
    """Load generated drafts with their source line numbers."""
    records = []

    with DRAFTS_PATH.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            record = json.loads(line)

            records.append({
                "source_line": line_number,
                "record": record,
            })

    return records


def get_stratum_key(record):
    """Return the intent, language, and comparison type for a record."""
    intent = record["intent"]
    language = record["language"]

    if intent == "compare_paths":
        comparison_type = classify_comparison_type(record)
    else:
        comparison_type = None

    return intent, language, comparison_type


def create_stratified_sample(records):
    """Select a reproducible, balanced sample across record strata."""
    groups = defaultdict(list)

    for item in records:
        key = get_stratum_key(item["record"])
        groups[key].append(item)

    if SAMPLE_SIZE > len(records):
        raise ValueError(
            f"Sample size {SAMPLE_SIZE} exceeds "
            f"available records {len(records)}."
        )

    rng = random.Random(RANDOM_SEED)

    # Shuffle records inside each group.
    for group_records in groups.values():
        rng.shuffle(group_records)

    # Select records in balanced rounds across groups.
    selected = []
    positions = {key: 0 for key in groups}

    ordered_keys = sorted(groups)

    while len(selected) < SAMPLE_SIZE:
        added_in_round = False

        for key in ordered_keys:
            position = positions[key]
            group_records = groups[key]

            if position < len(group_records):
                selected.append(group_records[position])
                positions[key] += 1
                added_in_round = True

                if len(selected) == SAMPLE_SIZE:
                    break

        if not added_in_round:
            raise RuntimeError("Unable to complete the requested sample.")

    return selected


def save_review_sample(sample):
    """Write the selected records as pending review items."""
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)

    if REVIEW_SAMPLE_PATH.exists():
        raise FileExistsError(
            f"{REVIEW_SAMPLE_PATH} already exists. "
            "Existing review data will not be overwritten."
        )

    with REVIEW_SAMPLE_PATH.open("w", encoding="utf-8") as file:
        for index, item in enumerate(sample, start=1):
            record = item["record"]

            review_item = {
                "review_id": f"RVW-{index:04d}",
                "source_file": "generated_drafts.jsonl",
                "source_line": item["source_line"],
                "stratum": {
                    "intent": record["intent"],
                    "language": record["language"],
                    "comparison_type": get_stratum_key(record)[2],
                },
                "record": record,
                "review": {
                    "status": "pending",

                    # Quality checks
                    "intent_correct": None,
                    "slots_correct": None,
                    "entity_boundaries_correct": None,
                    "language_correct": None,
                    "naturalness_ok": None,

                    # Human corrections
                    "corrected_intent": None,
                    "corrected_slots": None,

                    # Review documentation
                    "rejection_reason": None,
                    "reviewer_notes": "",
                },
            }

            file.write(
                json.dumps(review_item, ensure_ascii=False) + "\n"
            )


def main():
    """Load drafts, create a sample, and save it for review."""
    records = load_drafts()
    sample = create_stratified_sample(records)
    save_review_sample(sample)

    print("\nSemantic Review Sampling")
    print("=" * 40)
    print(f"Available drafts: {len(records)}")
    print(f"Selected records: {len(sample)}")
    print(f"Random seed: {RANDOM_SEED}")
    print(f"Output: {REVIEW_SAMPLE_PATH}")


if __name__ == "__main__":
    main()
