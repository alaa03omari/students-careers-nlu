from pathlib import Path


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "dataset.jsonl"
DRAFTS_PATH = PROJECT_ROOT / "data" / "drafts" / "generated_drafts.jsonl"
TEST_CANDIDATES_PATH = PROJECT_ROOT / "data" / "test" / "test_candidates.jsonl"
TEST_REVIEWS_PATH = PROJECT_ROOT / "data" / "test" / "test_review.jsonl"
PROTECTED_TEST_PATH = PROJECT_ROOT / "data" / "test" / "protected_test.jsonl"
TEST_MANIFEST_PATH = (
    PROJECT_ROOT / "data" / "test" / "protected_test_manifest.json"
)


# Dataset configuration
TOTAL_RECORDS = 2016
RECORDS_PER_INTENT = 168

INTENTS = [
    "compare_paths",
    "ask_admission_score",
    "ask_salary",
    "ask_university_info",
    "ask_tuition_fees",
    "ask_scholarship",
    "ask_job_requirements",
    "ask_career_path",
    "ask_university_location",
    "ask_major_courses",
    "ask_job_opportunities",
    "out_of_scope",
]


# Slot configuration
SLOTS = [
    "major",
    "university",
    "city",
    "job_title",
    "degree_level",
    "admission_year",
    "country",
    "industry",
]


# Language distribution per intent
LANGUAGE_COUNTS = {
    "jordanian_arabic": 67,
    "formal_arabic": 34,
    "code_switching": 34,
    "arabizi": 17,
    "english": 16,
}


# Split distribution per intent and language
SPLIT_COUNTS = {
    "jordanian_arabic": {
        "train": 47,
        "validation": 10,
        "test": 10,
    },
    "formal_arabic": {
        "train": 24,
        "validation": 5,
        "test": 5,
    },
    "code_switching": {
        "train": 24,
        "validation": 5,
        "test": 5,
    },
    "arabizi": {
        "train": 12,
        "validation": 2,
        "test": 3,
    },
    "english": {
        "train": 10,
        "validation": 3,
        "test": 3,
    },
}


# compare_paths targets.
# Each comparison type has a target count per split.
# Language allocation is explicit in COMPARISON_LANGUAGE_COUNTS.
#
# Test targets are for the independently curated test set.
# The generation pipeline must never generate test records.
#
# Existing 60 approved major_major records remain in train.
COMPARISON_COUNTS = {
    "major_major": {
        "train": 60,
        "validation": 9,
        "test": 1,
    },
    "job_job": {
        "train": 12,
        "validation": 3,
        "test": 5,
    },
    "major_job": {
        "train": 12,
        "validation": 3,
        "test": 5,
    },
    "industry_industry": {
        "train": 12,
        "validation": 3,
        "test": 5,
    },
    "industry_job": {
        "train": 11,
        "validation": 3,
        "test": 5,
    },
    "industry_major": {
        "train": 10,
        "validation": 4,
        "test": 5,
    },
}


# Explicit language targets for compare_paths.
# These preserve the approved major_major allocation and the existing
# industry records while retaining the configured comparison totals.
COMPARISON_LANGUAGE_COUNTS = {
    "major_major": {
        "train": {
            "jordanian_arabic": 24,
            "formal_arabic": 12,
            "code_switching": 12,
            "arabizi": 6,
            "english": 6,
        },
        "validation": {
            "jordanian_arabic": 4,
            "formal_arabic": 2,
            "code_switching": 1,
            "arabizi": 1,
            "english": 1,
        },
        "test": {
            "jordanian_arabic": 1,
            "formal_arabic": 0,
            "code_switching": 0,
            "arabizi": 0,
            "english": 0,
        },
    },
    "job_job": {
        "train": {
            "jordanian_arabic": 5,
            "formal_arabic": 3,
            "code_switching": 2,
            "arabizi": 1,
            "english": 1,
        },
        "validation": {
            "jordanian_arabic": 1,
            "formal_arabic": 1,
            "code_switching": 1,
            "arabizi": 0,
            "english": 0,
        },
        "test": {
            "jordanian_arabic": 2,
            "formal_arabic": 1,
            "code_switching": 1,
            "arabizi": 0,
            "english": 1,
        },
    },
    "major_job": {
        "train": {
            "jordanian_arabic": 5,
            "formal_arabic": 3,
            "code_switching": 2,
            "arabizi": 1,
            "english": 1,
        },
        "validation": {
            "jordanian_arabic": 1,
            "formal_arabic": 1,
            "code_switching": 1,
            "arabizi": 0,
            "english": 0,
        },
        "test": {
            "jordanian_arabic": 2,
            "formal_arabic": 1,
            "code_switching": 1,
            "arabizi": 0,
            "english": 1,
        },
    },
    "industry_industry": {
        "train": {
            "jordanian_arabic": 5,
            "formal_arabic": 3,
            "code_switching": 2,
            "arabizi": 1,
            "english": 1,
        },
        "validation": {
            "jordanian_arabic": 1,
            "formal_arabic": 1,
            "code_switching": 1,
            "arabizi": 0,
            "english": 0,
        },
        "test": {
            "jordanian_arabic": 2,
            "formal_arabic": 0,
            "code_switching": 1,
            "arabizi": 1,
            "english": 1,
        },
    },
    "industry_job": {
        "train": {
            "jordanian_arabic": 5,
            "formal_arabic": 2,
            "code_switching": 2,
            "arabizi": 1,
            "english": 1,
        },
        "validation": {
            "jordanian_arabic": 1,
            "formal_arabic": 1,
            "code_switching": 1,
            "arabizi": 0,
            "english": 0,
        },
        "test": {
            "jordanian_arabic": 1,
            "formal_arabic": 0,
            "code_switching": 1,
            "arabizi": 2,
            "english": 1,
        },
    },
    "industry_major": {
        "train": {
            "jordanian_arabic": 4,
            "formal_arabic": 2,
            "code_switching": 2,
            "arabizi": 1,
            "english": 1,
        },
        "validation": {
            "jordanian_arabic": 2,
            "formal_arabic": 1,
            "code_switching": 1,
            "arabizi": 0,
            "english": 0,
        },
        "test": {
            "jordanian_arabic": 1,
            "formal_arabic": 0,
            "code_switching": 2,
            "arabizi": 2,
            "english": 0,
        },
    },
}


def validate_comparison_language_counts() -> None:
    if set(COMPARISON_LANGUAGE_COUNTS) != set(COMPARISON_COUNTS):
        raise ValueError(
            "COMPARISON_LANGUAGE_COUNTS comparison types must match "
            "COMPARISON_COUNTS."
        )

    for comparison_type, split_targets in COMPARISON_COUNTS.items():
        language_splits = COMPARISON_LANGUAGE_COUNTS[comparison_type]

        if set(language_splits) != set(split_targets):
            raise ValueError(
                f"Split keys do not match for {comparison_type}."
            )

        for split, target in split_targets.items():
            allocation = language_splits[split]

            if set(allocation) != set(LANGUAGE_COUNTS):
                raise ValueError(
                    f"Language keys do not match for "
                    f"{comparison_type}/{split}."
                )

            if sum(allocation.values()) != target:
                raise ValueError(
                    f"{comparison_type}/{split} language allocation "
                    f"sums to {sum(allocation.values())}, expected "
                    f"{target}."
                )


validate_comparison_language_counts()


# Generation configuration
GENERATION_BATCH_SIZE = 5
MAX_GENERATION_ATTEMPTS = 5

OLLAMA_MODEL = "qwen3.5:4b"
OLLAMA_BASE_URL = "http://localhost:11434"


# Review policy
REQUIRE_HUMAN_REVIEW = True