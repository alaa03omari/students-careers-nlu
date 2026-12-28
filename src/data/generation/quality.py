import json
import re
import unicodedata
from .config import (
    INTENTS,
    SLOTS,
    LANGUAGE_COUNTS,
)
from .ordinary_sources import ordinary_source_paths
from ..normalization import normalize_text

ARABIZI_MARKERS = {
    "shu", "shoo", "el", "al", "ben", "bin",
    "wala", "walla", "biddi", "beddi",
    "addeish", "addeesh", "ay", "takhasos",
    "takhasus", "feeh", "fi", "aktar",
    "bel", "bil", "ordoni", "ordon",
    "a7san", "a7la", "3ashan", "3ala",
    "3am", "keef", "wen", "emta",
    "ma", "ma3", "mish", "mesh",
}


def validate_arabizi(text: str) -> list[str]:
    errors = []

    if re.search(r"[\u0600-\u06FF]", text):
        errors.append("Arabizi must not contain Arabic script.")
        return errors

    if not re.search(r"[a-zA-Z]", text):
        errors.append("Arabizi must contain Latin letters.")
        return errors

    words = set(re.findall(r"[a-zA-Z0-9']+", text.lower()))

    arabizi_words = words.intersection(ARABIZI_MARKERS)

    if len(arabizi_words) < 2:
        errors.append(
            "Arabizi must contain at least two recognizable "
            "Arabic transliteration markers."
        )

    return errors

def validate_jordanian_arabic(text: str) -> list[str]:
    errors = []

    forbidden_patterns = [
        (r"\bشنو\b", "Non-Jordanian expression: شنو."),
        (r"\bشن\b", "Non-Jordanian expression: شن."),
        (r"شن\s+هيك", "Unnatural expression: شن هيك."),
        (r"قديش\s+بدي\s+أعرف", "Unnatural Jordanian phrasing."),
        (r"وين\s+ما\s+بتفرق", "Unnatural Jordanian phrasing."),
    ]

    for pattern, message in forbidden_patterns:
        if re.search(pattern, text):
            errors.append(message)

    return errors


def validate_formal_arabic(text: str) -> list[str]:
    """Apply limited heuristic checks for obvious Jordanian expressions."""
    errors = []

    forbidden_patterns = [
        (r"\bشو\b", "Formal Arabic must not contain Jordanian expression: شو."),
        (r"\bبدي\b", "Formal Arabic must not contain Jordanian expression: بدي."),
        (r"\bقديش\b", "Formal Arabic must not contain Jordanian expression: قديش."),
        (r"\bوين\b", "Formal Arabic must not contain Jordanian expression: وين."),
    ]

    for pattern, message in forbidden_patterns:
        if re.search(pattern, text):
            errors.append(message)

    return errors


def validate_code_switching(text: str) -> list[str]:
    errors = []

    has_arabic = bool(
        re.search(r"[\u0600-\u06FF]", text)
    )

    has_english = bool(
        re.search(r"[a-zA-Z]{2,}", text)
    )

    if not has_arabic:
        errors.append(
            "Code-switching must contain Arabic script."
        )

    if not has_english:
        errors.append(
            "Code-switching must contain English words."
        )

    return errors


def validate_english(text: str) -> list[str]:
    """Apply a limited heuristic check for Arabic script in English text."""
    errors = []

    if re.search(r"[\u0600-\u06FF]", text):
        errors.append("English must not contain Arabic script.")

    return errors


def _extract_arabic_choice_entities(text: str) -> list[str]:
    match = re.search(
        r"\bأي\s+(?:تخصص|قطاع)\s+(?:أفضل|أحسن)\b"
        r"(?P<first>[^؟?!]{1,60}?)(?:\s+أو\s+)"
        r"(?P<second>[^؟?!]{1,60})",
        text,
        re.IGNORECASE,
    )

    if match is None:
        return []

    entities = []

    for group in ("first", "second"):
        entity = normalize_text(match.group(group)).strip()

        while entity and unicodedata.category(entity[0])[0] not in {"L", "N"}:
            entity = entity[1:].strip()

        while entity and unicodedata.category(entity[-1])[0] not in {"L", "N"}:
            entity = entity[:-1].strip()

        entities.append(entity)

    if not all(
        any(
            unicodedata.category(char)[0] in {"L", "N"}
            for char in entity
        )
        for entity in entities
    ):
        return []

    return entities


def validate_direct_comparison(text: str) -> list[str]:
    errors = []

    comparison_patterns = [
        # Arabic: explicit comparison
        r"الفرق\s+بين",
        r"شو\s+الفرق",
        r"ما\s+الفرق",
        r"الاختلاف\s+بين",
        r"ما\s+أوجه\s+الاختلاف",
        r"ما\s+المزايا\s+والعيوب",
        r"مقارنة\s+بين",
        r"مقارنة\s+.{1,100}\s+(?:ب|مع)",
        r"قارن\w*\s+بين",
        r"أي(?:هما|هم)\s+.{1,60}(?:أفضل|أحسن)",

        # Arabic: verbs expressing a difference
        r"يختلف\w*\s+.{1,100}\s+عن",
        r"تختلف\w*\s+.{1,100}\s+عن",
        r"بتميز\w*\s+.{1,100}\s+عن",
        r"بتفرق\w*\s+.{1,100}\s+عن",

        # Arabic: choosing between two options
        r"أقرر\s+بين",
        r"اقرر\s+بين",
        r"الاختيار\s+بين",

        # English
        r"\bdifferences?\s+between\b",
        r"\bdiffer(?:s|ent)?\s+.{1,100}\s+from\b",
        r"\bcompare\b.{1,100}\b(?:and|with|to)\b",
        r"\bcompared\s+(?:with|to)\b",
        r"\bcomparison\s+between\b",
        r"\bvs\.?\b",
        r"\bwhich\b.{1,100}\bbetter\b.{1,100}\bor\b",

        # Arabizi
        r"\bel\s+fare2\s+ben\b",
        r"\bshu\s+el\s+fare2\b",
        r"\ba2aren\s+ben\b",
        r"\bmoqaraneh\b",
    ]

    has_choice_entities = bool(_extract_arabic_choice_entities(text))

    if not has_choice_entities and not any(
        re.search(pattern, text, re.IGNORECASE)
        for pattern in comparison_patterns
    ):
        errors.append(
            "Message does not contain a recognizable "
            "direct comparison expression."
        )

    return errors

def load_existing_messages() -> set[str]:
    """Load messages only from independently provisioned non-test sources."""

    existing_messages = set()

    for file_path, _ in ordinary_source_paths():
        with file_path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue

                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"Invalid JSON in {file_path}, line {line_number}"
                    ) from error

                if not isinstance(record, dict):
                    raise ValueError(
                        f"Invalid JSON record in {file_path}, "
                        f"line {line_number}: expected an object."
                    )

                split = record.get("split")
                if not isinstance(split, str) or split not in {"train", "validation"}:
                    raise ValueError(
                        f"Unsupported split in {file_path}, line {line_number}"
                    )

                message = (
                    record.get("normalized_text")
                    or record.get("text")
                )

                if not isinstance(message, str) or not message.strip():
                    raise ValueError(
                        f"Missing message in {file_path}, line {line_number}"
                    )
                normalized = normalize_text(message).casefold()
                existing_messages.add(normalized)

    return existing_messages


def validate_generated_batch(
    examples: list[dict],
    expected_intent: str,
    expected_language: str,
    expected_count: int,
    existing_messages: set[str] | None = None,
    comparison_type: str | None = None,
) -> list[str]:

    errors = []

    if len(examples) != expected_count:
        errors.append(
            f"Expected {expected_count} examples, got {len(examples)}."
        )

    existing_messages = existing_messages or set()
    seen_messages = set()

    for index, example in enumerate(examples, start=1):
        prefix = f"Example {index}"

        if not isinstance(example, dict):
            errors.append(f"{prefix}: Must be a JSON object.")
            continue

        text = example.get("text")
        intent = example.get("intent")
        language = example.get("language")
        slots = example.get("slots")

        if not isinstance(text, str) or not text.strip():
            errors.append(f"{prefix}: Invalid text.")
            continue

        normalized_message = normalize_text(text).casefold()

        if normalized_message in seen_messages:
            errors.append(f"{prefix}: Duplicate message in batch.")

        if normalized_message in existing_messages:
            errors.append(
                f"{prefix}: Message already exists in dataset or drafts."
            )

        seen_messages.add(normalized_message)

        if intent not in INTENTS:
            errors.append(f"{prefix}: Unsupported intent: {intent}.")
        elif intent != expected_intent:
            errors.append(
                f"{prefix}: Expected intent {expected_intent}, got {intent}."
            )

        if not isinstance(language, str) or language not in LANGUAGE_COUNTS:
            errors.append(f"{prefix}: Unsupported language: {language}.")
        elif language != expected_language:
            errors.append(
                f"{prefix}: Expected language {expected_language}, got {language}."
            )

        language_validators = {
            "arabizi": validate_arabizi,
            "jordanian_arabic": validate_jordanian_arabic,
            "formal_arabic": validate_formal_arabic,
            "code_switching": validate_code_switching,
            "english": validate_english,
        }

        validator = (
            language_validators.get(expected_language)
            if isinstance(expected_language, str)
            else None
        )

        if validator:
            for error in validator(text):
                errors.append(f"{prefix}: {error}")

        if not isinstance(slots, list):
            errors.append(f"{prefix}: Slots must be a list.")
            continue

        comparable_entities = []


        for slot_index, slot in enumerate(slots, start=1):
            slot_prefix = f"{prefix}, slot {slot_index}"

            if not isinstance(slot, dict):
                errors.append(f"{slot_prefix}: Must be an object.")
                continue

            name = slot.get("name")
            value = slot.get("value")

            if name not in SLOTS:
                errors.append(f"{slot_prefix}: Unsupported slot: {name}.")
                continue

            if not isinstance(value, str) or not value.strip():
                errors.append(f"{slot_prefix}: Invalid slot value.")
                continue

            if value not in text:
                errors.append(
                    f"{slot_prefix}: Value '{value}' not found in text."
                )
                continue

            if name in {"major", "job_title", "industry"}:
                comparable_entities.append(value.strip().casefold())

        if expected_intent == "compare_paths":
            for error in validate_direct_comparison(text):
                errors.append(f"{prefix}: {error}")
            extracted_entities = _extract_arabic_choice_entities(text)
            slot_values = {
                name: [
                    slot["value"].strip().casefold()
                    for slot in slots
                    if isinstance(slot, dict)
                    and slot.get("name") == name
                    and isinstance(slot.get("value"), str)
                ]
                for name in ("major", "job_title", "industry")
            }

            requirements = {
                "major_major": {
                    "required": {"major": 2},
                    "forbidden": {"job_title", "industry"},
                },
                "job_job": {
                    "required": {"job_title": 2},
                    "forbidden": {"major", "industry"},
                },
                "major_job": {
                    "required": {"major": 1, "job_title": 1},
                    "forbidden": {"industry"},
                },
                "industry_industry": {
                    "required": {"industry": 2},
                    "forbidden": {"major", "job_title"},
                },
                "industry_job": {
                    "required": {"industry": 1, "job_title": 1},
                    "forbidden": {"major"},
                },
                "industry_major": {
                    "required": {"industry": 1, "major": 1},
                    "forbidden": {"job_title"},
                },
            }

            if comparison_type not in requirements:
                errors.append(
                    f"{prefix}: Unsupported or missing comparison_type: "
                    f"{comparison_type}."
                )
            else:
                rule = requirements[comparison_type]

                for slot_name, minimum in rule["required"].items():
                    distinct = set(slot_values[slot_name])
                    if len(distinct) < minimum:
                        errors.append(
                            f"{prefix}: {comparison_type} requires at least "
                            f"{minimum} distinct {slot_name} value(s)."
                        )

                if extracted_entities:
                    alternatives = [
                        normalize_text(value).strip().casefold()
                        for value in extracted_entities
                    ]
                    required_slot_names = [
                        slot_name
                        for slot_name, minimum in rule["required"].items()
                        for _ in range(minimum)
                    ]
                    valid_mappings = []
                    for permutation in (
                        (alternatives[0], alternatives[1]),
                        (alternatives[1], alternatives[0]),
                    ):
                        valid_mappings.append(
                            [
                                (slot_name, permutation[index])
                                for index, slot_name in enumerate(
                                    required_slot_names
                                )
                            ]
                        )

                    slot_indices = {}
                    actual_mapping = []
                    valid_counts = all(
                        len(slot_values[slot_name]) == minimum
                        for slot_name, minimum in rule["required"].items()
                    )

                    if valid_counts:
                        for slot_name in required_slot_names:
                            slot_index = slot_indices.get(slot_name, 0)
                            actual_mapping.append(
                                (
                                    slot_name,
                                    normalize_text(
                                        slot_values[slot_name][slot_index]
                                    ).strip().casefold(),
                                )
                            )
                            slot_indices[slot_name] = slot_index + 1

                    if (
                        not valid_counts
                        or not any(
                            sorted(actual_mapping) == sorted(mapping)
                            for mapping in valid_mappings
                        )
                    ):
                        errors.append(
                            f"{prefix}: {comparison_type} slot values "
                            "must correspond to the two comparison "
                            "alternatives."
                        )

                for slot_name in rule["forbidden"]:
                    if slot_values[slot_name]:
                        errors.append(
                            f"{prefix}: {comparison_type} must not contain "
                            f"{slot_name} slots."
                        )

    return errors
