import json
from enum import Enum
from pathlib import Path
from os import PathLike

from pydantic import (
    BaseModel,
    Field,
    ConfigDict,
    field_validator,
    model_validator,
    ValidationError,
)

if __package__:
    from .normalization import normalize_text
else:
    from normalization import normalize_text

# For collecting statistics about the dataset
from collections import Counter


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

class Slot(BaseModel):

    name: SlotType
    value: str = Field(min_length=1)
    start: int = Field(ge=0)
    end: int = Field(gt=0)

    model_config = ConfigDict(extra="forbid")

    @field_validator("value")
    @classmethod
    def validate_slot_value(cls, value):
        if not value.strip():
            raise ValueError("Slot value cannot be empty or whitespace only")

        return value

class DatasetRecord(BaseModel):

    id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    normalized_text: str = Field(min_length=1)
    language: LanguageType
    intent: IntentType
    slots: list[Slot] = Field(default_factory=list)
    split: SplitType
    model_config = ConfigDict(extra="forbid")

    @field_validator("id", "text", "normalized_text")
    @classmethod
    def validate_non_empty_strings(cls, value):
        if not value.strip():
            raise ValueError("This field cannot be empty or whitespace only")

        return value

    @model_validator(mode="after")
    def validate_normalized_text(self):
        expected = normalize_text(self.text)

        if self.normalized_text != expected:
                raise ValueError(
                    "normalized_text does not match normalized original text"
                )

        return self

    @model_validator(mode="after")
    def validate_slot_offsets(self):
        for slot in self.slots:
            if slot.start >= slot.end:
                raise ValueError(
                f"Invalid offsets for slot: {slot.name.value}"
                    )

            if slot.end > len(self.normalized_text):
                raise ValueError(
                f"Slot end exceeds text length: {slot.name.value}"
                    )

            extracted_value = self.normalized_text[slot.start:slot.end]

            if extracted_value != slot.value:
                raise ValueError(
                f"Slot value does not match text at offsets: {slot.name.value}"
                )

        return self


# read then convert JSONL File → Python List[Dictionary]
def load_dataset(file_path: str | PathLike[str]):
    records = []

    with open(file_path, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                record = json.loads(line)
                records.append(record)

    return records

# Transform JSON records into DatasetRecord objects and validate the records
def validate_records(records):
    validated_records = []
    errors = []

    for record in records:
        if not isinstance(record, dict):
            errors.append({
                "record_id": "UNKNOWN",
                "error": "Record must be a JSON object"
            })
            continue

        try:
            validated_record = DatasetRecord.model_validate(record)
            validated_records.append(validated_record)

        except ValidationError as error:
            errors.append({
                "record_id": record.get("id", "UNKNOWN"),
                "error": str(error)
            })

    return validated_records, errors

def check_duplicate_ids(records):
    seen_ids = set()
    duplicates = []

    for record in records:
        if not isinstance(record, dict):
            continue

        record_id = record.get("id")

        if not isinstance(record_id, str) or not record_id.strip():
            continue

        if record_id in seen_ids:
            duplicates.append(record_id)
        else:
            seen_ids.add(record_id)

    return duplicates

def check_duplicate_messages(records):
    seen_messages = set()
    duplicates = []

    for record in records:
        if not isinstance(record, dict):
            continue

        message = record.get("normalized_text")
        if not isinstance(message, str):
            continue

        message = message.strip()

        if not message:
            continue

        if message in seen_messages:
            duplicates.append(record.get("id", "UNKNOWN"))
        else:
            seen_messages.add(message)

    return duplicates

def check_split_leakage(records):
    messages_by_split = {
        "train": set(),
        "validation": set(),
        "test": set()
    }

    leakage = []

    for record in records:
        if not isinstance(record, dict):
            continue

        message = record.get("normalized_text")
        if not isinstance(message, str):
            continue

        message = message.strip()
        split = record.get("split")

        if (
            not message
            or not isinstance(split, str)
            or split not in messages_by_split
        ):
            continue

        for other_split, messages in messages_by_split.items():
            if other_split != split and message in messages:
                leakage.append({
                    "id": record.get("id", "UNKNOWN"),
                    "split": split,
                    "duplicate_in": other_split
                })

        messages_by_split[split].add(message)

    return leakage

def show_intent_statistics(records):
    intent_counts = Counter(record.intent.value for record in records)

    print("\nIntent Distribution:")
    for intent, count in sorted(intent_counts.items()):
        print(f"{intent}: {count}")

def show_language_statistics(records):
    language_counts = Counter(record.language.value for record in records)

    print("\nLanguage Distribution:")
    for language, count in sorted(language_counts.items()):
        print(f"{language}: {count}")


def main():
    file_path = Path("data/raw/dataset.jsonl")

    records = load_dataset(file_path)
    validated_records, errors = validate_records(records)

    print(f"Total records: {len(records)}")
    print(f"Valid records: {len(validated_records)}")
    print(f"Invalid records: {len(errors)}")

    for error in errors:
        print(error)

    # Duplicate IDs Check

    duplicates = check_duplicate_ids(records)

    print(f"Duplicate IDs: {len(duplicates)}")

    for duplicate in duplicates:
        print(f"Duplicate ID found: {duplicate}")

    # Duplicate Messages Check

    duplicate_messages = check_duplicate_messages(records)

    print(f"Duplicate messages: {len(duplicate_messages)}")

    for record_id in duplicate_messages:
        print(f"Duplicate message found in record: {record_id}")

    if validated_records:
        show_intent_statistics(validated_records)
        show_language_statistics(validated_records)
        show_split_statistics(validated_records)
    else:
        print("\nNo valid records available for statistics.")

    # Split Leaks Check

    split_leaks = check_split_leakage(records)

    print(f"Split leaks: {len(split_leaks)}")

    for leak in split_leaks:
        print(f"Split leak found in record: {leak['id']} (in {leak['split']}, also in {leak['duplicate_in']})")



def show_split_statistics(records):
    split_counts = Counter(record.split.value for record in records)

    print("\nSplit Distribution:")
    for split, count in sorted(split_counts.items()):
        print(f"{split}: {count}")


if __name__ == "__main__":
    main()