import json
from pathlib import Path

if __package__:
    from .normalization import normalize_text
    from .validate_dataset import DatasetRecord, Slot
else:
    from normalization import normalize_text
    from validate_dataset import DatasetRecord, Slot


def find_slot_offsets(normalized_text: str, slot_values: list[str]) -> list[dict]:
    slots = []
    occupied_ranges = []

    for value in slot_values:
        normalized_value = normalize_text(value)

        if not normalized_value:
            raise ValueError("Slot value cannot be empty")

        matches = []
        search_position = 0

        while True:
            start = normalized_text.find(normalized_value, search_position)

            if start == -1:
                break

            end = start + len(normalized_value)
            matches.append((start, end))
            search_position = start + 1

        if not matches:
            raise ValueError(
                f"Slot value not found in normalized text: {normalized_value}"
            )

        available_matches = [
            (start, end)
            for start, end in matches
            if not any(
                start < occupied_end and end > occupied_start
                for occupied_start, occupied_end in occupied_ranges
            )
        ]

        if len(available_matches) != 1:
            raise ValueError(
                f"Ambiguous slot value: {normalized_value}. "
                "Please review the annotation manually."
            )

        start, end = available_matches[0]

        slots.append({
            "value": normalized_value,
            "start": start,
            "end": end
        })

        occupied_ranges.append((start, end))

    return slots



def create_record(
    record_id: str,
    text: str,
    language: str,
    intent: str,
    slot_values: list[dict],
    split: str
) -> DatasetRecord:

    normalized_text = normalize_text(text)

    offsets = find_slot_offsets(
        normalized_text,
        [slot["value"] for slot in slot_values]
    )

    slots = [
        Slot(
            name=slot["name"],
            value=offset["value"],
            start=offset["start"],
            end=offset["end"]
        )
        for slot, offset in zip(slot_values, offsets)
    ]

    return DatasetRecord(
        id=record_id,
        text=text,
        normalized_text=normalized_text,
        language=language,
        intent=intent,
        slots=slots,
        split=split
    )


DATASET_PATH = Path(__file__).resolve().parents[2] / "data" / "raw" / "dataset.jsonl"


def save_record(record: DatasetRecord) -> None:
    existing_ids = set()
    existing_messages = set()

    if DATASET_PATH.exists():
        with DATASET_PATH.open("r", encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue

                existing_record = json.loads(line)

                existing_ids.add(existing_record["id"])
                existing_messages.add(existing_record["normalized_text"])

    if record.id in existing_ids:
        raise ValueError(f"Duplicate record ID: {record.id}")

    if record.normalized_text in existing_messages:
        raise ValueError("Duplicate normalized message")

    with DATASET_PATH.open("a", encoding="utf-8") as file:
        file.write(
            json.dumps(
                record.model_dump(mode="json"),
                ensure_ascii=False
            ) + "\n"
        )





def process_batch(batch: list[dict]) -> None:
    for item in batch:
        record = create_record(
            record_id=item["id"],
            text=item["text"],
            language=item["language"],
            intent=item["intent"],
            slot_values=item["slots"],
            split=item["split"]
        )
        save_record(record)

    print(f"Successfully saved {len(batch)} records.")
