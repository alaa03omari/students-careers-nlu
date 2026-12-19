"""Approved-data isolation and offset-based BIO alignment for AraBERT."""

import hashlib
import json
from collections import Counter
from pathlib import Path

from src.data.validate_dataset import DatasetRecord, IntentType, SlotType


ROOT = Path(__file__).resolve().parents[2]
MIN_TRAIN = 1404
MIN_VALIDATION = 300
INTENT_LABELS = [value.value for value in IntentType]
SLOT_LABELS = ["O"] + [
    f"{prefix}-{slot.value}"
    for slot in SlotType
    for prefix in ("B", "I")
]
SLOT_TO_ID = {label: index for index, label in enumerate(SLOT_LABELS)}


class SlotBoundaryAlignmentError(ValueError):
    """A tokenizer subword extends beyond an annotated slot boundary."""


def load_approved(root=ROOT):
    """Load the canonical approved dataset; never use drafts or test files."""
    root = Path(root).resolve()
    path = root / "data" / "raw" / "dataset.jsonl"
    if path.resolve() != path:
        raise ValueError("The approved dataset must not resolve through a symlink")
    data = path.read_bytes()
    records = []
    seen_ids = set()
    seen_text = set()
    for line_number, line in enumerate(data.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        raw = json.loads(line)
        if not isinstance(raw, dict):
            raise ValueError(f"Approved dataset line {line_number} is not an object")
        if raw.get("split") not in {"train", "validation"}:
            raise ValueError(f"Approved dataset line {line_number} is not train/validation")
        record = DatasetRecord.model_validate(raw)
        text_key = record.normalized_text.casefold()
        if record.id in seen_ids:
            raise ValueError(f"Duplicate approved record ID: {record.id}")
        if text_key in seen_text:
            raise ValueError(f"Duplicate approved message at record: {record.id}")
        seen_ids.add(record.id)
        seen_text.add(text_key)
        records.append(record)
    if hashlib.sha256(path.read_bytes()).digest() != hashlib.sha256(data).digest():
        raise RuntimeError("Approved dataset changed during loading")
    return records, hashlib.sha256(data).hexdigest()


def readiness(records):
    by_split = {
        split: [record for record in records if record.split.value == split]
        for split in ("train", "validation")
    }
    counts = {split: len(items) for split, items in by_split.items()}
    intent_counts = {
        split: dict(Counter(record.intent.value for record in items))
        for split, items in by_split.items()
    }
    missing = {
        split: [intent for intent in INTENT_LABELS if intent_counts[split].get(intent, 0) == 0]
        for split in by_split
    }
    slot_counts = {
        split: dict(Counter(slot.name.value for record in items for slot in record.slots))
        for split, items in by_split.items()
    }
    shortfall = {
        "train": max(0, MIN_TRAIN - counts["train"]),
        "validation": max(0, MIN_VALIDATION - counts["validation"]),
    }
    return {
        "ready": not any(shortfall.values()) and not any(missing.values()),
        "minimum_counts": {"train": MIN_TRAIN, "validation": MIN_VALIDATION},
        "approved_counts": counts,
        "shortfall": shortfall,
        "missing_intents": missing,
        "intent_counts": intent_counts,
        "slot_counts": slot_counts,
        "missing_slot_types": {
            split: [slot.value for slot in SlotType if slot_counts[split].get(slot.value, 0) == 0]
            for split in by_split
        },
    }


def encode_record(record, tokenizer, max_length):
    """Assign BIO labels to every subword using normalized-text character offsets."""
    if not tokenizer.is_fast:
        raise ValueError("A fast tokenizer with character offsets is required")
    encoded = tokenizer(
        record.normalized_text,
        return_offsets_mapping=True,
        truncation=False,
        add_special_tokens=True,
    )
    offsets = encoded.pop("offset_mapping")
    if len(encoded["input_ids"]) > max_length:
        raise ValueError(f"Record {record.id} exceeds max_length; no truncation is allowed")
    slots = sorted(record.slots, key=lambda slot: (slot.start, slot.end))
    for previous, current in zip(slots, slots[1:]):
        if previous.end > current.start:
            raise ValueError(f"Record {record.id} contains overlapping slots")
    labels = []
    covered = [[] for _ in slots]
    for start, end in offsets:
        if start == end:
            labels.append(-100)
            continue
        overlaps = [
            index for index, slot in enumerate(slots)
            if start < slot.end and end > slot.start
        ]
        if not overlaps:
            labels.append(SLOT_TO_ID["O"])
            continue
        if len(overlaps) != 1:
            raise ValueError(f"Record {record.id} has a token crossing slot boundaries")
        index = overlaps[0]
        slot = slots[index]
        if start < slot.start or end > slot.end:
            raise SlotBoundaryAlignmentError(f"Record {record.id} has a token crossing a slot boundary")
        prefix = "B" if not covered[index] else "I"
        labels.append(SLOT_TO_ID[f"{prefix}-{slot.name.value}"])
        covered[index].append((start, end))
    for slot, parts in zip(slots, covered):
        if not parts or parts[0][0] != slot.start or parts[-1][1] != slot.end:
            raise ValueError(f"Record {record.id} has an unaligned slot boundary")
        covered_chars = {index for start, end in parts for index in range(start, end)}
        if any(not record.normalized_text[index].isspace() and index not in covered_chars
               for index in range(slot.start, slot.end)):
            raise ValueError(f"Record {record.id} has an unaligned slot character")
    features = {
        key: list(encoded[key])
        for key in tokenizer.model_input_names
        if key in encoded
    }
    return features, labels
