"""Standalone character-level BIO alignment and decoding utilities."""

from collections.abc import Mapping, Sequence

from src.data.validate_dataset import Slot, SlotType
from src.models.arabert_data import SLOT_LABELS


MAX_CHARACTERS = 512
MAX_TOKENS = 128
_VALID_LABELS = frozenset(SLOT_LABELS)


def _validate_text(text):
    if not isinstance(text, str):
        raise ValueError("Text must be a string")
    if len(text) > MAX_CHARACTERS:
        raise ValueError(f"Text exceeds the {MAX_CHARACTERS}-character limit")


def _validate_mask(mask):
    if any(type(value) not in (int, bool) or value not in (0, 1) for value in mask):
        raise ValueError("Token masks must contain only 0 or 1")


def map_characters(text, offsets, special_mask, attention_mask):
    """Map each code point to its non-special, non-padding token index.

    Offsets and masks are equally sized Python sequences. The token limit
    counts the physical sequence width, including special tokens and padding.
    Every offset must be an in-range integer pair; special and padded tokens
    may have zero-length offsets and do not participate in mapping or order.
    Attended non-special offsets must be nonempty, ordered, and nonoverlapping.
    """
    _validate_text(text)
    if len(offsets) != len(special_mask) or len(offsets) != len(attention_mask):
        raise ValueError("Offsets and masks must have equal lengths")
    _validate_mask(special_mask)
    _validate_mask(attention_mask)
    if len(offsets) > MAX_TOKENS:
        raise ValueError(f"Input exceeds the {MAX_TOKENS}-token limit")

    mapping = [None] * len(text)
    previous_start = 0
    previous_end = 0
    for index, (offset, special, active) in enumerate(zip(offsets, special_mask, attention_mask)):
        if (
            not isinstance(offset, (tuple, list))
            or len(offset) != 2
            or any(type(value) is not int for value in offset)
        ):
            raise ValueError("Token offset must be a pair of integers")
        start, end = offset
        if not 0 <= start <= end <= len(text):
            raise ValueError("Token offset is invalid or out of range")
        if special or not active:
            continue
        if start == end:
            raise ValueError("Active token offset must not be empty")
        if start < previous_start:
            raise ValueError("Token offsets are unordered")
        if start < previous_end:
            raise ValueError("Token offsets overlap")
        previous_start, previous_end = start, end
        for position in range(start, end):
            mapping[position] = index
    return mapping


def build_character_bio(text, slots):
    """Build BIO tags from Slot objects or dictionaries in the dataset schema.

    Raw dictionary names and values must be exact strings and offsets exact
    integers, without coercion. Slot objects have already been validated by
    the caller, so earlier Pydantic coercion cannot be detected here.
    """
    _validate_text(text)
    validated = []
    for raw in slots:
        if isinstance(raw, Slot):
            slot = raw
        elif isinstance(raw, Mapping):
            if type(raw.get("name")) is not str or type(raw.get("value")) is not str:
                raise ValueError("Slot name and value must be strings")
            if type(raw.get("start")) is not int or type(raw.get("end")) is not int:
                raise ValueError("Slot offsets must be integers")
            slot = Slot.model_validate(raw)
        else:
            raise ValueError("Slot must be a Slot object or a dictionary")
        if type(slot.start) is not int or type(slot.end) is not int:
            raise ValueError("Slot offsets must be integers")
        try:
            name = SlotType(slot.name).value
        except (TypeError, ValueError) as error:
            raise ValueError("Invalid slot type") from error
        if not isinstance(slot.value, str) or not slot.value.strip():
            raise ValueError("Slot value must not be empty")
        if not 0 <= slot.start < slot.end <= len(text):
            raise ValueError("Slot offsets are invalid or out of range")
        if text[slot.start:slot.end] != slot.value:
            raise ValueError("Slot value does not match its offsets")
        validated.append((slot.start, slot.end, name))

    labels = ["O"] * len(text)
    previous_end = 0
    for start, end, name in sorted(validated):
        if start < previous_end:
            raise ValueError("Slots overlap")
        labels[start] = f"B-{name}"
        labels[start + 1:end] = [f"I-{name}"] * (end - start - 1)
        previous_end = end
    return labels


def decode_character_bio(text, scores):
    """Decode one predicted BIO label string per character.

    This helper accepts labels, not logits. Invalid BIO transitions are
    rejected rather than repaired; padding must be removed by the caller.
    """
    _validate_text(text)
    if isinstance(scores, (str, bytes)) or not isinstance(scores, Sequence):
        raise ValueError("Scores must be a sequence of BIO label strings")
    if len(scores) != len(text):
        raise ValueError("There must be one BIO label per character")
    if any(not isinstance(label, str) or label not in _VALID_LABELS for label in scores):
        raise ValueError("Invalid BIO label")

    slots = []
    active_name = None
    start = None

    def close(end):
        value = text[start:end]
        if not value.strip():
            raise ValueError("Decoded slot value must not be empty")
        slots.append({"name": active_name, "value": value, "start": start, "end": end})

    for index, label in enumerate(scores):
        if label == "O":
            if active_name is not None:
                close(index)
                active_name, start = None, None
            continue
        prefix, name = label.split("-", 1)
        if prefix == "B":
            if active_name is not None:
                close(index)
            active_name, start = name, index
        elif active_name != name:
            raise ValueError("Invalid BIO transition")

    if active_name is not None:
        close(len(text))
    return slots
