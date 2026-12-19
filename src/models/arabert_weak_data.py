"""Strict, explicit loading of the versioned weak-label training candidate."""

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from src.data.validate_dataset import DatasetRecord
from src.models.arabert_data import INTENT_LABELS, ROOT


CANDIDATE_DIRECTORY = "weak-label-candidate-20261219T133806Z-d5bb0b83"
INPUT_FILES = ("train.jsonl", "validation.jsonl", "provenance.jsonl")
EXPERIMENTAL_SCOPE = "experimental_weak_supervision"


def load_weak_candidate(root=ROOT):
    root = Path(root).resolve()
    directory = root / "data" / "processed" / CANDIDATE_DIRECTORY
    paths = {name: directory / name for name in ("manifest.json", *INPUT_FILES)}
    if directory.resolve() != directory or any(path.resolve() != path for path in paths.values()):
        raise ValueError("Weak-label inputs must not resolve through symlinks")
    data = {name: path.read_bytes() for name, path in paths.items()}
    manifest = json.loads(data["manifest.json"])
    if manifest.get("status") != "PROVISIONAL_WEAK_LABELS_NOT_APPROVED_FOR_TRAINING":
        raise ValueError("Unexpected weak-label manifest status")
    hashes = {name: hashlib.sha256(data[name]).hexdigest() for name in INPUT_FILES}
    for name in INPUT_FILES:
        if hashes[name] != manifest.get("output_sha256", {}).get(name):
            raise ValueError(f"Weak-label input hash mismatch: {name}")

    records = []
    seen_ids, seen_text = set(), set()
    for split in ("train", "validation"):
        for line_number, line in enumerate(data[f"{split}.jsonl"].decode("utf-8").splitlines(), 1):
            if not line.strip():
                raise ValueError(f"Blank weak-label record: {split}:{line_number}")
            record = DatasetRecord.model_validate_json(line)
            if record.split.value != split:
                raise ValueError(f"Unexpected split in {split}:{line_number}")
            key = record.normalized_text.casefold()
            if record.id in seen_ids or key in seen_text:
                raise ValueError(f"Duplicate ID or normalized message: {record.id}")
            seen_ids.add(record.id)
            seen_text.add(key)
            records.append(record)

    provenance = {}
    for line_number, line in enumerate(data["provenance.jsonl"].decode("utf-8").splitlines(), 1):
        if not line.strip():
            raise ValueError(f"Blank provenance line: {line_number}")
        item = json.loads(line)
        if not isinstance(item, dict):
            raise ValueError(f"Invalid provenance line: {line_number}")
        split = item.get("output_split")
        if split == "test":
            continue
        if split not in {"train", "validation"}:
            raise ValueError(f"Invalid provenance split: {line_number}")
        record_id = item.get("id")
        if not isinstance(record_id, str) or record_id in provenance:
            raise ValueError(f"Invalid or duplicate provenance ID: {line_number}")
        origin, status = item.get("origin"), item.get("human_review_status")
        if (
            type(item.get("source_line")) is not int
            or item["source_line"] < 1
            or item.get("original_split") not in {"train", "validation"}
        ):
            raise ValueError(f"Invalid source provenance: {record_id}")
        if origin == "legacy_approved_origin_unknown" and status == "approved_legacy":
            if item.get("source") != "data/raw/dataset.jsonl":
                raise ValueError(f"Invalid legacy provenance: {record_id}")
        elif origin == "ai_generated" and status in {"unreviewed", "approved_recorded"}:
            source_hash = item.get("source_line_sha256")
            prefix = "HUM-" if status == "approved_recorded" else "DRAFT-"
            if (
                item.get("source") != "data/drafts/generated_drafts.jsonl"
                or not isinstance(source_hash, str)
                or not re.fullmatch(r"[0-9a-f]{64}", source_hash)
                or record_id != prefix + source_hash
                or type(item.get("corrections_applied")) is not bool
                or type(item.get("reviewer_identity_placeholder")) is not bool
                or (status == "approved_recorded" and (
                    type(item.get("review_decision_id")) is not int or item["review_decision_id"] < 1
                ))
                or (status == "unreviewed" and (
                    item.get("review_decision_id") is not None
                    or item["corrections_applied"]
                    or item["reviewer_identity_placeholder"]
                ))
            ):
                raise ValueError(f"Invalid AI-generated provenance: {record_id}")
        else:
            raise ValueError(f"Invalid provenance origin/status: {record_id}")
        provenance[record_id] = item
    if set(provenance) != seen_ids:
        raise ValueError("Weak-label records and provenance IDs differ")

    summary = {}
    for split in ("train", "validation"):
        subset = [record for record in records if record.split.value == split]
        for record in subset:
            if provenance[record.id]["output_split"] != split:
                raise ValueError(f"Provenance split mismatch: {record.id}")
        intents = Counter(record.intent.value for record in subset)
        missing = sorted(set(INTENT_LABELS) - set(intents))
        if missing:
            raise ValueError(f"Weak-label {split} lacks intent coverage: {missing}")
        origins = Counter(provenance[record.id]["origin"] for record in subset)
        statuses = Counter(provenance[record.id]["human_review_status"] for record in subset)
        expected = manifest.get("distributions", {}).get(split, {})
        if len(subset) != expected.get("count") or dict(statuses) != expected.get("human_review_status"):
            raise ValueError(f"Weak-label provenance counts mismatch for {split}")
        summary[split] = {
            "count": len(subset),
            "human_approved_recorded_or_legacy": statuses["approved_recorded"] + statuses["approved_legacy"],
            "unreviewed": statuses["unreviewed"],
            "ai_generated": origins["ai_generated"],
            "legacy_origin_unknown": origins["legacy_approved_origin_unknown"],
            "placeholder_reviewer_identity": sum(
                bool(provenance[record.id].get("reviewer_identity_placeholder")) for record in subset
            ),
        }
    if any(path.read_bytes() != data[name] for name, path in paths.items()):
        raise RuntimeError("Weak-label inputs changed during loading")
    return records, {
        "scope": EXPERIMENTAL_SCOPE,
        "dataset": CANDIDATE_DIRECTORY,
        "manifest_sha256": hashlib.sha256(data["manifest.json"]).hexdigest(),
        "input_sha256": hashes,
        "counts": summary,
        "limitations": [
            "Metrics use weakly supervised validation labels, not an independent human benchmark.",
            "Legacy-approved records have unknown original authorship; one recorded approval has a placeholder reviewer.",
            "The synthetic holdout is not read.",
        ],
    }
