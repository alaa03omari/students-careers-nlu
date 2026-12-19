import argparse
import hashlib
import json
import os
import re
import uuid
from collections import Counter
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Callable

import requests
from pydantic import BaseModel, ConfigDict

from src.data.generation.config import (
    COMPARISON_LANGUAGE_COUNTS,
    DATASET_PATH,
    INTENTS,
    OLLAMA_MODEL,
    PROJECT_ROOT,
    SPLIT_COUNTS,
)
from src.data.generation.manager import classify_comparison_type
from src.data.generation.quality import (
    validate_arabizi,
    validate_code_switching,
    validate_direct_comparison,
    validate_english,
    validate_formal_arabic,
    validate_generated_batch,
    validate_jordanian_arabic,
)
from src.data.normalization import normalize_text
from src.data.prepare_batch import find_slot_offsets
from src.data.review.automated_review import _semantic_system_prompt
from src.data.review.automated_review_schema import IndependentSemanticAssessment
from src.data.validate_dataset import DatasetRecord, load_dataset, validate_records
from src.data.validate_drafts import DraftRecord

from .workflow import _distribution_dict, _expected_test_distribution, _prepare_file


OLLAMA_URL = "http://127.0.0.1:11434"
OUTPUT_ROOT = PROJECT_ROOT / "data" / "test" / "synthetic_runs"
BATCH_SIZE = 5
MAX_ATTEMPTS = 3

COMPARISON_SLOTS = {
    "major_major": ["major", "major"],
    "job_job": ["job_title", "job_title"],
    "major_job": ["major", "job_title"],
    "industry_industry": ["industry", "industry"],
    "industry_job": ["industry", "job_title"],
    "industry_major": ["industry", "major"],
}


class GeneratedItem(BaseModel):
    text: str
    intent: str
    language: str
    slots: list[dict[str, str]]
    model_config = ConfigDict(extra="forbid")


class GeneratedBatch(BaseModel):
    examples: list[GeneratedItem]
    model_config = ConfigDict(extra="forbid")


class IndexedAssessment(BaseModel):
    index: int
    assessment: IndependentSemanticAssessment
    model_config = ConfigDict(extra="forbid")


class AssessmentBatch(BaseModel):
    assessments: list[IndexedAssessment]
    model_config = ConfigDict(extra="forbid")


def quota_plan(batch_size: int = BATCH_SIZE) -> list[dict[str, Any]]:
    if batch_size < 1:
        raise ValueError("Batch size must be positive.")
    plan = []
    for intent in INTENTS:
        if intent == "compare_paths":
            groups = (
                (comparison, language, count)
                for comparison, splits in COMPARISON_LANGUAGE_COUNTS.items()
                for language, count in splits["test"].items()
            )
        else:
            groups = (
                (None, language, splits["test"])
                for language, splits in SPLIT_COUNTS.items()
            )
        for comparison, language, count in groups:
            while count:
                size = min(count, batch_size)
                plan.append({
                    "intent": intent,
                    "language": language,
                    "comparison_type": comparison,
                    "count": size,
                })
                count -= size
    return plan


def _generation_prompt(task: dict[str, Any]) -> str:
    language_rule = ""
    if task["language"] == "code_switching":
        language_rule = (
            "In EVERY message, naturally mix Arabic written in Arabic script with at least one "
            "meaningful English phrase of at least two words written in Latin letters. "
            "Integrate the phrase into the Arabic sentence so it expresses a relevant idea; "
            "do not append arbitrary English words or translate a sentence mechanically. "
            "The English phrase must appear in the text field itself, not only in JSON keys "
            "or labels. Arabic-only text, isolated Latin letters, and Arabic transliteration "
            "(Arabizi) do not satisfy this requirement. "
        )
    comparison_rule = ""
    if task["comparison_type"]:
        required = COMPARISON_SLOTS[task["comparison_type"]]
        entity_types = {
            "major": "academic major or university field of study",
            "job_title": "occupation or job title, not a major or industry",
            "industry": "industry or economic sector, not a specific job or major",
        }
        expressions = {
            "jordanian_arabic": "الفرق بين, شو الفرق, مقارنة بين, الاختيار بين",
            "formal_arabic": "الفرق بين, الاختلاف بين, مقارنة بين, الاختيار بين",
            "code_switching": "الفرق بين, مقارنة بين, difference between, compared with",
            "arabizi": "el fare2 ben, shu el fare2, a2aren ben",
            "english": "difference between, comparison between, compared with, vs",
        }
        comparison_rule = (
            f"Every message must directly compare two distinct entities: "
            f"one {required[0]} ({entity_types[required[0]]}) and "
            f"one {required[1]} ({entity_types[required[1]]}). "
            f"Use an explicit comparison expression appropriate to the language, such as: "
            f"{expressions[task['language']]}. Vary the rest of the wording and context. "
            "A message that merely mentions two alternatives without a direct comparison is invalid. "
            f"Return exactly two slots named {required[0]} and {required[1]}; "
            "copy each slot value character-for-character from the original message, including spelling, "
            "capitalization, and diacritics. Do not paraphrase, complete, or infer a slot value. "
        )
        if task["language"] == "code_switching":
            comparison_rule += (
                "For the comparison, use a relevant English phrase such as 'job market', "
                "'career opportunities', or 'salary expectations' only if it naturally fits "
                "what the user is comparing; otherwise choose a different relevant phrase. "
                "Do not attach an unrelated English comparison phrase at the end. "
            )
    return (
        "Create original, natural messages for an Arabic education and careers NLU evaluation. "
        "Do not reproduce known examples. Vary sentence structure, context, length, and perspective; "
        "do not use a fixed template or make trivial substitutions. "
        f"Create exactly {task['count']} distinct messages with intent {task['intent']} "
        f"and language {task['language']}. "
        "Languages: jordanian_arabic is natural Jordanian dialect; formal_arabic is MSA; "
        "code_switching mixes Arabic script and English naturally; arabizi is Jordanian Arabic "
        "transliterated in Latin characters without Arabic script; english is natural English "
        "without Arabic script. "
        f"{language_rule}"
        "For out_of_scope use topics unrelated to education, universities, jobs, or careers. "
        "For every message return the requested intent and language and all explicitly present "
        "entities as exact contiguous source-text substrings. Supported slot names: major, "
        "university, city, job_title, degree_level, admission_year, country, industry. "
        "Do not invent implicit entities. "
        f"Comparison type: {task['comparison_type']}. {comparison_rule}"
        "Respond only in the requested JSON format."
    )


def _generation_schema(task: dict[str, Any]) -> dict[str, Any]:
    schema = GeneratedBatch.model_json_schema()
    schema["properties"]["examples"].update(minItems=task["count"], maxItems=task["count"])
    properties = schema["$defs"]["GeneratedItem"]["properties"]
    if task["language"] == "code_switching":
        properties["text"]["pattern"] = r"[A-Za-z]{2,}(?:\s+[A-Za-z]{2,})+"
    properties["intent"] = {"type": "string", "enum": [task["intent"]]}
    properties["language"] = {"type": "string", "enum": [task["language"]]}
    properties["slots"] = {
        "type": "array",
        "items": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "enum": (
                    sorted(set(COMPARISON_SLOTS[task["comparison_type"]]))
                    if task["comparison_type"] else [
                        "major", "university", "city", "job_title",
                        "degree_level", "admission_year", "country", "industry",
                    ]
                )},
                "value": {"type": "string", "minLength": 1},
            },
            "required": ["name", "value"],
            "additionalProperties": False,
        },
        "minItems": 2 if task["comparison_type"] else 0,
        "maxItems": 2 if task["comparison_type"] else 8,
    }
    return schema


def _ollama_json(model: str, messages: list[dict[str, str]], schema: dict, seed: int, temperature: float) -> dict:
    response = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": model,
            "messages": messages,
            "format": schema,
            "stream": False,
            "think": False,
            "options": {"seed": seed, "temperature": temperature, "num_predict": 2048},
        },
        timeout=300,
    )
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict) or not isinstance(payload.get("message"), dict):
        raise ValueError("Ollama returned an invalid response.")
    content = payload["message"].get("content")
    if not isinstance(content, str):
        raise ValueError("Ollama returned no JSON content.")
    parsed = json.loads(content)
    if not isinstance(parsed, dict):
        raise ValueError("Ollama response content must be an object.")
    return parsed


def _model_digest(model: str) -> str:
    response = requests.get(f"{OLLAMA_URL}/api/tags", timeout=10)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict) or not isinstance(payload.get("models"), list):
        raise ValueError("Invalid local Ollama model inventory.")
    for item in payload["models"]:
        if isinstance(item, dict) and item.get("name") == model:
            digest = item.get("digest")
            if isinstance(digest, str) and digest:
                return digest
    raise ValueError(f"Local Ollama model not found or has no digest: {model}")


def _to_record(item: GeneratedItem, task: dict[str, Any], index: int) -> DatasetRecord:
    raw = item.model_dump(mode="json")
    draft = DraftRecord.model_validate({
        **raw,
        "split": "test",
        "comparison_type": task["comparison_type"],
    })
    if draft.intent.value != task["intent"] or draft.language.value != task["language"]:
        raise ValueError("Generated intent or language does not match the requested quota.")
    errors = validate_generated_batch(
        [raw], task["intent"], task["language"], 1,
        existing_messages=set(), comparison_type=task["comparison_type"],
    )
    if task["language"] == "code_switching" and not _has_latin_phrase(draft.text):
        errors.append("Code-switching must contain a Latin-script phrase of at least two words.")
    if task["language"] in {"jordanian_arabic", "formal_arabic"} and not re.search(r"[\u0600-\u06ff]", draft.text):
        errors.append("Arabic language label requires Arabic script.")
    if errors:
        raise ValueError("; ".join(errors))
    normalized = normalize_text(draft.text)
    offsets = find_slot_offsets(normalized, [slot.value for slot in draft.slots])
    return DatasetRecord.model_validate({
        "id": f"synthetic-test-{index:04d}",
        "text": draft.text,
        "normalized_text": normalized,
        "language": draft.language.value,
        "intent": draft.intent.value,
        "slots": [
            {"name": slot.name.value, **offset}
            for slot, offset in zip(draft.slots, offsets)
        ],
        "split": "test",
    })


def _has_latin_phrase(text: str) -> bool:
    return bool(re.search(r"(?<![A-Za-z0-9])[A-Za-z]{2,}(?:\s+[A-Za-z]{2,})+(?![A-Za-z0-9])", text))


def _message_key(record: DatasetRecord) -> str:
    return record.normalized_text.casefold()


def _source_slot_value(text: str, normalized_value: str) -> str:
    if normalized_value in text:
        return normalized_value
    for start in range(len(text)):
        for end in range(start + 1, len(text) + 1):
            candidate = text[start:end]
            normalized = normalize_text(candidate)
            if normalized == normalized_value:
                return candidate
            if len(normalized) > len(normalized_value):
                break
    raise ValueError("Checkpoint slot does not correspond to a source-text substring.")


def _template_key(record: DatasetRecord) -> str:
    text = record.normalized_text
    for slot in sorted(record.slots, key=lambda value: value.start, reverse=True):
        text = text[:slot.start] + f" [{slot.name.value}] " + text[slot.end:]
    return " ".join(text.casefold().split())


def _repetition_error(record: DatasetRecord, previous: list[DatasetRecord]) -> str | None:
    key = _message_key(record)
    template = _template_key(record)
    for other in previous:
        other_key = _message_key(other)
        if key == other_key:
            return "Duplicate normalized message."
        if record.intent != other.intent or record.language != other.language:
            continue
        if record.slots and other.slots and template == _template_key(other):
            return "Repeated template with substituted entities."
        if min(len(key), len(other_key)) >= 20 and SequenceMatcher(None, key, other_key).ratio() >= 0.92:
            return "Near-duplicate message."
    return None


def _approved_records(path: Path) -> tuple[list[DatasetRecord], str]:
    data = path.read_bytes()
    raw = load_dataset(path)
    validated, errors = validate_records(raw)
    if errors:
        raise ValueError(f"Approved dataset contains {len(errors)} invalid records.")
    if any(record.split.value not in {"train", "validation"} for record in validated):
        raise ValueError("Approved dataset must contain only train/validation records.")
    if path.read_bytes() != data:
        raise ValueError("Approved dataset changed while it was being read.")
    return validated, hashlib.sha256(data).hexdigest()


def validate_synthetic(
    records: list[DatasetRecord],
    approved: list[DatasetRecord],
) -> list[str]:
    errors = []
    try:
        if _distribution_dict(records) != _expected_test_distribution():
            errors.append("Synthetic test quotas are not exact.")
    except ValueError as error:
        errors.append(f"Invalid comparison distribution: {error}")
    approved_ids = {record.id for record in approved}
    approved_messages = {_message_key(record) for record in approved}
    seen_ids = set()
    previous = []
    language_validators = {
        "jordanian_arabic": validate_jordanian_arabic,
        "formal_arabic": validate_formal_arabic,
        "code_switching": validate_code_switching,
        "arabizi": validate_arabizi,
        "english": validate_english,
    }
    for record in records:
        try:
            DatasetRecord.model_validate(record.model_dump(mode="json"))
        except ValueError as error:
            errors.append(f"{record.id}: invalid schema or offsets: {error}")
        if record.split.value != "test":
            errors.append(f"{record.id}: synthetic split must be test.")
        for error in language_validators[record.language.value](record.text):
            errors.append(f"{record.id}: language check: {error}")
        if record.language.value == "code_switching" and not _has_latin_phrase(record.text):
            errors.append(f"{record.id}: language check: code-switching requires a Latin-script phrase of at least two words.")
        if record.language.value in {"jordanian_arabic", "formal_arabic"} and not re.search(r"[\u0600-\u06ff]", record.text):
            errors.append(f"{record.id}: Arabic language label requires Arabic script.")
        if record.intent.value == "compare_paths":
            for error in validate_direct_comparison(record.text):
                errors.append(f"{record.id}: intent check: {error}")
        ordered_slots = sorted(record.slots, key=lambda slot: slot.start)
        if any(left.end > right.start for left, right in zip(ordered_slots, ordered_slots[1:])):
            errors.append(f"{record.id}: overlapping slot offsets.")
        if record.id in seen_ids or record.id in approved_ids:
            errors.append(f"{record.id}: duplicate ID.")
        seen_ids.add(record.id)
        if _message_key(record) in approved_messages:
            errors.append(f"{record.id}: exact normalized leakage with approved data.")
        repetition = _repetition_error(record, previous)
        if repetition:
            errors.append(f"{record.id}: {repetition}")
        previous.append(record)
    return errors


def _assessment_result(record: DatasetRecord, assessment: IndependentSemanticAssessment) -> dict[str, Any]:
    expected_slots = Counter((slot.name.value, slot.value) for slot in record.slots)
    predicted_slots = Counter(
        (slot.name.value, normalize_text(slot.value))
        for slot in assessment.likely_entities
    )
    comparison = classify_comparison_type(record.model_dump(mode="json")) if record.intent.value == "compare_paths" else None
    predicted_comparison = assessment.likely_comparison_type.value if assessment.likely_comparison_type else None
    flags = {
        "intent_mismatch": assessment.likely_intent.value != record.intent.value,
        "language_mismatch": assessment.likely_language.value != record.language.value,
        "slot_mismatch": predicted_slots != expected_slots,
        "comparison_type_mismatch": predicted_comparison != comparison,
        "low_confidence": assessment.confidence < 0.85,
        "unnatural": assessment.linguistic_quality.value != "natural",
        "reported_issues": bool(assessment.issues),
    }
    return {
        "record_id": record.id,
        "assessment": assessment.model_dump(mode="json"),
        "flags": flags,
        "needs_human_review": any(flags.values()),
        "human_approved": False,
    }


def review_records(
    records: list[DatasetRecord],
    model: str,
    seed: int,
    existing: list[dict[str, Any]] | None = None,
    checkpoint: Callable[[list[dict[str, Any]]], None] | None = None,
) -> list[dict[str, Any]]:
    results = list(existing or [])
    if len(results) > len(records) or (len(results) != len(records) and len(results) % BATCH_SIZE):
        raise ValueError("Invalid review checkpoint length.")
    if any(item.get("record_id") != record.id or item.get("human_approved") is not False for item, record in zip(results, records)):
        raise ValueError("Review checkpoint does not match the generated records.")
    for start in range(len(results), len(records), BATCH_SIZE):
        batch = records[start:start + BATCH_SIZE]
        print(f"Reviewing {start + 1}-{start + len(batch)} of {len(records)}.", flush=True)
        messages = [
            {"role": "system", "content": _semantic_system_prompt() + " Analyze each indexed text independently and return every index once."},
            {"role": "user", "content": json.dumps({"texts": [{"index": i, "text": record.text} for i, record in enumerate(batch)]}, ensure_ascii=False)},
        ]
        try:
            response = _ollama_json(model, messages, AssessmentBatch.model_json_schema(), seed + start, 0.0)
            assessments = AssessmentBatch.model_validate(response).assessments
            indexed = {item.index: item.assessment for item in assessments}
            if len(assessments) != len(batch) or set(indexed) != set(range(len(batch))):
                raise ValueError("Reviewer did not return every index exactly once.")
            results.extend(_assessment_result(record, indexed[index]) for index, record in enumerate(batch))
        except (requests.RequestException, ValueError) as error:
            results.extend({
                "record_id": record.id,
                "assessment": None,
                "flags": {"review_failed": True},
                "needs_human_review": True,
                "human_approved": False,
                "error": str(error),
            } for record in batch)
        if checkpoint:
            checkpoint(results)
    return results


def generate_records(
    model: str,
    seed: int,
    approved: list[DatasetRecord],
    existing: list[DatasetRecord] | None = None,
    previous_failures: list[dict[str, Any]] | None = None,
    checkpoint: Callable[[list[DatasetRecord], list[dict[str, Any]]], None] | None = None,
) -> tuple[list[DatasetRecord], list[dict[str, Any]]]:
    records = list(existing or [])
    failures = list(previous_failures or [])
    approved_ids = {record.id for record in approved}
    approved_messages = {_message_key(record) for record in approved}
    plan = quota_plan()
    boundaries = [0]
    for task in plan:
        boundaries.append(boundaries[-1] + task["count"])
    if len(records) not in boundaries:
        raise ValueError("Generation checkpoint ends inside a quota batch.")
    for index, record in enumerate(records):
        task = next(task for task_index, task in enumerate(plan) if boundaries[task_index] <= index < boundaries[task_index + 1])
        rebuilt = _to_record(GeneratedItem(
            text=record.text,
            intent=record.intent.value,
            language=record.language.value,
            slots=[{"name": slot.name.value, "value": _source_slot_value(record.text, slot.value)} for slot in record.slots],
        ), task, index + 1)
        if (
            record != rebuilt
            or record.id in approved_ids
            or _message_key(record) in approved_messages
            or _repetition_error(record, records[:index])
        ):
            raise ValueError(f"Generation checkpoint record {index + 1} is invalid.")
    for task_index, task in enumerate(plan):
        if boundaries[task_index + 1] <= len(records):
            continue
        print(f"Generating quota batch {task_index + 1}/{len(plan)}: {task['intent']}, {task['language']}, {task['comparison_type']}.", flush=True)
        previous_attempts = sum(item.get("task") == task_index for item in failures)
        for attempt in range(MAX_ATTEMPTS):
            try:
                payload = _ollama_json(
                    model,
                    [{"role": "user", "content": _generation_prompt(task)}],
                    _generation_schema(task),
                    seed + task_index * 10000 + previous_attempts + attempt,
                    0.7,
                )
                batch = GeneratedBatch.model_validate(payload).examples
                if len(batch) != task["count"]:
                    raise ValueError(f"Expected {task['count']} examples, received {len(batch)}.")
                accepted = []
                for item in batch:
                    record = _to_record(item, task, len(records) + len(accepted) + 1)
                    if record.id in approved_ids or _message_key(record) in approved_messages:
                        raise ValueError("Generated record collides with approved train/validation data.")
                    repetition = _repetition_error(record, records + accepted)
                    if repetition:
                        raise ValueError(repetition)
                    accepted.append(record)
                records.extend(accepted)
                break
            except (requests.RequestException, ValueError) as error:
                failures.append({"task": task_index, "attempt": previous_attempts + attempt + 1, "error": str(error)})
                if checkpoint:
                    checkpoint(records, failures)
                if attempt + 1 == MAX_ATTEMPTS:
                    raise RuntimeError(f"Generation failed for quota task {task_index} after {MAX_ATTEMPTS} attempts: {error}") from error
                print(f"Quota batch {task_index + 1} was rejected; retrying.", flush=True)
        if checkpoint:
            checkpoint(records, failures)
    return records, failures


def _write_new(path: Path, content: bytes) -> None:
    with path.open("xb") as file:
        file.write(content)
        file.flush()
        os.fsync(file.fileno())


def save_run(
    records: list[DatasetRecord],
    report: list[dict[str, Any]],
    metadata: dict[str, Any],
    validation: dict[str, Any],
    output_root: Path = OUTPUT_ROOT,
    run_dir: Path | None = None,
) -> Path:
    record_ids = [record.id for record in records]
    review_ids = [item.get("record_id") for item in report]
    if (
        len(records) != 312
        or len(set(record_ids)) != 312
        or len(report) != 312
        or len(set(review_ids)) != 312
        or set(review_ids) != set(record_ids)
        or validation.get("status") != "PASS"
        or _distribution_dict(records) != _expected_test_distribution()
    ):
        raise ValueError("A synthetic run requires 312 quota-matching records and 312 reviews.")
    if run_dir is None:
        output_root.mkdir(parents=True, exist_ok=True)
        run_dir = output_root / f"run-{uuid.uuid4().hex}"
        run_dir.mkdir()
    elif run_dir.resolve().parent != output_root.resolve() or run_dir.is_symlink():
        raise ValueError("Synthetic run directory must remain inside the output root.")
    dataset_bytes = "".join(
        json.dumps(record.model_dump(mode="json"), ensure_ascii=False) + "\n"
        for record in records
    ).encode("utf-8")
    report_bytes = "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in report).encode("utf-8")
    validation_bytes = (json.dumps(validation, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    metadata = {
        **metadata,
        "synthetic_test_sha256": hashlib.sha256(dataset_bytes).hexdigest(),
        "review_report_sha256": hashlib.sha256(report_bytes).hexdigest(),
        "validation_report_sha256": hashlib.sha256(validation_bytes).hexdigest(),
        "status": "REVIEW_REQUIRED" if any(item["needs_human_review"] for item in report) else "AUTOMATED_CHECKS_COMPLETE",
        "human_approved": False,
    }
    for name, contents in (
        ("synthetic_test_set.jsonl", dataset_bytes),
        ("review_report.jsonl", report_bytes),
        ("validation_report.json", validation_bytes),
        ("metadata.json", (json.dumps(metadata, ensure_ascii=False, indent=2) + "\n").encode("utf-8")),
    ):
        path = run_dir / name
        if path.exists():
            if path.read_bytes() != contents:
                raise FileExistsError(f"Existing synthetic output differs: {path}")
        else:
            _write_new(path, contents)
    return run_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate a separate synthetic evaluation set with local Ollama.")
    parser.add_argument("--model", default=OLLAMA_MODEL)
    parser.add_argument("--review-model", default=OLLAMA_MODEL)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", help="Resume a previously interrupted run by its run-<id> directory name.")
    args = parser.parse_args()
    if OUTPUT_ROOT.resolve().parent != (PROJECT_ROOT / "data" / "test").resolve():
        raise ValueError("Synthetic output directory must remain inside data/test.")
    model_digest = _model_digest(args.model)
    review_digest = _model_digest(args.review_model)
    approved, approved_digest = _approved_records(DATASET_PATH)
    prompt_digest = hashlib.sha256(
        ("\n".join(_generation_prompt(task) for task in quota_plan()) + _semantic_system_prompt()).encode("utf-8")
    ).hexdigest()
    provenance = {
        "model": args.model,
        "model_digest": model_digest,
        "review_model": args.review_model,
        "review_model_digest": review_digest,
        "seed": args.seed,
        "approved_dataset_sha256": approved_digest,
        "prompt_sha256": prompt_digest,
        "pipeline_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    if args.resume:
        if not re.fullmatch(r"run-[0-9a-f]{32}", args.resume):
            raise ValueError("Invalid run directory name.")
        run_dir = OUTPUT_ROOT / args.resume
        if run_dir.is_symlink() or not run_dir.is_dir():
            raise ValueError("Run directory does not exist or is a symlink.")
        if (run_dir / "metadata.json").exists():
            raise ValueError("This synthetic run is already complete.")
        state = json.loads((run_dir / "checkpoint.json").read_text(encoding="utf-8"))
        if state["provenance"] != provenance:
            raise ValueError("Checkpoint provenance differs from the current models, input, seed, or pipeline.")
    else:
        run_dir = OUTPUT_ROOT / f"run-{uuid.uuid4().hex}"
        run_dir.mkdir()
        state = {
            "provenance": provenance,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "records": [],
            "generation_failures": [],
            "reviews": [],
        }
    lock_path = run_dir / ".active.lock"
    with lock_path.open("x", encoding="utf-8") as lock:
        lock.write(f"{os.getpid()}\n")

    def persist() -> None:
        contents = (json.dumps(state, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        temporary = _prepare_file(run_dir / "checkpoint.json", contents)
        try:
            os.replace(temporary, run_dir / "checkpoint.json")
        finally:
            temporary.unlink(missing_ok=True)

    def save_generation(items: list[DatasetRecord], errors: list[dict[str, Any]]) -> None:
        state["records"] = [item.model_dump(mode="json") for item in items]
        state["generation_failures"] = errors.copy()
        persist()

    def save_review(items: list[dict[str, Any]]) -> None:
        state["reviews"] = items.copy()
        persist()

    try:
        persist()
        print(f"Checkpoint directory: {run_dir}", flush=True)
        records, failures = generate_records(
            args.model, args.seed, approved,
            [DatasetRecord.model_validate(item) for item in state["records"]],
            state["generation_failures"], save_generation,
        )
        return _finish_run(args, records, failures, approved, approved_digest, model_digest, review_digest,
                           prompt_digest, state, run_dir, save_review)
    finally:
        lock_path.unlink(missing_ok=True)


def _finish_run(
    args: argparse.Namespace,
    records: list[DatasetRecord],
    failures: list[dict[str, Any]],
    approved: list[DatasetRecord],
    approved_digest: str,
    model_digest: str,
    review_digest: str,
    prompt_digest: str,
    state: dict[str, Any],
    run_dir: Path,
    save_review: Callable[[list[dict[str, Any]]], None],
) -> int:
    errors = validate_synthetic(records, approved)
    if errors:
        raise ValueError("Synthetic dataset failed deterministic validation:\n" + "\n".join(errors))
    report = review_records(records, args.review_model, args.seed, state["reviews"], save_review)
    if _model_digest(args.model) != model_digest or _model_digest(args.review_model) != review_digest:
        raise ValueError("An Ollama model changed during generation; no dataset was saved.")
    if hashlib.sha256(DATASET_PATH.read_bytes()).hexdigest() != approved_digest:
        raise ValueError("Approved dataset changed during generation; no dataset was saved.")
    output = save_run(records, report, {
        "dataset_type": "AI-generated synthetic evaluation; not a human-authored independent benchmark",
        "created_at": state["created_at"],
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "model_digest": model_digest,
        "review_model": args.review_model,
        "review_model_digest": review_digest,
        "seed": args.seed,
        "batch_size": BATCH_SIZE,
        "max_generation_attempts_per_batch": MAX_ATTEMPTS,
        "approved_dataset_sha256": approved_digest,
        "generation_failures": failures,
        "generation_request_count": len(quota_plan()) + len(failures),
        "review_request_count": (len(records) + BATCH_SIZE - 1) // BATCH_SIZE,
        "generation_temperature": 0.7,
        "review_temperature": 0.0,
        "prompt_sha256": prompt_digest,
        "quota_target": _expected_test_distribution(),
        "record_count": len(records),
        "review_count": len(report),
        "flagged_count": sum(item["needs_human_review"] for item in report),
        "leakage_scope": "Exact normalized matches against approved train/validation only; drafts and protected test not accessed.",
        "reproducibility": "Seed and plan are recorded; Ollama output may vary across hardware or runtime versions.",
    }, {
        "status": "PASS",
        "record_count": len(records),
        "target": _expected_test_distribution(),
        "actual": _distribution_dict(records),
        "errors": errors,
        "limitations": [
            "Language and comparison checks are heuristic; semantic labels require review.",
            "Exact leakage checked against approved train/validation only, not drafts or protected test.",
        ],
    }, run_dir=run_dir)
    print(f"Saved separate synthetic run: {output}")
    print(f"Automated review flagged {sum(item['needs_human_review'] for item in report)}/{len(report)} records; none are human-approved.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
