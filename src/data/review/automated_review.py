import argparse
import hashlib
import json
import statistics
import time
from collections import Counter
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import requests
from pydantic import ValidationError

from src.data.generation.config import (
    DRAFTS_PATH,
    OLLAMA_BASE_URL,
)
from src.data.generation.quality import validate_generated_batch
from src.data.normalization import normalize_text
from src.data.prepare_batch import find_slot_offsets
from src.data.validate_dataset import DatasetRecord, Slot
from src.data.validate_drafts import DraftRecord

from .automated_review_schema import (
    AutomatedReviewResult,
    BenchmarkManifest,
    DeterministicFindings,
    DisagreementFlags,
    EntityPrediction,
    IndependentSemanticAssessment,
    ReviewRecommendation,
)


REVIEW_OLLAMA_MODEL = "gemma4:e2b"
BENCHMARK_RECORD_COUNT = 30
MAX_RETRIES = 3
NEAR_DUPLICATE_THRESHOLD = 0.90
OUTPUT_DIR = (
    Path(__file__).resolve().parents[3]
    / "data"
    / "review"
    / "automated"
)
RESULTS_PATH = OUTPUT_DIR / "benchmark_results.jsonl"
MANIFEST_PATH = OUTPUT_DIR / "benchmark_manifest.json"


class OllamaUnavailableError(RuntimeError):
    pass


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _source_sha256(raw_line: str) -> str:
    return hashlib.sha256(raw_line.encode("utf-8")).hexdigest()


def _load_drafts(path: Path) -> list[tuple[int, str, dict[str, Any]]]:
    rows = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            rows.append(
                (
                    line_number,
                    line,
                    json.loads(line),
                )
            )

    return rows


def select_benchmark_records(
    rows: list[tuple[int, str, dict[str, Any]]],
    limit: int = BENCHMARK_RECORD_COUNT,
) -> list[tuple[int, str, dict[str, Any]]]:
    if limit != BENCHMARK_RECORD_COUNT:
        raise ValueError(
            "Automated review benchmark is fixed at "
            f"{BENCHMARK_RECORD_COUNT} records."
        )

    selected = []
    selected_lines = set()

    def add(row):
        line_number = row[0]
        if line_number not in selected_lines:
            selected.append(row)
            selected_lines.add(line_number)

    intents = sorted(
        {
            row[2].get("intent")
            for row in rows
            if isinstance(row[2].get("intent"), str)
        }
    )
    languages = sorted(
        {
            row[2].get("language")
            for row in rows
            if isinstance(row[2].get("language"), str)
        }
    )
    comparison_types = sorted(
        {
            row[2].get("comparison_type")
            for row in rows
            if row[2].get("intent") == "compare_paths"
            and isinstance(row[2].get("comparison_type"), str)
        }
    )

    for intent in intents:
        candidates = [
            row for row in rows
            if row[2].get("intent") == intent
        ]
        if candidates:
            add(min(candidates, key=lambda item: item[0]))

    for language in languages:
        candidates = [
            row for row in rows
            if row[2].get("language") == language
        ]
        if candidates:
            add(min(candidates, key=lambda item: item[0]))

    for comparison_type in comparison_types:
        candidates = [
            row for row in rows
            if row[2].get("comparison_type") == comparison_type
        ]
        if candidates:
            add(min(candidates, key=lambda item: item[0]))

    ordered = sorted(
        rows,
        key=lambda item: (
            item[2].get("intent", ""),
            item[2].get("language", ""),
            item[2].get("comparison_type", ""),
            item[0],
        ),
    )

    index = 0
    while len(selected) < limit and ordered:
        add(ordered[index % len(ordered)])
        index += 1

    if len(selected) != limit:
        raise ValueError(
            f"Unable to select exactly {limit} benchmark records."
        )

    return selected


def check_ollama_model(
    base_url: str = OLLAMA_BASE_URL,
    model_name: str = REVIEW_OLLAMA_MODEL,
) -> None:
    try:
        response = requests.get(
            f"{base_url}/api/tags",
            timeout=10,
        )
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError) as error:
        raise OllamaUnavailableError(
            "Ollama API unavailable. Start it with `ollama serve` "
            "and retry."
        ) from error

    if not isinstance(payload, dict):
        raise OllamaUnavailableError(
            "Ollama API returned a non-object response."
        )

    models = payload.get("models", [])
    if not isinstance(models, list):
        raise OllamaUnavailableError(
            "Ollama API returned an invalid models list."
        )

    available = {
        model.get("name")
        for model in models
        if isinstance(model, dict)
    }

    if model_name not in available:
        raise OllamaUnavailableError(
            f"Ollama model '{model_name}' is unavailable. "
            "Run `ollama pull gemma4:e2b` and retry."
        )


def _semantic_format_schema() -> dict[str, Any]:
    return IndependentSemanticAssessment.model_json_schema()


def _semantic_system_prompt() -> str:
    return (
        "Analyze only the original text provided in the user message. "
        "Do not use any existing labels or annotations. "
        "Choose one exact intent from the project taxonomy: "
        "compare_paths, ask_admission_score, ask_salary, "
        "ask_university_info, ask_tuition_fees, ask_scholarship, "
        "ask_job_requirements, ask_career_path, "
        "ask_university_location, ask_major_courses, "
        "ask_job_opportunities, or out_of_scope. "
        "Intent meanings: compare_paths means a direct comparison of "
        "two distinct entities; ask_admission_score means admission "
        "averages or eligibility; ask_salary means compensation; "
        "ask_university_info means general university information; "
        "ask_tuition_fees means tuition or study costs; "
        "ask_scholarship means financial aid; "
        "ask_job_requirements means qualifications or skills; "
        "ask_career_path means steps toward a career; "
        "ask_university_location means university location; "
        "ask_major_courses means courses or study plans; "
        "ask_job_opportunities means employment opportunities; "
        "out_of_scope means unrelated to education, university, jobs, "
        "or careers. "
        "Choose one exact language label: jordanian_arabic for "
        "Jordanian colloquial Arabic, formal_arabic for MSA, "
        "code_switching for meaningful Arabic-English mixing, "
        "arabizi for Latin-only Arabic transliteration, or english "
        "for English-only text. "
        "Return exact contiguous source-text substrings for entities; "
        "do not translate, infer, or normalize entity values. "
        "Use exact supported slot names. "
        "For compare_paths, choose exact comparison type mappings: "
        "major_major uses 2 major entities; job_job uses 2 job_title "
        "entities; major_job uses 1 major and 1 job_title; "
        "industry_industry uses 2 industry entities; industry_job "
        "uses 1 industry and 1 job_title; industry_major uses "
        "1 industry and 1 major."
    )


def request_semantic_assessment(
    text: str,
    base_url: str = OLLAMA_BASE_URL,
    model_name: str = REVIEW_OLLAMA_MODEL,
    max_retries: int = MAX_RETRIES,
) -> tuple[IndependentSemanticAssessment, float, int, bool]:
    last_error = None
    retry_count = 0
    start = time.monotonic()

    for attempt in range(max_retries):
        try:
            response = requests.post(
                f"{base_url}/api/chat",
                json={
                    "model": model_name,
                    "messages": [
                        {
                            "role": "system",
                            "content": _semantic_system_prompt(),
                        },
                        {
                            "role": "user",
                            "content": text,
                        }
                    ],
                    "stream": False,
                    "think": False,
                    "format": _semantic_format_schema(),
                    "options": {
                        "temperature": 0.0,
                        "num_predict": 512,
                    },
                },
                timeout=120,
            )
            response.raise_for_status()
            payload = response.json()

            if not isinstance(payload, dict):
                raise ValueError("Ollama response must be an object.")

            message = payload.get("message")
            if not isinstance(message, dict):
                raise ValueError("Ollama message must be an object.")

            content = message.get("content")
            if not isinstance(content, str):
                raise ValueError("Ollama message content must be a string.")

            parsed = json.loads(content)
            assessment = IndependentSemanticAssessment.model_validate(
                parsed
            )
            return (
                assessment,
                time.monotonic() - start,
                retry_count,
                True,
            )

        except (
            requests.RequestException,
            ValueError,
            json.JSONDecodeError,
            ValidationError,
        ) as error:
            last_error = error
            retry_count += 1

    raise RuntimeError(
        f"Ollama review failed after {max_retries} attempts."
    ) from last_error


def _deterministic_findings(
    line_number: int,
    raw_line: str,
    record: dict[str, Any],
    all_rows: list[tuple[int, str, dict[str, Any]]],
) -> DeterministicFindings:
    schema_valid = True
    quality_errors = []
    exact_slot_substrings_valid = True
    normalization_valid = True
    offsets_valid = True
    comparison_type_valid = True
    duplicate_message = False
    duplicate_with = []
    near_duplicate_candidates = []

    try:
        DraftRecord.model_validate(record)
    except ValidationError as error:
        schema_valid = False
        quality_errors.append(str(error))

    quality_errors.extend(
        validate_generated_batch(
            [record],
            expected_intent=record.get("intent"),
            expected_language=record.get("language"),
            expected_count=1,
            comparison_type=record.get("comparison_type"),
        )
    )

    normalized_text = normalize_text(record.get("text", ""))
    if not normalized_text:
        normalization_valid = False

    try:
        offsets = find_slot_offsets(
            normalized_text,
            [slot.get("value") for slot in record.get("slots", [])],
        )
        slots = [
            Slot(
                name=slot["name"],
                value=offset["value"],
                start=offset["start"],
                end=offset["end"],
            )
            for slot, offset in zip(record.get("slots", []), offsets)
        ]
        DatasetRecord.model_validate({
            "id": f"draft_line_{line_number}",
            "text": record.get("text"),
            "normalized_text": normalized_text,
            "language": record.get("language"),
            "intent": record.get("intent"),
            "slots": [
                slot.model_dump(mode="json")
                for slot in slots
            ],
            "split": record.get("split"),
        })
    except (KeyError, TypeError, ValueError) as error:
        offsets_valid = False
        exact_slot_substrings_valid = False
        quality_errors.append(str(error))

    try:
        DraftRecord.model_validate(record)
    except ValidationError:
        comparison_type_valid = False

    normalized = normalize_text(record.get("text", "")).casefold()
    for other_line, _, other_record in all_rows:
        if other_line == line_number:
            continue

        other_normalized = normalize_text(
            other_record.get("text", "")
        ).casefold()

        if normalized and normalized == other_normalized:
            duplicate_message = True
            duplicate_with.append(f"draft_line_{other_line}")
            continue

        if (
            normalized
            and other_normalized
            and record.get("intent") == other_record.get("intent")
            and record.get("language") == other_record.get("language")
        ):
            ratio = SequenceMatcher(
                None,
                normalized,
                other_normalized,
            ).ratio()
            if ratio >= NEAR_DUPLICATE_THRESHOLD:
                near_duplicate_candidates.append(
                    f"draft_line_{other_line}"
                )

    return DeterministicFindings(
        schema_valid=schema_valid,
        quality_errors=quality_errors,
        exact_slot_substrings_valid=exact_slot_substrings_valid,
        normalization_valid=normalization_valid,
        offsets_valid=offsets_valid,
        comparison_type_valid=comparison_type_valid,
        duplicate_message=duplicate_message,
        duplicate_with=duplicate_with,
        near_duplicate_candidates=near_duplicate_candidates,
        existing_intent=record.get("intent", ""),
        existing_language=record.get("language", ""),
        existing_slots=[
            EntityPrediction(
                name=slot.get("name", ""),
                value=slot.get("value", ""),
            )
            for slot in record.get("slots", [])
        ],
        existing_comparison_type=record.get("comparison_type"),
    )


def _compare_semantic_assessment(
    deterministic: DeterministicFindings,
    semantic: IndependentSemanticAssessment,
) -> tuple[DisagreementFlags, float, ReviewRecommendation]:
    disagreements = DisagreementFlags(
        intent_mismatch=(
        semantic.likely_intent.value
        != deterministic.existing_intent
        ),
        language_mismatch=(
        semantic.likely_language.value
        != deterministic.existing_language
        ),
        slot_mismatch=(
            {
            (slot.name.value, slot.value)
                for slot in semantic.likely_entities
            }
            != {
                (slot.name, slot.value)
                for slot in deterministic.existing_slots
            }
        ),
        comparison_type_mismatch=(
            (
                semantic.likely_comparison_type.value
                if semantic.likely_comparison_type is not None
                else None
            )
            != deterministic.existing_comparison_type
        ),
    )

    any_disagreement = any(
        (
            disagreements.intent_mismatch,
            disagreements.language_mismatch,
            disagreements.slot_mismatch,
            disagreements.comparison_type_mismatch,
        )
    )

    deterministic_has_errors = (
        not deterministic.schema_valid
        or bool(deterministic.quality_errors)
        or not deterministic.exact_slot_substrings_valid
        or not deterministic.normalization_valid
        or not deterministic.offsets_valid
        or not deterministic.comparison_type_valid
        or deterministic.duplicate_message
    )

    confidence = semantic.confidence

    if deterministic_has_errors:
        recommendation = ReviewRecommendation.REJECTED
    elif any_disagreement or confidence < 0.85:
        recommendation = ReviewRecommendation.NEEDS_HUMAN_REVIEW
    else:
        recommendation = ReviewRecommendation.MACHINE_REVIEW_PASS

    return disagreements, confidence, recommendation


def _write_jsonl(path: Path, results: list[AutomatedReviewResult]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for result in results:
            file.write(
                result.model_dump_json(ensure_ascii=False) + "\n"
            )


def _write_manifest(path: Path, manifest: BenchmarkManifest) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        manifest.model_dump_json(
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )


def run_benchmark(
    drafts_path: Path = DRAFTS_PATH,
    output_dir: Path = OUTPUT_DIR,
    model_name: str = REVIEW_OLLAMA_MODEL,
) -> BenchmarkManifest:
    started_at = _utc_now()
    source_bytes = drafts_path.read_bytes()
    rows = _load_drafts(drafts_path)
    selected = select_benchmark_records(rows)

    check_ollama_model(model_name=model_name)

    results = []
    latencies = []
    json_valid_count = 0
    retry_count = 0
    errors = []

    for line_number, raw_line, record in selected:
        deterministic = _deterministic_findings(
            line_number,
            raw_line,
            record,
            rows,
        )

        try:
            semantic, latency, retries, json_valid = (
                request_semantic_assessment(
                    record["text"],
                    model_name=model_name,
                )
            )
            latencies.append(latency)
            retry_count += retries
            json_valid_count += int(json_valid)

            disagreements, confidence, recommendation = (
                _compare_semantic_assessment(
                    deterministic,
                    semantic,
                )
            )

            results.append(
                AutomatedReviewResult(
                    record_id=f"draft_line_{line_number}",
                    source_file=str(drafts_path),
                    source_line=line_number,
                    source_sha256=_source_sha256(raw_line),
                    model_name=model_name,
                    reviewed_at=_utc_now(),
                    deterministic_findings=deterministic,
                    semantic_findings=semantic,
                    disagreements=disagreements,
                    confidence=confidence,
                    recommendation=recommendation,
                    retry_count=retries,
                    latency_seconds=latency,
                    json_valid=json_valid,
                )
            )

        except (RuntimeError, ValueError) as error:
            errors.append(
                f"draft_line_{line_number}: {error}"
            )

    completed_at = _utc_now()
    source_bytes_after = drafts_path.read_bytes()
    if source_bytes_after != source_bytes:
        raise RuntimeError("Source draft file changed during benchmark.")

    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "benchmark_results.jsonl"
    manifest_path = output_dir / "benchmark_manifest.json"
    _write_jsonl(results_path, results)

    recommendation_counts = {
        recommendation.value: count
        for recommendation, count in Counter(
            result.recommendation
            for result in results
        ).items()
    }
    disagreement_counts = {
        "intent_mismatch": sum(
            result.disagreements.intent_mismatch
            for result in results
        ),
        "language_mismatch": sum(
            result.disagreements.language_mismatch
            for result in results
        ),
        "slot_mismatch": sum(
            result.disagreements.slot_mismatch
            for result in results
        ),
        "comparison_type_mismatch": sum(
            result.disagreements.comparison_type_mismatch
            for result in results
        ),
    }

    total_latency = sum(latencies)
    manifest = BenchmarkManifest(
        status="COMPLETED" if not errors else "PARTIAL",
        model_name=model_name,
        benchmark_record_count=len(results),
        started_at=started_at,
        completed_at=completed_at,
        total_latency_seconds=total_latency,
        average_latency_seconds=(
            total_latency / len(latencies) if latencies else 0.0
        ),
        median_latency_seconds=(
            statistics.median(latencies) if latencies else 0.0
        ),
        json_valid_count=json_valid_count,
        json_invalid_count=len(results) - json_valid_count,
        json_validity_rate=(
            json_valid_count / len(results) if results else 0.0
        ),
        retry_count=retry_count,
        recommendation_counts=recommendation_counts,
        disagreement_counts=disagreement_counts,
        source_sha256=hashlib.sha256(source_bytes).hexdigest(),
        errors=errors,
    )
    _write_manifest(manifest_path, manifest)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the 30-record automated review benchmark."
    )
    parser.add_argument("--drafts", type=Path, default=DRAFTS_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--model", default=REVIEW_OLLAMA_MODEL)
    args = parser.parse_args()

    try:
        manifest = run_benchmark(
            drafts_path=args.drafts,
            output_dir=args.output,
            model_name=args.model,
        )
    except OllamaUnavailableError as error:
        print(f"Ollama unavailable: {error}")
        return 2

    print(json.dumps(
        manifest.model_dump(mode="json"),
        ensure_ascii=False,
        indent=2,
    ))
    return 0 if manifest.status == "COMPLETED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
