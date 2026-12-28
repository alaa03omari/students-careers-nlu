"""Evaluate a training-only few-shot Qwen intent baseline on weak validation."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import requests

from src.data.generation.config import OLLAMA_BASE_URL
from src.data.normalization import normalize_text
from src.evaluation.compare_intents import (
    LABELS,
    MODEL_NAME,
    OUTPUT_SCHEMA,
    SYSTEM_PROMPT,
    _ollama_identity,
    evaluate_records,
    load_inputs,
    metrics,
    parse_qwen,
)
from src.models.arabert_data import ROOT
from src.models.arabert_weak_data import CANDIDATE_DIRECTORY, EXPERIMENTAL_SCOPE, load_weak_candidate


TRACK = "qwen_few_shot"
FEW_SHOT_EXAMPLES = (
    ("MSG_0001", "compare_paths"),
    ("HUM-02f324d7ddaf28bd724c4a63c28b307ac04e7c6afa0ed4972c64a3d5ef102535", "ask_admission_score"),
    ("DRAFT-361d19f059d35622337a9c4e151f3eada3c93ce3754459e2877587277461718a", "ask_salary"),
    ("DRAFT-206682572c0e49a710033b3170f9c92f18f71e9a8203f14f53edb1c254db0fb4", "ask_tuition_fees"),
    ("DRAFT-0f8d983287d00281776b73f0ed77cb251b4da8a66a0a291d3256ea62c68dd72b", "ask_scholarship"),
    ("DRAFT-07c6d5bc2b3c94b8f9b63444f37d59ad40f2eb46ef277a10113145ee4dac53f9", "ask_job_requirements"),
    ("DRAFT-07ac6368a3a28ab35e7764d15df589dc3cf03dec5f1a8aa4eba9cd9e1777813f", "ask_major_courses"),
    ("DRAFT-05b20c0fc09043e5f9df60aa18531296ac3483e65cb9c43b0a97e4569894bce9", "out_of_scope"),
)
FEW_SHOT_SYSTEM_PROMPT = SYSTEM_PROMPT + " The following training examples demonstrate the required format."
OPTIONS = {"temperature": 0, "seed": 42, "num_predict": 64}
TIMEOUT_SECONDS = 30


class FewShotMalformedResponse(ValueError):
    """Ollama returned a malformed or invalid prediction."""


class FewShotAPIError(RuntimeError):
    """The local Ollama request failed."""


def select_examples(records, validation):
    """Select fixed demonstrations, rejecting missing, changed, or leaked records."""
    train = {record.id: record for record in records if record.split.value == "train"}
    validation_ids = {record.id for record in validation}
    validation_texts = {record.normalized_text.casefold() for record in validation}
    examples = []
    for record_id, intent in FEW_SHOT_EXAMPLES:
        record = train.get(record_id)
        if record is None or record.intent.value != intent or intent not in LABELS:
            raise ValueError(f"Fixed training demonstration missing or changed: {record_id}")
        if record.id in validation_ids or record.normalized_text.casefold() in validation_texts:
            raise ValueError(f"Training demonstration overlaps validation: {record_id}")
        examples.append(record)
    return tuple(examples)


def training_provenance(root, examples, expected_hash):
    root = Path(root).resolve()
    path = root / "data" / "processed" / CANDIDATE_DIRECTORY / "provenance.jsonl"
    if path.resolve() != path:
        raise ValueError("Demonstration provenance cannot resolve through a symlink")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_hash:
        raise RuntimeError("Demonstration provenance changed during preflight")
    expected_ids = {record.id for record in examples}
    selected = {}
    for line in data.splitlines():
        item = json.loads(line)
        if item.get("id") not in expected_ids:
            continue
        if (
            item["id"] in selected or item.get("output_split") != "train"
            or item.get("original_split") != "train"
        ):
            raise ValueError(f"Demonstration is not exclusively from training: {item['id']}")
        selected[item["id"]] = {
            "original_split": item["original_split"],
            "origin": item["origin"],
            "human_review_status": item["human_review_status"],
        }
    if set(selected) != expected_ids:
        raise ValueError("Missing training demonstration provenance")
    return selected


def load_few_shot_inputs(root=ROOT, *, use_remediation=False):
    validation, info = load_inputs(root, use_remediation=True) if use_remediation else load_inputs(root)
    records, data_info = load_weak_candidate(root)
    if (
        info["manifest_sha256"] != data_info["manifest_sha256"]
        or info.get("original_validation_sha256", info["validation_sha256"])
        != data_info["input_sha256"]["validation.jsonl"]
        or info["provenance_sha256"] != data_info["input_sha256"]["provenance.jsonl"]
    ):
        raise RuntimeError("Training and validation inputs changed during preflight")
    excluded = set(info["quarantined_ids"]) if use_remediation else set()
    if [record.id for record in records if record.split.value == "validation" and record.id not in excluded] != info["record_ids"]:
        raise ValueError("Validation records differ between input loads")
    examples = select_examples(records, validation)
    provenance = training_provenance(root, examples, info["provenance_sha256"])
    return validation, info, examples, data_info["input_sha256"]["train.jsonl"], provenance


def prompt_messages(examples, text):
    messages = [{"role": "system", "content": FEW_SHOT_SYSTEM_PROMPT}]
    for record in examples:
        messages.extend([
            {"role": "user", "content": record.normalized_text},
            {"role": "assistant", "content": json.dumps({"intent": record.intent.value})},
        ])
    messages.append({"role": "user", "content": normalize_text(text)})
    return messages


def predict_few_shot(text, examples):
    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json={
                "model": MODEL_NAME, "stream": False, "think": False, "format": OUTPUT_SCHEMA,
                "messages": prompt_messages(examples, text), "options": OPTIONS,
            },
            timeout=TIMEOUT_SECONDS,
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        raise FewShotAPIError("Local Ollama request failed") from exc
    try:
        payload = response.json()
    except ValueError as exc:
        raise FewShotMalformedResponse("Ollama returned invalid JSON") from exc
    if (
        not isinstance(payload, dict) or payload.get("done") is not True
        or payload.get("done_reason") == "length" or not isinstance(payload.get("message"), dict)
    ):
        raise FewShotMalformedResponse("Ollama returned an incomplete or invalid response")
    try:
        return parse_qwen(payload["message"].get("content"))
    except ValueError as exc:
        raise FewShotMalformedResponse("Ollama returned an invalid intent prediction") from exc


def few_shot_metrics(results):
    result = metrics(results)
    result["malformed_response_count"] = sum(
        row["error"] is not None and row["error"]["type"] == FewShotMalformedResponse.__name__
        for row in results
    )
    result["api_failure_count"] = sum(
        row["error"] is not None and row["error"]["type"] == FewShotAPIError.__name__
        for row in results
    )
    result["other_failure_count"] = (
        result["failure_count"] - result["malformed_response_count"] - result["api_failure_count"]
    )
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-inputs", action="store_true", help="Validate inputs without inference")
    parser.add_argument("--use-remediation", action="store_true", help="Evaluate the verified experimental remediation subset")
    parser.add_argument("--run-name", help="New report directory name beginning with fewshot-")
    args = parser.parse_args(argv)
    validation, info, examples, train_hash, provenance = (
        load_few_shot_inputs(use_remediation=True) if args.use_remediation else load_few_shot_inputs()
    )
    demonstrations = [
        {
            "id": record.id, "split": record.split.value, "language": record.language.value,
            "normalized_text": record.normalized_text, "intent": record.intent.value,
            **provenance[record.id],
        }
        for record in examples
    ]
    if args.check_inputs:
        summary = {
            "track": TRACK, "metrics_scope": EXPERIMENTAL_SCOPE,
            "validation_sha256": info["validation_sha256"], "train_sha256": train_hash,
            "demonstrations": demonstrations,
        }
        if args.use_remediation:
            summary.update({
                key: info[key] for key in (
                    "validation_count", "original_validation_sha256", "original_validation_count",
                    "remediation_status", "validation_limitations",
                )
            })
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    if not args.run_name or not re.fullmatch(r"fewshot-[A-Za-z0-9][A-Za-z0-9_.-]*", args.run_name):
        parser.error("A safe, new --run-name beginning with fewshot- is required")
    output = Path(ROOT).resolve() / "reports" / "intent_comparison" / args.run_name
    if output.resolve() != output or output.exists():
        raise FileExistsError(f"Comparison output is symlinked or already exists: {output}")
    ollama_info = _ollama_identity()
    output.mkdir(parents=True, exist_ok=False)
    report_path = output / "report.json"
    report = {
        "status": "in_progress", "track": TRACK, "metrics_scope": EXPERIMENTAL_SCOPE,
        "biases": [
            "Validation labels are unreviewed AI-generated weak labels, not independent gold.",
            "Qwen was configured as the draft-generation model; this can bias its evaluation.",
            "AraBERT checkpoint selection used the same validation set.",
        ],
        "input": info, "train_sha256": train_hash, "demonstrations": demonstrations,
        "ollama": ollama_info, "system_prompt": FEW_SHOT_SYSTEM_PROMPT,
        "ollama_request": {
            "format": OUTPUT_SCHEMA, "think": False, "options": OPTIONS,
            "timeout_seconds": TIMEOUT_SECONDS,
        },
        "latency_method": (
            "Single-record wall-clock inference including preprocessing; warm-up excluded; failures included. "
            "Ollama includes local service overhead and may use different device offloading."
        ),
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    predict = lambda text: predict_few_shot(text, examples)
    report["warmup"] = evaluate_records(validation[:1], predict)[0]
    results = evaluate_records(validation, predict)
    if _ollama_identity() != ollama_info:
        raise RuntimeError("Ollama model changed during evaluation")
    final_validation, final_info, final_examples, final_train_hash, final_provenance = (
        load_few_shot_inputs(use_remediation=True) if args.use_remediation else load_few_shot_inputs()
    )
    if (
        final_info != info or final_train_hash != train_hash
        or final_validation != validation or final_examples != examples or final_provenance != provenance
    ):
        raise RuntimeError("Model or data changed during evaluation")
    with (output / "predictions.jsonl").open("x", encoding="utf-8", newline="\n") as file:
        for item in results:
            file.write(json.dumps({
                "track": TRACK, "metrics_scope": EXPERIMENTAL_SCOPE, **item,
            }, ensure_ascii=False) + "\n")
    report["status"] = "completed"
    report["record_count"] = len(results)
    report["metrics"] = few_shot_metrics(results)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Experimental {TRACK} report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
