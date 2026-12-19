"""Compare experimental AraBERT and Ollama intent predictions on validation only."""

import argparse
import gc
import hashlib
import json
import math
import platform
import re
import statistics
import time
from pathlib import Path

import requests

from src.data.generation.config import OLLAMA_BASE_URL
from src.data.validate_dataset import IntentType
from src.models.arabert_data import ROOT
from src.models.arabert_weak_data import EXPERIMENTAL_SCOPE, load_weak_candidate


MODEL_NAME = "qwen3.5:4b"
RUN_NAME = "weak-full-seed42-cuda-01"
EXPECTED_COUNT = 251
LABELS = tuple(intent.value for intent in IntentType)
DESCRIPTIONS = {
    "compare_paths": "Compare two distinct majors, jobs, or industries.",
    "ask_admission_score": "Ask about admission scores or eligibility.",
    "ask_salary": "Ask about salary or compensation.",
    "ask_university_info": "Ask for general information about a university.",
    "ask_tuition_fees": "Ask about tuition or study costs.",
    "ask_scholarship": "Ask about scholarships or financial aid.",
    "ask_job_requirements": "Ask about job qualifications or skills.",
    "ask_career_path": "Ask about steps toward a career.",
    "ask_university_location": "Ask where a university is located.",
    "ask_major_courses": "Ask about courses or study plans for a major.",
    "ask_job_opportunities": "Ask about employment opportunities.",
    "out_of_scope": "A request unrelated to education, universities, jobs, or careers.",
}
SYSTEM_PROMPT = (
    "Classify the user's message into exactly one intent. Use only these labels and definitions: "
    + json.dumps(DESCRIPTIONS, ensure_ascii=False)
    + '. Return only a JSON object with one field named "intent".'
)
OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {"intent": {"type": "string", "enum": list(LABELS)}},
    "required": ["intent"],
    "additionalProperties": False,
}
MODEL_FILES = (
    "config.json", "model.safetensors", "special_tokens_map.json",
    "tokenizer.json", "tokenizer_config.json", "vocab.txt",
)


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_labels(config):
    """Validate both mappings from the saved checkpoint without assuming their order."""
    ids, labels = config.get("id2label"), config.get("label2id")
    if not isinstance(ids, dict) or not isinstance(labels, dict):
        raise ValueError("Checkpoint is missing label mappings")
    mapping = {}
    for key, label in ids.items():
        if type(key) is int:
            index = key
        elif isinstance(key, str) and re.fullmatch(r"0|[1-9][0-9]*", key):
            index = int(key)
        else:
            raise ValueError("Invalid checkpoint label ID")
        if index in mapping:
            raise ValueError("Duplicate checkpoint label ID")
        mapping[index] = label
    if set(mapping) != set(range(len(LABELS))):
        raise ValueError("Checkpoint label IDs must be contiguous")
    if any(not isinstance(label, str) for label in mapping.values()):
        raise ValueError("Checkpoint intent labels must be strings")
    if set(mapping.values()) != set(LABELS) or set(labels) != set(LABELS):
        raise ValueError("Checkpoint labels differ from the 12-intent taxonomy")
    if any(type(labels[label]) is not int or labels[label] != index for index, label in mapping.items()):
        raise ValueError("Checkpoint label mappings are not inverses")
    return mapping


def load_inputs(root=ROOT):
    """Validate provenance and fingerprint the exact validation input and checkpoint."""
    root = Path(root).resolve()
    records, data_info = load_weak_candidate(root)
    validation = tuple(record for record in records if record.split.value == "validation")
    if len(validation) != EXPECTED_COUNT or set(record.intent.value for record in validation) != set(LABELS):
        raise ValueError("Validation must contain exactly 251 records covering all 12 intents")
    metadata_path = root / "reports" / "arabert" / "experimental_weak" / RUN_NAME / "metadata.json"
    if metadata_path.resolve() != metadata_path:
        raise ValueError("Training metadata cannot resolve through a symlink")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("status") != "completed" or metadata.get("metrics_scope") != EXPERIMENTAL_SCOPE:
        raise ValueError("Expected a completed experimental training run")
    if metadata["dataset_sha256"]["validation.jsonl"] != data_info["input_sha256"]["validation.jsonl"]:
        raise ValueError("Validation hash differs from the training run")
    if metadata["data_gate"]["manifest_sha256"] != data_info["manifest_sha256"]:
        raise ValueError("Dataset manifest differs from the training run")
    if metadata["task_counts"]["intent"]["validation"] != EXPECTED_COUNT:
        raise ValueError("Training run used a different validation count")
    checkpoint = Path(metadata["tasks"]["intent"]["checkpoint"])
    parent = root / "models" / "arabert" / "experimental_weak" / RUN_NAME / "intent"
    if checkpoint.parent != parent or checkpoint.resolve() != checkpoint:
        raise ValueError("Unexpected or symlinked intent checkpoint")
    files = [checkpoint / name for name in MODEL_FILES]
    if any(path.resolve() != path or not path.is_file() for path in files):
        raise ValueError("Checkpoint files are missing or resolve through symlinks")
    checkpoint_config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    mapping = checkpoint_labels(checkpoint_config)
    if set(DESCRIPTIONS) != set(LABELS):
        raise ValueError("Prompt labels differ from the 12-intent taxonomy")
    return validation, {
        "validation_sha256": data_info["input_sha256"]["validation.jsonl"],
        "manifest_sha256": data_info["manifest_sha256"],
        "provenance_sha256": data_info["input_sha256"]["provenance.jsonl"],
        "validation_provenance": data_info["counts"]["validation"],
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": {path.name: _sha256(path) for path in files},
        "checkpoint_id2label": mapping,
        "checkpoint_label2id": checkpoint_config["label2id"],
        "max_length": metadata["config"]["max_length"],
        "record_ids": [record.id for record in validation],
    }


def _object_without_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def parse_qwen(content):
    if not isinstance(content, str):
        raise ValueError("Ollama response content is not a string")
    payload = json.loads(content, object_pairs_hook=_object_without_duplicate_keys)
    if not isinstance(payload, dict) or set(payload) != {"intent"}:
        raise ValueError("Ollama response must contain only an intent field")
    intent = payload["intent"]
    if not isinstance(intent, str) or intent not in LABELS:
        raise ValueError("Ollama intent is missing or outside the taxonomy")
    return intent


def evaluate_records(records, predict):
    results = []
    for record in records:
        start = time.perf_counter()
        try:
            prediction = predict(record.normalized_text)
            if prediction not in LABELS:
                raise ValueError("Prediction is outside the taxonomy")
            error = None
        except (ValueError, RuntimeError, requests.RequestException) as exc:
            prediction = None
            error = {"type": type(exc).__name__, "message": str(exc)}
        results.append({
            "id": record.id, "gold": record.intent.value, "prediction": prediction,
            "latency_ms": (time.perf_counter() - start) * 1000, "error": error,
        })
    return results


def paired_results(records, arabert, qwen):
    expected = [record.id for record in records]
    for results in (arabert, qwen):
        if [item["id"] for item in results] != expected:
            raise ValueError("Both systems must use the same validation records in the same order")
        if any(item["gold"] != record.intent.value for item, record in zip(results, records)):
            raise ValueError("Prediction gold labels do not match the validation records")
    return [
        {"metrics_scope": EXPERIMENTAL_SCOPE, "id": a["id"], "gold": a["gold"], "arabert": a, "qwen": q}
        for a, q in zip(arabert, qwen)
    ]


def metrics(results):
    if not results:
        raise ValueError("Cannot score empty predictions")
    f1 = {}
    for label in LABELS:
        tp = sum(row["gold"] == label and row["prediction"] == label for row in results)
        fp = sum(row["gold"] != label and row["prediction"] == label for row in results)
        fn = sum(row["gold"] == label and row["prediction"] != label for row in results)
        f1[label] = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    latencies = sorted(row["latency_ms"] for row in results)
    return {
        "accuracy": sum(row["prediction"] == row["gold"] for row in results) / len(results),
        "macro_f1": sum(f1.values()) / len(LABELS),
        "per_intent_f1": f1,
        "failure_count": sum(row["prediction"] is None for row in results),
        "failure_rate": sum(row["prediction"] is None for row in results) / len(results),
        "support_by_intent": {label: sum(row["gold"] == label for row in results) for label in LABELS},
        "latency_ms": {
            "p50": statistics.median(latencies),
            "p95": latencies[math.ceil(0.95 * len(latencies)) - 1],
            "includes_failures": True,
        },
    }


def _ollama_identity():
    response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=10)
    response.raise_for_status()
    models = response.json().get("models", [])
    matches = [model for model in models if model.get("name") == MODEL_NAME]
    if len(matches) != 1 or not matches[0].get("digest"):
        raise ValueError(f"Local Ollama model or digest unavailable: {MODEL_NAME}")
    version = requests.get(f"{OLLAMA_BASE_URL}/api/version", timeout=10)
    version.raise_for_status()
    return {"name": MODEL_NAME, "digest": matches[0]["digest"], "ollama_version": version.json()["version"]}


def _qwen_predict(text):
    response = requests.post(
        f"{OLLAMA_BASE_URL}/api/chat",
        json={
            "model": MODEL_NAME, "stream": False, "think": False, "format": OUTPUT_SCHEMA,
            "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": text}],
            "options": {"temperature": 0, "seed": 42, "num_predict": 64},
        },
        timeout=30,
    )
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict) or not isinstance(payload.get("message"), dict):
        raise ValueError("Malformed Ollama response envelope")
    return parse_qwen(payload["message"].get("content"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-inputs", action="store_true", help="Validate inputs without running inference")
    parser.add_argument("--run-name", help="New comparison report directory name")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args(argv)
    records, info = load_inputs()
    if args.check_inputs:
        print(json.dumps({key: value for key, value in info.items() if key != "record_ids"}, indent=2))
        return 0
    if not args.run_name or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.run_name):
        parser.error("A safe, new --run-name is required")
    output = Path(ROOT).resolve() / "reports" / "intent_comparison" / args.run_name
    if output.resolve() != output or output.exists():
        raise FileExistsError(f"Comparison output is symlinked or already exists: {output}")
    ollama_info = _ollama_identity()
    import torch
    import transformers
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    output.mkdir(parents=True, exist_ok=False)
    report_path = output / "report.json"
    report = {
        "status": "in_progress", "metrics_scope": EXPERIMENTAL_SCOPE,
        "biases": [
            "All validation labels are unreviewed AI-generated weak labels.",
            "Qwen was configured as the draft-generation model; this can bias its evaluation.",
            "AraBERT checkpoint selection used this same validation set, creating model-selection bias.",
        ],
        "input": info, "ollama": ollama_info, "prompt": SYSTEM_PROMPT,
        "ollama_request": {
            "format": OUTPUT_SCHEMA, "think": False,
            "options": {"temperature": 0, "seed": 42, "num_predict": 64}, "timeout_seconds": 30,
        },
        "device": args.device, "python_version": platform.python_version(),
        "torch_version": torch.__version__, "transformers_version": transformers.__version__,
        "device_name": torch.cuda.get_device_name(0) if args.device == "cuda" else platform.processor(),
        "cuda_version": torch.version.cuda,
        "latency_method": (
            "Single-record wall-clock inference including preprocessing; warm-up excluded; failures included. "
            "Ollama includes local service overhead and may use different device offloading."
        ),
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    checkpoint = Path(info["checkpoint"])
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint, local_files_only=True).to(args.device)
    model.eval()
    mapping = checkpoint_labels(model.config.to_dict())
    if mapping != info["checkpoint_id2label"]:
        raise RuntimeError("Loaded model label mappings differ from the checkpoint preflight")

    def arabert_predict(text):
        if args.device == "cuda":
            torch.cuda.synchronize()
        inputs = tokenizer(text, return_tensors="pt", truncation=False)
        if inputs["input_ids"].shape[1] > info["max_length"]:
            raise ValueError("Input exceeds the training maximum length")
        with torch.inference_mode():
            logits = model(**{key: value.to(args.device) for key, value in inputs.items()}).logits
            if logits.shape != (1, len(LABELS)):
                raise ValueError("Unexpected intent model output shape")
            prediction = int(logits.argmax(dim=-1).item())
        if args.device == "cuda":
            torch.cuda.synchronize()
        return mapping[prediction]

    report["arabert_warmup"] = evaluate_records(records[:1], arabert_predict)[0]
    arabert_results = evaluate_records(records, arabert_predict)
    del model, tokenizer
    gc.collect()
    if args.device == "cuda":
        torch.cuda.empty_cache()
    report["qwen_warmup"] = evaluate_records(records[:1], _qwen_predict)[0]
    qwen_results = evaluate_records(records, _qwen_predict)
    paired = paired_results(records, arabert_results, qwen_results)
    if _ollama_identity() != ollama_info or load_inputs()[1] != info:
        raise RuntimeError("Model or data changed during evaluation")
    with (output / "predictions.jsonl").open("x", encoding="utf-8", newline="\n") as file:
        for item in paired:
            file.write(json.dumps(item, ensure_ascii=False) + "\n")
    report["status"] = "completed"
    report["record_count"] = len(paired)
    report["metrics"] = {"arabert": metrics(arabert_results), "qwen": metrics(qwen_results)}
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Experimental comparison report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
