"""Compare three systems on experimental weak-label validation, not a gold test."""

import argparse
import json
import logging
import platform
import re
import time
from collections import Counter
from pathlib import Path

import torch
import transformers
from pydantic import ValidationError

import src.api.qwen as qwen
import src.evaluation.compare_fewshot_intents as few_shot
from src.api.inference import (
    INTENT_CHECKPOINT,
    SLOT_CHECKPOINT,
    AraBertInference,
    InvalidInputError,
    slot_checkpoint_labels,
)
from src.data.normalization import normalize_text
from src.evaluation.compare_intents import (
    EXPECTED_COUNT,
    REMEDIATION_COUNT,
    LABELS,
    MODEL_FILES,
    RUN_NAME,
    _ollama_identity,
    _sha256,
)
from src.evaluation.unified_metrics import error_analysis, score_system, validate_paired_rows
from src.models.arabert_data import ROOT
from src.models.arabert_weak_data import EXPERIMENTAL_SCOPE


LOGGER = logging.getLogger(__name__)
SYSTEMS = ("arabert", "qwen_zero_shot", "qwen_few_shot")
SLOT_SUPPORT = {"arabert": True, "qwen_zero_shot": True, "qwen_few_shot": False}
LATENCY_SCOPE = {"arabert": "intent_and_slots", "qwen_zero_shot": "intent_and_slots", "qwen_few_shot": "intent_only"}
CODE_FILES = (
    "src/api/inference.py", "src/api/qwen.py", "src/data/normalization.py",
    "src/data/validate_dataset.py", "src/data/generation/config.py",
    "src/models/arabert_data.py", "src/models/arabert_weak_data.py",
    "src/evaluation/compare_intents.py", "src/evaluation/compare_fewshot_intents.py",
    "src/evaluation/unified.py", "src/evaluation/unified_metrics.py",
)


def load_evaluation_inputs(*, use_remediation=False):
    records, info, examples, train_hash, provenance = (
        few_shot.load_few_shot_inputs(use_remediation=True)
        if use_remediation else few_shot.load_few_shot_inputs()
    )
    count = REMEDIATION_COUNT if use_remediation else EXPECTED_COUNT
    if len(records) != count or [record.id for record in records] != info["record_ids"]:
        raise ValueError(f"Expected the same ordered {count} validation records")
    if any(record.split.value != "validation" for record in records):
        raise ValueError("Only validation records may be evaluated")
    return records, info, examples, train_hash, provenance


def checkpoint_identity(info):
    metadata_path = ROOT / "reports" / "arabert" / "experimental_weak" / RUN_NAME / "metadata.json"
    if metadata_path.resolve() != metadata_path:
        raise ValueError("Training metadata cannot resolve through a symlink")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("status") != "completed" or metadata.get("metrics_scope") != EXPERIMENTAL_SCOPE:
        raise ValueError("Expected completed experimental training metadata")
    paths = {"intent": Path(info["checkpoint"]), "slot": Path(metadata["tasks"]["slot"]["checkpoint"])}
    if paths["intent"] != INTENT_CHECKPOINT or paths["slot"] != SLOT_CHECKPOINT:
        raise ValueError("Selected checkpoints differ from the experimental inference checkpoints")
    checkpoints = {}
    for task, path in paths.items():
        files = [path / name for name in MODEL_FILES]
        if path.resolve() != path or any(file.resolve() != file or not file.is_file() for file in files):
            raise ValueError(f"{task} checkpoint files are missing or symlinked")
        checkpoints[task] = {"path": str(path), "sha256": {file.name: _sha256(file) for file in files}}
    if checkpoints["intent"]["sha256"] != info["checkpoint_sha256"]:
        raise RuntimeError("Intent checkpoint changed during preflight")
    slot_config = json.loads((paths["slot"] / "config.json").read_text(encoding="utf-8"))
    checkpoints["intent"]["id2label"] = info["checkpoint_id2label"]
    checkpoints["slot"]["id2label"] = slot_checkpoint_labels(slot_config)
    return {
        "model_name": metadata["model_name"], "model_revision": metadata["model_revision"],
        "checkpoints": checkpoints,
    }


def code_hashes():
    return {path: _sha256(ROOT.joinpath(*path.split("/"))) for path in CODE_FILES}


def prompt_configuration(examples, provenance):
    demonstrations = [
        {
            "id": record.id, "intent": record.intent.value, "split": record.split.value,
            "language": record.language.value, **provenance[record.id],
        }
        for record in examples
    ]
    return {
        "qwen_zero_shot": {
            "model": qwen.MODEL_NAME, "system_prompt": qwen.SYSTEM_PROMPT,
            "format": qwen.QwenRawPrediction.model_json_schema(),
            "options": {"temperature": 0, "seed": 42, "num_predict": 384},
            "timeout_seconds": 90, "think": False,
            "offset_alignment": {
                "text": "normalized_text",
                "matching": "exact_unique_including_overlaps",
                "duplicate_slots": "reject",
                "indices": "python_start_inclusive_end_exclusive",
            },
        },
        "qwen_few_shot": {
            "model": few_shot.MODEL_NAME, "system_prompt": few_shot.FEW_SHOT_SYSTEM_PROMPT,
            "format": few_shot.OUTPUT_SCHEMA, "options": dict(few_shot.OPTIONS),
            "timeout_seconds": few_shot.TIMEOUT_SECONDS, "think": False,
            "demonstrations": demonstrations,
        },
    }


def _prediction(system, text, predict):
    raw = predict(text)
    if system == "qwen_few_shot":
        if not isinstance(raw, str) or raw not in LABELS:
            raise few_shot.FewShotMalformedResponse("Invalid few-shot intent")
        return {"intent": raw, "slots": None}
    if (
        not isinstance(raw, dict) or set(raw) != {"normalized_text", "intent", "slots"}
        or raw.get("normalized_text") != text
    ):
        if system == "qwen_zero_shot":
            raise qwen.QwenInvalidResponse(
                "Invalid or inconsistent model prediction",
                category=qwen.QwenErrorCategory.MISSING_OR_INVALID_FIELDS,
            )
        raise ValueError("Invalid or inconsistent model prediction")
    try:
        payload = {"intent": raw.get("intent"), "slots": raw.get("slots")}
        prediction = qwen.QwenPrediction.model_validate(payload, context={"normalized_text": text})
    except ValidationError as exc:
        if system == "qwen_zero_shot":
            category = qwen.validation_error_category(exc)
            raise qwen.QwenInvalidResponse(
                "Invalid model prediction", category=category,
                offset_diagnostic=qwen.offset_error_diagnostic(exc, payload, text)
                if category == qwen.QwenErrorCategory.INVALID_OFFSETS else None,
            ) from exc
        raise
    return prediction.model_dump(mode="json")


def evaluate_record(record, system, predict, device):
    text = normalize_text(record.text)
    if text != record.normalized_text:
        raise ValueError("Validation normalization changed")
    gold = {"intent": record.intent.value, "slots": [slot.model_dump(mode="json") for slot in record.slots]}
    if system == "arabert" and device == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    prediction, error = None, None
    try:
        try:
            prediction = _prediction(system, text, predict)
        finally:
            if system == "arabert" and device == "cuda":
                torch.cuda.synchronize()
    except qwen.QwenInvalidResponse as exc:
        error = {"kind": "malformed_output", "message": "Model output failed validation.", "category": exc.category.value}
        if exc.offset_diagnostic is not None:
            error["offset_diagnostic"] = exc.offset_diagnostic.model_dump(mode="json", exclude_none=True)
    except few_shot.FewShotMalformedResponse as exc:
        category = qwen.QwenErrorCategory.INVALID_JSON if isinstance(exc.__cause__, json.JSONDecodeError) else qwen.QwenErrorCategory.UNKNOWN_ERROR
        error = {"kind": "malformed_output", "message": "Model output failed validation.", "category": category.value}
    except qwen.QwenUnavailable as exc:
        error = {"kind": "api_failure", "message": "Local model request failed.", "category": exc.category.value}
    except few_shot.FewShotAPIError as exc:
        error = {
            "kind": "api_failure", "message": "Local model request failed.",
            "category": qwen.request_error_category(exc.__cause__).value,
        }
    except InvalidInputError:
        error = {"kind": "invalid_input", "message": "Input exceeds the model limit or is empty."}
    except (ValueError, RuntimeError) as exc:
        LOGGER.warning("%s inference failed (%s)", system, type(exc).__name__)
        error = {"kind": "inference_failure", "message": "Model inference or prediction validation failed."}
        if system.startswith("qwen_"):
            error["category"] = qwen.QwenErrorCategory.UNKNOWN_ERROR.value
    except Exception:
        if not system.startswith("qwen_"):
            raise
        error = {
            "kind": "inference_failure", "message": "Model inference or prediction validation failed.",
            "category": qwen.QwenErrorCategory.UNKNOWN_ERROR.value,
        }
    return {
        "metrics_scope": EXPERIMENTAL_SCOPE, "system": system, "id": record.id,
        "language": record.language.value, "latency_scope": LATENCY_SCOPE[system],
        "gold": gold, "prediction": prediction if error is None else None,
        "status": "success" if error is None else "failure",
        "error": error, "latency_ms": (time.perf_counter() - start) * 1000,
    }


def _write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _safe_error_analysis(row, slots_supported):
    for error in error_analysis([row], slots_supported):
        for field in ("missing_slots", "extra_slots"):
            if error[field] is not None:
                counts = Counter()
                for slot in error[field]:
                    counts[slot["name"]] += slot["count"]
                error[field] = [{"name": name, "count": count} for name, count in sorted(counts.items())]
        yield error


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-inputs", action="store_true", help="Validate inputs without inference or Ollama")
    parser.add_argument("--use-remediation", action="store_true", help="Evaluate the verified experimental remediation subset")
    parser.add_argument("--run-name", help="New unified report directory name")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args(argv)
    if not args.check_inputs and (
        not args.run_name or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.run_name)
    ):
        parser.error("A safe, new --run-name is required")
    records, info, examples, train_hash, provenance = (
        load_evaluation_inputs(use_remediation=True) if args.use_remediation else load_evaluation_inputs()
    )
    checkpoints = checkpoint_identity(info)
    source_hashes = code_hashes()
    if args.check_inputs:
        summary = {
            "metrics_scope": EXPERIMENTAL_SCOPE, "record_count": len(records),
            "validation_sha256": info["validation_sha256"], "train_sha256": train_hash,
            "checkpoints": checkpoints, "demonstration_ids": [record.id for record in examples],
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
    output = Path(ROOT).resolve() / "reports" / "unified_evaluation" / args.run_name
    if output.resolve() != output or output.exists():
        raise FileExistsError(f"Unified output is symlinked or already exists: {output}")
    ollama_info = _ollama_identity()
    model = AraBertInference.load(args.device, Path(info["checkpoint"]), SLOT_CHECKPOINT)
    if (
        model.intent_labels != checkpoints["checkpoints"]["intent"]["id2label"]
        or model.slot_labels != checkpoints["checkpoints"]["slot"]["id2label"]
    ):
        raise RuntimeError("Loaded checkpoint mappings differ from preflight")
    predictors = {
        "arabert": model.predict,
        "qwen_zero_shot": qwen.predict_qwen,
        "qwen_few_shot": lambda text: few_shot.predict_few_shot(text, examples),
    }
    output.mkdir(parents=True, exist_ok=False)
    report_path = output / "report.json"
    report = {
        "status": "in_progress", "metrics_scope": EXPERIMENTAL_SCOPE,
        "limitations": [
            "Experimental AI-generated weak-label validation, not an independent human benchmark.",
            "AraBERT checkpoint selection used this validation set; Qwen was used for draft generation.",
            "The AraBERT slot checkpoint was selected using only token-aligned validation records.",
            "Joint zero-shot and intent-only few-shot prompts differ, so their latency and scores are not a controlled prompt comparison.",
            "The synthetic holdout is not read.",
        ],
        "validation": info, "train_sha256": train_hash, "arabert": checkpoints, "ollama": ollama_info,
        "prompt_configuration": prompt_configuration(examples, provenance),
        "code_sha256": source_hashes, "device": args.device,
        "python_version": platform.python_version(), "torch_version": torch.__version__,
        "transformers_version": transformers.__version__, "cuda_version": torch.version.cuda,
        "device_name": torch.cuda.get_device_name(0) if args.device == "cuda" else platform.processor(),
        "latency_method": (
            "Wall-clock per request after shared normalization; includes failures and serving overhead. "
            "One warm-up per system is excluded. p50 is the median; p95 is nearest rank."
        ),
    }
    _write_json(report_path, report)
    results, warmups = {}, {}
    predictions_path = output / "predictions.jsonl"
    errors_path = output / "error_analysis.jsonl"
    with predictions_path.open("x", encoding="utf-8", newline="\n") as predictions_file, errors_path.open(
        "x", encoding="utf-8", newline="\n"
    ) as errors_file:
        for system in SYSTEMS:
            warmup = evaluate_record(records[0], system, predictors[system], args.device)
            warmups[system] = {
                key: warmup[key]
                for key in ("metrics_scope", "system", "id", "status", "error", "latency_ms", "latency_scope")
            }
            rows = []
            for record in records:
                row = evaluate_record(record, system, predictors[system], args.device)
                rows.append(row)
                predictions_file.write(json.dumps(row, ensure_ascii=False) + "\n")
                for error in _safe_error_analysis(row, SLOT_SUPPORT[system]):
                    errors_file.write(json.dumps(error, ensure_ascii=False) + "\n")
                predictions_file.flush()
                errors_file.flush()
            results[system] = rows
    validate_paired_rows(records, results)
    if _ollama_identity() != ollama_info:
        raise RuntimeError("Ollama model changed during evaluation")
    final_inputs = load_evaluation_inputs(use_remediation=True) if args.use_remediation else load_evaluation_inputs()
    if final_inputs != (records, info, examples, train_hash, provenance):
        raise RuntimeError("Validation or demonstration inputs changed during evaluation")
    if checkpoint_identity(info) != checkpoints or code_hashes() != source_hashes:
        raise RuntimeError("Checkpoint or evaluation code changed during evaluation")
    report["warmups"] = warmups
    report["record_count"] = len(records)
    report["systems"] = {}
    for system in SYSTEMS:
        scores = score_system(results[system], SLOT_SUPPORT[system])
        scores["latency_scope"] = LATENCY_SCOPE[system]
        report["systems"][system] = scores
    report["status"] = "completed"
    _write_json(report_path, report)
    print(f"Experimental unified report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
