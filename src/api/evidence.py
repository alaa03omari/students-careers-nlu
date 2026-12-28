"""Read the recorded weak-validation evidence without accessing test records."""

import hashlib
import json
import math
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from src.evaluation.unified_metrics import score_system
from src.models.arabert_data import ROOT


REPORT_PATH = Path("reports/unified_evaluation/unified-weak-val-20261219T154315Z/report.json")
MANIFEST_PATH = Path("data/processed/weak-label-candidate-20261219T133806Z-d5bb0b83/manifest.json")
PREDICTIONS_PATH = REPORT_PATH.parent / "predictions.jsonl"


class _Counts(BaseModel):
    true_positives: int = Field(ge=0)
    false_positives: int = Field(ge=0)
    false_negatives: int = Field(ge=0)


class _Latency(BaseModel):
    p50: float = Field(ge=0, allow_inf_nan=False)
    p95: float = Field(ge=0, allow_inf_nan=False)
    includes_failures: bool


class _System(BaseModel):
    accuracy: float = Field(ge=0, le=1, allow_inf_nan=False)
    slot_counts: _Counts
    slot_f1: float | None = Field(ge=0, le=1, allow_inf_nan=False)
    full_message_accuracy: float = Field(ge=0, le=1, allow_inf_nan=False)
    out_of_scope_recall: float | None = Field(ge=0, le=1, allow_inf_nan=False)
    failure_count: int = Field(ge=0)
    latency_ms: _Latency
    support_by_intent: dict[str, int]
    latency_scope: Literal["intent_and_slots"]


class _Provenance(BaseModel):
    count: int = Field(ge=1)
    unreviewed: int = Field(ge=0)
    ai_generated: int = Field(ge=0)


class _Validation(BaseModel):
    manifest_sha256: str
    validation_sha256: str
    validation_provenance: _Provenance
    record_ids: list[str]


class _Report(BaseModel):
    status: Literal["completed"]
    metrics_scope: Literal["experimental_weak_supervision"]
    record_count: int = Field(ge=1)
    device: str
    validation: _Validation
    systems: dict[str, _System | dict]


class _Distribution(BaseModel):
    count: int = Field(ge=0)
    intent: dict[str, int]
    language: dict[str, int]


class _Manifest(BaseModel):
    status: Literal["PROVISIONAL_WEAK_LABELS_NOT_APPROVED_FOR_TRAINING"]
    distributions: dict[str, _Distribution]


def load_evidence(root: Path = ROOT) -> dict:
    report_bytes = (root / REPORT_PATH).read_bytes()
    manifest_bytes = (root / MANIFEST_PATH).read_bytes()
    report = _Report.model_validate(json.loads(report_bytes))
    manifest = _Manifest.model_validate(json.loads(manifest_bytes))
    if hashlib.sha256(manifest_bytes).hexdigest() != report.validation.manifest_sha256:
        raise ValueError("Evaluation manifest does not match the recorded report")
    distributions = manifest.distributions
    if not {"train", "validation", "test"} <= distributions.keys():
        raise ValueError("Evaluation manifest is missing split distributions")
    validation = distributions["validation"]
    provenance = report.validation.validation_provenance
    if (validation.count != report.record_count or provenance.count != report.record_count
            or provenance.unreviewed != report.record_count or provenance.ai_generated != report.record_count
            or len(report.validation.record_ids) != report.record_count
            or len(set(report.validation.record_ids)) != report.record_count):
        raise ValueError("Evaluation validation provenance is inconsistent")
    for distribution in distributions.values():
        if (any(value < 0 for value in (*distribution.intent.values(), *distribution.language.values()))
                or sum(distribution.intent.values()) != distribution.count
                or sum(distribution.language.values()) != distribution.count):
            raise ValueError("Evaluation split distribution is inconsistent")

    with (root / PREDICTIONS_PATH).open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file if line.strip()]
    systems = {}
    reference_gold = None
    for name in ("arabert", "qwen_zero_shot"):
        system = _System.model_validate(report.systems[name])
        selected = [row for row in rows if row["system"] == name]
        if [row["id"] for row in selected] != report.validation.record_ids:
            raise ValueError("Recorded prediction IDs differ from the validation report")
        gold = [row["gold"] for row in selected]
        if reference_gold is not None and gold != reference_gold:
            raise ValueError("Recorded systems use different reference labels")
        reference_gold = gold
        calculated = score_system(selected, slots_supported=True)
        for key in ("accuracy", "slot_counts", "slot_f1", "full_message_accuracy",
                    "out_of_scope_recall", "latency_ms", "failure_count", "support_by_intent"):
            expected = system.slot_counts.model_dump() if key == "slot_counts" else getattr(system, key)
            if key == "latency_ms":
                expected = system.latency_ms.model_dump()
            if calculated[key] != expected:
                raise ValueError(f"Recorded {name} metric does not match saved predictions: {key}")
        if (system.support_by_intent != validation.intent or system.failure_count > report.record_count
                or not system.latency_ms.includes_failures or system.latency_ms.p95 < system.latency_ms.p50):
            raise ValueError("Evaluation system support or latency is inconsistent")
        counts = system.slot_counts
        tp, fp, fn = counts.true_positives, counts.false_positives, counts.false_negatives
        denominator = 2 * tp + fp + fn
        expected_f1 = 2 * tp / denominator if denominator else None
        if expected_f1 is None:
            valid_f1 = system.slot_f1 is None
        else:
            valid_f1 = system.slot_f1 is not None and math.isclose(expected_f1, system.slot_f1, rel_tol=1e-12)
        if not valid_f1:
            raise ValueError("Evaluation slot F1 does not match the recorded counts")
        systems[name] = {
            "intent_accuracy": system.accuracy,
            "slot_precision": tp / (tp + fp) if tp + fp else None,
            "slot_recall": tp / (tp + fn) if tp + fn else None,
            "slot_f1": system.slot_f1,
            "slot_counts": counts.model_dump(),
            "full_message_accuracy": system.full_message_accuracy,
            "oos_recall": system.out_of_scope_recall,
            "latency_p50_ms": system.latency_ms.p50,
            "latency_p95_ms": system.latency_ms.p95,
            "failure_count": system.failure_count,
        }
    return {
        "report_id": REPORT_PATH.parent.name,
        "report_source": REPORT_PATH.as_posix(),
        "manifest_source": MANIFEST_PATH.as_posix(),
        "validation_sha256": report.validation.validation_sha256,
        "record_count": report.record_count,
        "arabert_device": report.device,
        "systems": systems,
        "distributions": {key: distributions[key].model_dump() for key in ("train", "validation", "test")},
    }
