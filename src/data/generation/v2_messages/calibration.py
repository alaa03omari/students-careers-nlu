"""Offline only. Operator-supplied reviewed bytes, no dataset discovery or file access."""

import hashlib
import math
from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import Field
from pydantic.dataclasses import dataclass as contract

from src.data.v2_normalization import NORMALIZATION_VERSION, normalize_with_offsets, verify_runtime

from .contracts import _Digest, _Identifier, _NonBlank, _STRICT
from .execution_policy import similarity, strict_json


@contract(frozen=True, slots=True, config=_STRICT)
class _Pair:
    pair_id: _Identifier
    existing: _NonBlank
    candidate: _NonBlank
    duplicate: bool


@contract(frozen=True, slots=True, config=_STRICT)
class _Review:
    version: Literal["scnlu-v2-near-pairs-v1"]
    split: Literal["train", "validation"]
    snapshot_sha256: _Digest
    reviewer: _NonBlank
    pairs: Annotated[list[_Pair], Field(min_length=1)]


@dataclass(frozen=True, slots=True)
class Measurement:
    threshold: float
    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int

    @property
    def false_positive_rate(self):
        return self.false_positives / (self.true_negatives + self.false_positives)

    @property
    def false_negative_rate(self):
        return self.false_negatives / (self.true_positives + self.false_negatives)


@dataclass(frozen=True, slots=True)
class CalibrationReport:
    artifact_sha256: str
    snapshot_sha256: str
    split: str
    normalization: str
    excluded_mandatory_duplicates: int
    measurements: tuple[Measurement, ...]


def calibrate(artifact: bytes, *, approved_sha256: str, thresholds: tuple[float, ...]) -> CalibrationReport:
    """A trusted operator supplies the independent review pin. Results never update policy."""
    if (type(artifact) is not bytes or type(approved_sha256) is not str
            or hashlib.sha256(artifact).hexdigest() != approved_sha256):
        raise ValueError("Missing or mismatched independent calibration approval")
    if (type(thresholds) is not tuple or not thresholds
            or any(type(t) is not float or not math.isfinite(t) or not 0 < t <= 1 for t in thresholds)
            or len(set(thresholds)) != len(thresholds)):
        raise ValueError("Supply distinct finite thresholds in (0, 1]")
    verify_runtime()
    document = strict_json(artifact.decode("utf-8"))
    if type(document) is not dict or type(document.get("pairs")) is not list:
        raise ValueError("Expected a reviewed calibration artifact")
    pairs = [_Pair(**p) if type(p) is dict else p for p in document["pairs"]]
    review = _Review(**{**document, "pairs": pairs})
    seen_ids, seen_pairs = set(), set()
    scores = []
    for pair in review.pairs:
        left, right = (normalize_with_offsets(t).normalized_text for t in (pair.existing, pair.candidate))
        key = frozenset((left, right))
        if not left or not right or pair.pair_id in seen_ids or key in seen_pairs:
            raise ValueError("Empty or repeated calibration pair")
        seen_ids.add(pair.pair_id)
        seen_pairs.add(key)
        if left == right:
            continue
        scores.append((similarity(left, right), pair.duplicate))
    positives = sum(label for _, label in scores)
    negatives = len(scores) - positives
    if not positives or not negatives:
        raise ValueError("Both labels are required after mandatory duplicate exclusions")
    rows = []
    for threshold in thresholds:
        tp = sum(label and score >= threshold for score, label in scores)
        fp = sum(not label and score >= threshold for score, label in scores)
        rows.append(Measurement(threshold, tp, fp, negatives - fp, positives - tp))
    return CalibrationReport(approved_sha256, review.snapshot_sha256, review.split,
                             NORMALIZATION_VERSION, len(review.pairs) - len(scores), tuple(rows))
