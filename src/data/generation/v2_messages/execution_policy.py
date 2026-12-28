"""Operator inputs for local text execution. No pilot limits are implicit."""

import json
import re
import sys
import unicodedata
from dataclasses import FrozenInstanceError, asdict
from difflib import SequenceMatcher
from threading import TIMEOUT_MAX
from typing import Annotated, Literal

import regex
from pydantic import Field
from pydantic.dataclasses import dataclass

from src.data.v2_normalization import NORMALIZATION_VERSION, normalize_with_offsets

from .catalog import ScenarioDescriptor
from .contracts import ResolvedGenerationExecution, RetryDirective, _Digest, _Ordinal, _STRICT
from .integrity import _canonical, _digest


_NonNegative = Annotated[int, Field(ge=0)]
_TEMPLATE = "scnlu-v2-text-only-v1"
_SCRIPT_LETTERS = {
    "arabic_script": regex.compile(r"\p{Script=Arabic}+"),
    "latin_script": regex.compile(r"\p{Script=Latin}+"),
}


def _script_style(normalized: str) -> str:
    """Classify letters only. Digits in Arabizi, punctuation and emoji are neutral."""
    letters = "".join(c for c in normalized if c.isalpha())
    for name, pattern in _SCRIPT_LETTERS.items():
        if pattern.fullmatch(letters):
            return name
    for pattern in _SCRIPT_LETTERS.values():
        letters = pattern.sub("", letters)
    return "other" if letters else "mixed_arabic_latin"


@dataclass(frozen=True, slots=True, kw_only=True, config=_STRICT)
class _ExecutionLimits:
    model: Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]*:[a-zA-Z0-9_.-]+$")]
    model_sha256: _Digest
    runtime_version: Annotated[str, Field(pattern=r"^[0-9]+\.[0-9]+\.[0-9]+([+-][a-zA-Z0-9.-]+)?$")]
    short_max: _Ordinal
    long_max: _Ordinal
    safety_ceiling: _Ordinal
    long_overflow: Literal["warn", "reject"]
    short_tokens: _Ordinal
    long_tokens: _Ordinal
    context_tokens: _Ordinal
    max_response_bytes: _Ordinal
    connect_timeout: Annotated[_Ordinal, Field(le=int(TIMEOUT_MAX))]
    request_timeout: Annotated[_Ordinal, Field(le=int(TIMEOUT_MAX))]
    max_transport_retries: _NonNegative
    max_ambiguous_redispatches: _NonNegative
    max_physical_requests: _Ordinal
    max_consecutive_failures: _Ordinal
    near_duplicate_threshold: Annotated[float, Field(gt=0, le=1, allow_inf_nan=False)]

    def __post_init__(self) -> None:
        if any(type(n) is int and n > sys.maxsize for n in asdict(self).values()):
            raise ValueError("Execution limit exceeds local integer range")
        if "cloud" in self.model.lower():
            raise ValueError("Only explicitly tagged local models are supported")
        if not self.short_max < self.long_max <= self.safety_ceiling:
            raise ValueError("Invalid original-text length boundaries")
        if self.short_tokens > self.long_tokens:
            raise ValueError("Long completion budget below short completion budget")
        if max(self.short_tokens, self.long_tokens) >= self.context_tokens:
            raise ValueError("Completion must leave room for the prompt")
        if self.max_ambiguous_redispatches >= self.max_physical_requests:
            raise ValueError("Ambiguous redispatches must fit the physical request budget")


class ExecutionPolicy(_ExecutionLimits):
    """Pinned by RetryPolicy. Timeouts are in seconds, lengths in original code points."""

    __slots__ = ()

    def __init__(self, /, **values):
        if hasattr(self, "model"):
            raise FrozenInstanceError("Cannot reinitialize execution limits")
        super().__init__(**values)

    def __setstate__(self, state):
        raise FrozenInstanceError("Cannot replace execution limits")

    def __reduce__(self):
        return _restore_limits, (asdict(self),)

    @property
    def sha256(self) -> str:
        return _digest({
            "domain": "scnlu-v2-execution-policy-v2", "template": _TEMPLATE,
            "normalization": NORMALIZATION_VERSION, "payload": asdict(self),
        })


def _restore_limits(values):
    return ExecutionPolicy(**values)


class ContentError(ValueError):
    """A closed diagnostic. Never put raw model output in retry instructions."""


_CORRECTIONS = {
    "MALFORMED_JSON": "RETURN_STRICT_JSON",
    "INVALID_SHAPE": "RETURN_STRICT_JSON",
    "INVALID_MESSAGE": "RETURN_SINGLE_MESSAGE",
    "WRAPPER": "AVOID_RESPONSE_WRAPPERS",
    "INVALID_UNICODE": "RETURN_SINGLE_MESSAGE",
    "SCRIPT": "RESTORE_PLANNED_SCRIPT",
    "LENGTH": "RESPECT_EXISTING_OUTPUT_LIMIT",
    "TRUNCATED": "RESPECT_EXISTING_OUTPUT_LIMIT",
    "EXACT_DUPLICATE": "AVOID_PREVIOUS_DUPLICATE",
    "NORMALIZED_DUPLICATE": "AVOID_PREVIOUS_DUPLICATE",
}


def corrections(attempt_id: str, diagnostic: str) -> tuple[RetryDirective, ...]:
    codes = (_CORRECTIONS[diagnostic], "SELECT_ALTERNATE_COMPATIBLE_SCENARIO")
    return tuple(RetryDirective(code, attempt_id, diagnostic, "scnlu-v2-content-retry-v1") for code in codes)


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def _invalid_number(value):
    raise ValueError("Non-finite JSON number")


def strict_json(raw: str):
    return json.loads(raw, object_pairs_hook=_unique, parse_constant=_invalid_number)


def similarity(existing: str, candidate: str) -> float:
    """Order matters. Both inputs must already use the pinned V2 normalization."""
    return SequenceMatcher(None, existing, candidate, autojunk=False).ratio()


def similarity_at_least(existing: str, candidate: str, threshold: float) -> bool:
    """Skip the full comparison only when its upper bounds exclude a match."""
    matcher = SequenceMatcher(None, existing, candidate, autojunk=False)
    return (
        matcher.real_quick_ratio() >= threshold
        and matcher.quick_ratio() >= threshold
        and matcher.ratio() >= threshold
    )


def parse_message(raw: str, policy: ExecutionPolicy, length: str, script: str | None) -> tuple[str, str, tuple]:
    """Validate the untouched original. Normalization never repairs a rejection."""
    try:
        result = strict_json(raw)
    except (TypeError, ValueError, RecursionError) as error:
        raise ContentError("MALFORMED_JSON") from error
    if type(result) is not dict or result.keys() != {"text"} or type(result["text"]) is not str:
        raise ContentError("INVALID_SHAPE")
    text = result["text"]
    if not text or text.strip() != text or len(text.splitlines()) != 1:
        raise ContentError("INVALID_MESSAGE")
    if len(text) > policy.safety_ceiling:
        raise ContentError("LENGTH")
    if any(unicodedata.category(c) in {"Cc", "Cs", "Cn", "Co", "Cf"} and c not in "\u200c\u200d"
           for c in text):
        raise ContentError("INVALID_UNICODE")
    if (any(c in text for c in "{}[]") or "\x60\x60\x60" in text
            or re.search(r'(?i)</?\w+|\b(?:slots?|segments?|offsets?|annotations?|text)\s*:', text)):
        raise ContentError("WRAPPER")
    normalized = normalize_with_offsets(text).normalized_text
    if not normalized or not any(c.isalpha() for c in normalized):
        raise ContentError("INVALID_MESSAGE")
    if script is not None and _script_style(normalized) != script:
        raise ContentError("SCRIPT")
    if length not in {"short", "long"} or (length == "short") != (len(text) <= policy.short_max):
        raise ContentError("LENGTH")
    if len(text) > policy.long_max and policy.long_overflow == "reject":
        raise ContentError("LENGTH")
    return text, normalized, ("LONG_OVERFLOW",) if len(text) > policy.long_max else ()


def compile_prompt(
    execution: ResolvedGenerationExecution, descriptors: tuple[ScenarioDescriptor, ...],
    policy: ExecutionPolicy,
) -> tuple[str, str, str | None]:
    """Use only realized targets and catalog codes. Exclude scheduling IDs and prior responses."""
    if tuple(d.descriptor_id for d in descriptors) != execution.scenario.selected_dimension_ids:
        raise ValueError("Missing scenario evidence")
    values = {d.descriptor_id: d.value for d in descriptors}
    targets = {}
    for dim in execution.realization.dimensions:
        if dim.mode == "direct":
            targets[dim.dimension] = dim.requested_value
        elif dim.mode == "catalog_defined":
            targets[dim.dimension] = values[dim.descriptor_id]
        elif dim.mode != "unconditioned":
            raise ValueError("Unresolved target")
    length = targets["length_class"]
    limits = (1, policy.short_max) if length == "short" else (policy.short_max + 1, policy.long_max)
    instructions = {
        "template": _TEMPLATE, "targets": targets, "original_code_points": limits,
        "scenario": [{"dimension": d.dimension, "value": d.value} for d in descriptors],
        "corrections": [d.code for d in execution.retry_directives],
    }
    prompt = (
        'Write one natural student or careers user message. Return exactly {"text":"..."} as JSON. '
        'Use the requested language and writing style. Express all objectives in order in one message. '
        'Counts describe concepts to mention. Never output labels, annotations, slots, offsets, '
        'segment boundaries, explanations, markup or an answer. Omitted traits are unconstrained.\n'
        + _canonical(instructions)
    )
    script = targets.get("script_style")
    if any(d.dimension == "other_script_style" for d in descriptors):
        script = "other"
    return prompt, length, script
