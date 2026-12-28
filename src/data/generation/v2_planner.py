"""Deterministic, side-effect-free planning for V2 generation targets.

The planner produces only a quota manifest. It does not create messages,
annotations, dataset IDs, prompts, or store records. Joint ``PlanCell`` quotas
make profile and structural compatibility explicit before a plan is emitted.
"""

from __future__ import annotations

import hashlib
import json
import platform
import random
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType

from src.data.taxonomy import (
    DialogueActType,
    DialectType,
    EmotionType,
    IntentTypeV2,
    LanguageTypeV2,
    OrthographyType,
    ScriptStyleType,
)


PLANNER_ALGORITHM_VERSION = "scnlu-v2-generation-planner-v3"
MANIFEST_VERSION = "scnlu-v2-generation-manifest-v2"

_NO_TASK = IntentTypeV2.NO_TASK.value
_COMPARE_PATHS = IntentTypeV2.COMPARE_PATHS.value
_SOCIAL_ACTS = frozenset({
    DialogueActType.GREETING.value,
    DialogueActType.FAREWELL.value,
    DialogueActType.THANKS.value,
    DialogueActType.APOLOGY.value,
})
_LENGTH_CLASSES = frozenset({"short", "long"})
_SOCIAL_MODES = ("task_only", "mixed_social_task", "context_only", "social_only", "social_with_context")
_STRUCTURE_KEYS = frozenset({
    "short",
    "long",
    "simple",
    "multi_segment",
    "multi_intent",
    "multiple_slots",
    "comparison",
    *_SOCIAL_MODES,
})


class PlannerConfigurationError(ValueError):
    """Raised when targets or their V2 taxonomy combinations are invalid."""


@dataclass(frozen=True, slots=True)
class MessageProfile:
    language: str
    dialect: str
    script_style: str
    orthography: str


@dataclass(frozen=True, slots=True)
class PlanCell:
    """A joint target profile repeated ``count`` times in the plan.

    Segment intents, dialogue acts and optional social flags are parallel
    ordered tuples. Only no_task segments may be marked social. Greeting,
    farewell, thanks and apology require an explicit True flag. Other acts
    do not determine social status. Omitted flags mean all False, so an
    unmarked no_task statement is context. social_mode optionally checks
    the derived mode:

    - task_only: a task, optionally with context, without social content.
    - mixed_social_task: both social content and a task, with or without context.
    - context_only: all segments are non-social no_task.
    - social_only: all segments are social.
    - social_with_context: social and context segments, without a task.

    A task includes out_of_scope. At most one compare_paths segment is
    supported per message. It needs a distinct owned slot per participant.
    Emotion labels are message-level and may contain multiple non-exclusive values.
    ``slot_target_count`` and ``comparison_participant_count`` are structural
    expectations for later phases, not generated annotations.
    """

    count: int
    profile: MessageProfile
    emotion_labels: tuple[str, ...]
    segment_intents: tuple[str, ...]
    dialogue_acts: tuple[str, ...]
    length_class: str
    slot_target_count: int
    comparison_participant_count: int = 0
    social_mode: str | None = None
    segment_is_social: tuple[bool, ...] | None = None


@dataclass(frozen=True, slots=True)
class GenerationPlannerConfig:
    target_count: int
    seed: int
    cells: Sequence[PlanCell]
    # Optional exact checks. Intent counts are segment-level counts; with
    # multi-segment cells their sum can exceed target_count.
    intent_targets: Mapping[str, int] | None = None
    dialogue_act_targets: Mapping[str, int] | None = None
    structure_targets: Mapping[str, int] | None = None


@dataclass(frozen=True, slots=True)
class PlannedSegment:
    ordinal: int
    intent: str
    dialogue_act: str
    is_social: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "ordinal": self.ordinal,
            "intent": self.intent,
            "dialogue_act": self.dialogue_act,
            "is_social": self.is_social,
        }


@dataclass(frozen=True, slots=True)
class PlannedMessage:
    plan_item_id: str
    sequence: int
    profile: MessageProfile
    emotion_labels: tuple[str, ...]
    segments: tuple[PlannedSegment, ...]
    length_class: str
    slot_target_count: int
    comparison_participant_count: int
    social_mode: str
    complexity: tuple[tuple[str, bool], ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "plan_item_id": self.plan_item_id,
            "sequence": self.sequence,
            "message_profile": {
                "language": self.profile.language,
                "dialect": self.profile.dialect,
                "script_style": self.profile.script_style,
                "orthography": self.profile.orthography,
            },
            "emotion_labels": list(self.emotion_labels),
            "segments": [segment.to_dict() for segment in self.segments],
            "length_class": self.length_class,
            "slot_target_count": self.slot_target_count,
            "comparison_participant_count": self.comparison_participant_count,
            "social_mode": self.social_mode,
            "complexity": dict(self.complexity),
        }


def _freeze_json(value: object) -> object:
    """Detach and protect every container in a JSON-compatible tree."""
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze_json(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json(item) for item in value)
    return value


def _export_json(value: object) -> object:
    if isinstance(value, Mapping):
        return {key: _export_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_export_json(item) for item in value]
    return value


@dataclass(frozen=True, slots=True)
class GenerationPlan:
    """Immutable plan with two supported serialization interfaces.

    Use to_manifest_dict() for an independent, editable JSON-compatible
    snapshot (including configuration and allocations), or to_json() for
    canonical JSON. Internal read-only mappings and tuples have no generic
    dataclass or JSON serialization contract.
    """

    seed: int
    target_count: int
    items: tuple[PlannedMessage, ...]
    configuration: Mapping[str, object]
    allocations: Mapping[str, object]
    _python_version: str = field(default_factory=platform.python_version, init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "configuration", _freeze_json(self.configuration))
        object.__setattr__(self, "allocations", _freeze_json(self.allocations))

    def _manifest_body(self) -> dict[str, object]:
        return {
            "manifest_version": MANIFEST_VERSION,
            "planner_algorithm_version": PLANNER_ALGORITHM_VERSION,
            "runtime": {
                "python_version": self._python_version,
                "randomizer": "python.random.Random.shuffle",
            },
            "seed": self.seed,
            "target_count": self.target_count,
            "configuration": _export_json(self.configuration),
            "allocations": _export_json(self.allocations),
            "items": [item.to_dict() for item in self.items],
        }

    @staticmethod
    def _digest(body: dict[str, object]) -> str:
        payload = canonical_manifest_json(body).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    @property
    def plan_sha256(self) -> str:
        return self._digest(self._manifest_body())

    def to_manifest_dict(self) -> dict[str, object]:
        """Export a fresh snapshot with the digest of its unsigned body."""
        body = self._manifest_body()
        body["plan_sha256"] = self._digest(body)
        return body

    def to_json(self) -> str:
        """Serialize the complete manifest, including its digest."""
        return canonical_manifest_json(self.to_manifest_dict())


def canonical_manifest_json(value: object) -> str:
    """Canonical UTF-8-ready JSON representation for manifests and hashing."""

    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _enum_value(enum_type, value: object, field: str) -> str:
    if isinstance(value, enum_type):
        return value.value
    if not isinstance(value, str):
        raise PlannerConfigurationError(f"{field} must be a string taxonomy value")
    try:
        return enum_type(value).value
    except ValueError as error:
        raise PlannerConfigurationError(
            f"Unsupported {field} taxonomy value: {value!r}"
        ) from error


def validate_message_profile(profile: MessageProfile) -> MessageProfile:
    """Validate a profile against the planner's explicit V2 compatibility rules.

    Arabizi is Arabic language + Latin script + Arabizi orthography. English
    alone makes Arabic dialect classification inapplicable. Unknown is
    accepted where the evidence does not justify a narrower label.
    """

    if not isinstance(profile, MessageProfile):
        raise PlannerConfigurationError("profile must be a MessageProfile")
    language = _enum_value(LanguageTypeV2, profile.language, "language")
    dialect = _enum_value(DialectType, profile.dialect, "dialect")
    script = _enum_value(ScriptStyleType, profile.script_style, "script_style")
    orthography = _enum_value(OrthographyType, profile.orthography, "orthography")

    if orthography == OrthographyType.ARABIZI.value and not (
        language == LanguageTypeV2.ARABIC.value
        and script == ScriptStyleType.LATIN_SCRIPT.value
    ):
        raise PlannerConfigurationError("Arabizi requires Arabic language and Latin script")

    # An unknown language does not erase evidence about the writing system.
    # Unknown script leaves the system unspecified, unlike a known other script.
    if script != ScriptStyleType.UNKNOWN.value:
        if orthography in {
            OrthographyType.STANDARD_ARABIC.value,
            OrthographyType.INFORMAL_ARABIC.value,
        } and script != ScriptStyleType.ARABIC_SCRIPT.value:
            raise PlannerConfigurationError("Arabic orthography requires Arabic script")
        if (
            orthography == OrthographyType.STANDARD_ENGLISH.value
            and script != ScriptStyleType.LATIN_SCRIPT.value
        ):
            raise PlannerConfigurationError("Standard English requires Latin script")

    # "other" describes an identified convention outside the taxonomy.
    # It leaves the language and script constraints intact. Fully Arabizi
    # still uses the specific arabizi label and the check above.
    if language == LanguageTypeV2.ARABIC.value:
        if dialect == DialectType.NOT_APPLICABLE.value:
            raise PlannerConfigurationError("Arabic language cannot use not_applicable dialect")
        if script not in {
            ScriptStyleType.ARABIC_SCRIPT.value,
            ScriptStyleType.LATIN_SCRIPT.value,
            ScriptStyleType.MIXED_ARABIC_LATIN.value,
            ScriptStyleType.UNKNOWN.value,
        }:
            raise PlannerConfigurationError("Arabic language has an incompatible script style")
        if orthography == OrthographyType.STANDARD_ENGLISH.value:
            raise PlannerConfigurationError("Arabic language cannot use standard_english orthography")
        if script == ScriptStyleType.LATIN_SCRIPT.value and orthography not in {
            OrthographyType.ARABIZI.value,
            OrthographyType.OTHER.value,
            OrthographyType.UNKNOWN.value,
        }:
            raise PlannerConfigurationError(
                "Arabic written in Latin script requires arabizi, other, or unknown orthography"
            )
        if script == ScriptStyleType.ARABIC_SCRIPT.value and orthography not in {
            OrthographyType.STANDARD_ARABIC.value,
            OrthographyType.INFORMAL_ARABIC.value,
            OrthographyType.MIXED.value,
            OrthographyType.OTHER.value,
            OrthographyType.UNKNOWN.value,
        }:
            raise PlannerConfigurationError(
                "Arabic script requires Arabic, mixed, other, or unknown orthography"
            )
        if script == ScriptStyleType.MIXED_ARABIC_LATIN.value and orthography not in {
            OrthographyType.MIXED.value,
            OrthographyType.OTHER.value,
            OrthographyType.UNKNOWN.value,
        }:
            raise PlannerConfigurationError(
                "Mixed Arabic/Latin script requires mixed, other, or unknown orthography"
            )

    elif language == LanguageTypeV2.ENGLISH.value:
        if dialect != DialectType.NOT_APPLICABLE.value:
            raise PlannerConfigurationError("English-only messages require not_applicable dialect")
        if script not in {ScriptStyleType.LATIN_SCRIPT.value, ScriptStyleType.UNKNOWN.value}:
            raise PlannerConfigurationError("English-only messages require Latin or unknown script style")
        if orthography not in {
            OrthographyType.STANDARD_ENGLISH.value,
            OrthographyType.OTHER.value,
            OrthographyType.UNKNOWN.value,
        }:
            raise PlannerConfigurationError(
                "English requires standard_english, other, or unknown orthography"
            )

    elif language == LanguageTypeV2.MIXED.value:
        if dialect == DialectType.NOT_APPLICABLE.value:
            raise PlannerConfigurationError("Mixed Arabic-containing language cannot use not_applicable dialect")
        if script not in {
            ScriptStyleType.ARABIC_SCRIPT.value,
            ScriptStyleType.LATIN_SCRIPT.value,
            ScriptStyleType.MIXED_ARABIC_LATIN.value,
            ScriptStyleType.UNKNOWN.value,
        }:
            raise PlannerConfigurationError("Mixed language requires a supported script style")
        if orthography not in {
            OrthographyType.MIXED.value,
            OrthographyType.OTHER.value,
            OrthographyType.UNKNOWN.value,
        }:
            raise PlannerConfigurationError("Mixed language requires mixed, other, or unknown orthography")

    elif language == LanguageTypeV2.OTHER.value:
        if dialect not in {
            DialectType.OTHER.value,
            DialectType.NOT_APPLICABLE.value,
            DialectType.UNKNOWN.value,
        }:
            raise PlannerConfigurationError("Other language cannot be assigned a specific Arabic dialect")
        if orthography not in {
            OrthographyType.OTHER.value,
            OrthographyType.MIXED.value,
            OrthographyType.UNKNOWN.value,
        }:
            raise PlannerConfigurationError("Other language requires other, mixed, or unknown orthography")

    elif language == LanguageTypeV2.UNKNOWN.value:
        # V2 does not establish dialect applicability from orthography alone.
        # Keep supplied other/not_applicable even with a standard convention.
        # Known script conflicts were checked above. Never infer English,
        # Arabic or MSA from the remaining partial evidence.
        if dialect not in {
            DialectType.UNKNOWN.value,
            DialectType.NOT_APPLICABLE.value,
            DialectType.OTHER.value,
        }:
            raise PlannerConfigurationError("Unknown language cannot be assigned a specific Arabic dialect")

    return MessageProfile(language, dialect, script, orthography)


def _planner_integer(value: object, field: str, *, message_count: bool = False) -> int:
    """Check JSON integer conversion before allocation, using the active runtime limit.

    Message counts also have to fit a Python sequence length. Seeds and
    other numeric targets do not require an arbitrary machine-word limit.
    """
    minimum = 1 if message_count else 0
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        kind = "positive" if message_count else "non-negative"
        raise PlannerConfigurationError(f"{field} must be a {kind} integer")
    if message_count and value > sys.maxsize:
        raise PlannerConfigurationError(f"{field} exceeds the maximum Python sequence length")
    try:
        canonical_manifest_json(value)
    except ValueError as error:
        raise PlannerConfigurationError(f"{field} exceeds the runtime JSON integer limit") from error
    return value


def allocate_intent_targets(segment_target_count: int, seed: int) -> dict[str, int]:
    """Evenly distribute a segment-intent target across all 13 V2 intents.

    Remainder placement is randomized with a local RNG and the supplied seed;
    returned key order remains the canonical V2 taxonomy declaration order.
    Callers may instead provide deliberate joint ``PlanCell`` quotas.
    """

    _planner_integer(segment_target_count, "segment_target_count")
    _planner_integer(seed, "seed")
    labels = [intent.value for intent in IntentTypeV2]
    base, remainder = divmod(segment_target_count, len(labels))
    remainder_order = list(labels)
    random.Random(seed).shuffle(remainder_order)
    counts = {label: base for label in labels}
    for label in remainder_order[:remainder]:
        counts[label] += 1
    return counts


@dataclass(frozen=True, slots=True)
class _ValidatedCell:
    count: int
    profile: MessageProfile
    emotion_labels: tuple[str, ...]
    segment_intents: tuple[str, ...]
    dialogue_acts: tuple[str, ...]
    length_class: str
    slot_target_count: int
    comparison_participant_count: int
    social_mode: str
    segment_is_social: tuple[bool, ...]


def _social_content(
    cell: PlanCell, intents: tuple[str, ...], acts: tuple[str, ...], label: str
) -> tuple[tuple[bool, ...], str]:
    flags = cell.segment_is_social
    if flags is None:
        flags = (False,) * len(intents)
    if (
        not isinstance(flags, (tuple, list))
        or len(flags) != len(intents)
        or not all(isinstance(flag, bool) for flag in flags)
    ):
        raise PlannerConfigurationError(f"{label}.segment_is_social needs one boolean per segment")
    for index, (intent, act, flag) in enumerate(zip(intents, acts, flags)):
        if act in _SOCIAL_ACTS and (intent != _NO_TASK or not flag):
            raise PlannerConfigurationError(
                f"{label}.dialogue_acts[{index}] {act} requires no_task "
                f"and segment_is_social[{index}]=True"
            )
        if flag and intent != _NO_TASK:
            raise PlannerConfigurationError(f"{label} only no_task segments may be social")

    if any(intent != _NO_TASK for intent in intents):
        mode = "mixed_social_task" if any(flags) else "task_only"
    elif all(flags):
        mode = "social_only"
    elif any(flags):
        mode = "social_with_context"
    else:
        mode = "context_only"
    if cell.social_mode is not None and cell.social_mode != mode:
        raise PlannerConfigurationError(f"{label}.social_mode must match the derived mode {mode!r}")
    return tuple(flags), mode


def _validate_cell(cell: PlanCell, index: int) -> _ValidatedCell:
    label = f"cells[{index}]"
    if not isinstance(cell, PlanCell):
        raise PlannerConfigurationError(f"{label} must be a PlanCell")
    _planner_integer(cell.count, f"{label}.count", message_count=True)
    if not isinstance(cell.profile, MessageProfile):
        raise PlannerConfigurationError(f"{label}.profile must be a MessageProfile")
    profile = validate_message_profile(cell.profile)
    for field, value in (
        ("emotion_labels", cell.emotion_labels),
        ("segment_intents", cell.segment_intents),
        ("dialogue_acts", cell.dialogue_acts),
    ):
        if not isinstance(value, (tuple, list)):
            raise PlannerConfigurationError(f"{label}.{field} must be a tuple or list")

    intents = tuple(
        _enum_value(IntentTypeV2, value, f"{label}.segment_intents")
        for value in cell.segment_intents
    )
    acts = tuple(
        _enum_value(DialogueActType, value, f"{label}.dialogue_acts")
        for value in cell.dialogue_acts
    )
    emotions = tuple(
        _enum_value(EmotionType, value, f"{label}.emotion_labels")
        for value in cell.emotion_labels
    )
    if not intents:
        raise PlannerConfigurationError(f"{label} must plan at least one segment")
    if len(acts) != len(intents):
        raise PlannerConfigurationError(
            f"{label} must provide one dialogue act for every segment intent"
        )
    if not emotions:
        raise PlannerConfigurationError(f"{label} must plan at least one emotion label")
    if len(emotions) != len(set(emotions)):
        raise PlannerConfigurationError(f"{label} emotion labels must be unique")
    exclusive = {EmotionType.NEUTRAL.value, EmotionType.UNKNOWN.value}
    if len(emotions) > 1 and any(emotion in exclusive for emotion in emotions):
        raise PlannerConfigurationError(
            f"{label} neutral and unknown emotions are exclusive with other labels"
        )

    if not isinstance(cell.length_class, str) or cell.length_class not in _LENGTH_CLASSES:
        raise PlannerConfigurationError(f"{label}.length_class must be short or long")
    slot_count = _planner_integer(cell.slot_target_count, f"{label}.slot_target_count")
    participant_count = _planner_integer(
        cell.comparison_participant_count,
        f"{label}.comparison_participant_count",
    )
    comparison_count = intents.count(_COMPARE_PATHS)
    if comparison_count > 1:
        raise PlannerConfigurationError(f"{label} supports at most one compare_paths segment")
    if comparison_count and participant_count < 2:
        raise PlannerConfigurationError(f"{label} compare_paths requires at least two participants")
    if not comparison_count and participant_count:
        raise PlannerConfigurationError(f"{label} comparison participants require compare_paths")
    if participant_count > slot_count:
        raise PlannerConfigurationError(
            "comparison participant target cannot exceed the message slot target"
        )

    social_flags, social_mode = _social_content(cell, intents, acts, label)

    return _ValidatedCell(
        count=cell.count,
        profile=profile,
        emotion_labels=emotions,
        segment_intents=intents,
        dialogue_acts=acts,
        length_class=cell.length_class,
        slot_target_count=slot_count,
        comparison_participant_count=participant_count,
        social_mode=social_mode,
        segment_is_social=social_flags,
    )


def _normalize_target_mapping(
    raw: Mapping[str, int] | None,
    enum_type,
    actual: Counter,
    field: str,
) -> dict[str, int]:
    labels = sorted(member.value for member in enum_type)
    if raw is None:
        return {label: actual.get(label, 0) for label in labels}
    if not isinstance(raw, Mapping):
        raise PlannerConfigurationError(f"{field} must be a mapping")
    expected = {label: 0 for label in labels}
    for raw_label, raw_count in raw.items():
        label = _enum_value(enum_type, raw_label, field)
        count = _planner_integer(raw_count, f"{field}[{label}]")
        expected[label] = count
    observed = {label: actual.get(label, 0) for label in labels}
    if expected != observed:
        raise PlannerConfigurationError(
            f"{field} does not match the intent/dialogue allocation derived from plan cells"
        )
    return expected


def _complexity_for(cell: _ValidatedCell) -> dict[str, bool]:
    distinct_task_intents = {
        intent for intent in cell.segment_intents if intent != _NO_TASK
    }
    multi_segment = len(cell.segment_intents) > 1
    multi_intent = len(distinct_task_intents) > 1
    comparison = cell.comparison_participant_count >= 2
    return {
        "short": cell.length_class == "short",
        "long": cell.length_class == "long",
        "simple": (
            cell.length_class == "short"
            and not multi_segment
            and not multi_intent
            and cell.slot_target_count <= 1
            and not comparison
            and cell.social_mode != "mixed_social_task"
        ),
        "multi_segment": multi_segment,
        "multi_intent": multi_intent,
        "multiple_slots": cell.slot_target_count >= 2,
        "comparison": comparison,
        **{mode: cell.social_mode == mode for mode in _SOCIAL_MODES},
    }


def _cell_dict(cell: _ValidatedCell) -> dict[str, object]:
    return {
        "count": cell.count,
        "message_profile": {
            "language": cell.profile.language,
            "dialect": cell.profile.dialect,
            "script_style": cell.profile.script_style,
            "orthography": cell.profile.orthography,
        },
        "emotion_labels": list(cell.emotion_labels),
        "segment_intents": list(cell.segment_intents),
        "segment_is_social": list(cell.segment_is_social),
        "dialogue_acts": list(cell.dialogue_acts),
        "length_class": cell.length_class,
        "slot_target_count": cell.slot_target_count,
        "comparison_participant_count": cell.comparison_participant_count,
        "social_mode": cell.social_mode,
    }


def _build_allocations(items: tuple[PlannedMessage, ...]) -> dict[str, object]:
    intents = Counter(
        segment.intent for item in items for segment in item.segments
    )
    acts = Counter(
        segment.dialogue_act for item in items for segment in item.segments
    )
    profile_fields = ("language", "dialect", "script_style", "orthography")
    profiles = {
        field: dict(sorted(Counter(getattr(item.profile, field) for item in items).items()))
        for field in profile_fields
    }
    emotions = Counter(
        emotion for item in items for emotion in item.emotion_labels
    )
    structure = Counter(
        name
        for item in items
        for name, enabled in item.complexity
        if enabled
    )
    participant_counts = Counter(item.comparison_participant_count for item in items)
    return {
        "segment_intents": {
            label.value: intents.get(label.value, 0) for label in IntentTypeV2
        },
        "dialogue_acts": {
            label.value: acts.get(label.value, 0) for label in DialogueActType
        },
        "message_dimensions": profiles,
        "emotion_message_counts": {
            label.value: emotions.get(label.value, 0) for label in EmotionType
        },
        "structure_message_counts": {
            key: structure.get(key, 0) for key in sorted(_STRUCTURE_KEYS)
        },
        "comparison_participant_counts": {
            str(count): participant_counts.get(count, 0)
            for count in sorted(participant_counts)
        },
        "total_segments": sum(len(item.segments) for item in items),
    }


def build_generation_plan(config: GenerationPlannerConfig) -> GenerationPlan:
    """Validate explicit targets and return a deterministic V2 plan manifest."""

    if not isinstance(config, GenerationPlannerConfig):
        raise PlannerConfigurationError("config must be a GenerationPlannerConfig")
    _planner_integer(config.target_count, "target_count", message_count=True)
    _planner_integer(config.seed, "seed")
    if not isinstance(config.cells, Sequence) or isinstance(config.cells, (str, bytes, bytearray)):
        raise PlannerConfigurationError("cells must be an ordered sequence of PlanCell values")
    if not config.cells:
        raise PlannerConfigurationError("at least one plan cell is required")

    cells = tuple(_validate_cell(cell, index) for index, cell in enumerate(config.cells))
    if sum(cell.count for cell in cells) != config.target_count:
        raise PlannerConfigurationError(
            "sum of plan-cell counts must equal target_count"
        )

    actual_intents = Counter(
        intent
        for cell in cells
        for _ in range(cell.count)
        for intent in cell.segment_intents
    )
    actual_acts = Counter(
        act
        for cell in cells
        for _ in range(cell.count)
        for act in cell.dialogue_acts
    )
    intent_targets = _normalize_target_mapping(
        config.intent_targets, IntentTypeV2, actual_intents, "intent_targets"
    )
    dialogue_targets = _normalize_target_mapping(
        config.dialogue_act_targets,
        DialogueActType,
        actual_acts,
        "dialogue_act_targets",
    )

    expanded = [cell for cell in cells for _ in range(cell.count)]
    random.Random(config.seed).shuffle(expanded)
    items: list[PlannedMessage] = []
    for sequence, cell in enumerate(expanded, start=1):
        items.append(
            PlannedMessage(
                plan_item_id=f"plan-item-{sequence:06d}",
                sequence=sequence,
                profile=cell.profile,
                emotion_labels=cell.emotion_labels,
                segments=tuple(
                    PlannedSegment(ordinal, intent, act, is_social)
                    for ordinal, (intent, act, is_social) in enumerate(
                        zip(cell.segment_intents, cell.dialogue_acts, cell.segment_is_social), start=1
                    )
                ),
                length_class=cell.length_class,
                slot_target_count=cell.slot_target_count,
                comparison_participant_count=cell.comparison_participant_count,
                social_mode=cell.social_mode,
                complexity=tuple(sorted(_complexity_for(cell).items())),
            )
        )
    item_tuple = tuple(items)
    allocations = _build_allocations(item_tuple)

    if config.structure_targets is not None:
        if not isinstance(config.structure_targets, Mapping):
            raise PlannerConfigurationError("structure_targets must be a mapping")
        actual_structure = allocations["structure_message_counts"]
        if not isinstance(actual_structure, dict):
            raise AssertionError("Internal structure allocation is invalid")
        for key, count in config.structure_targets.items():
            if not isinstance(key, str) or key not in _STRUCTURE_KEYS:
                raise PlannerConfigurationError(f"Unsupported structure target key: {key!r}")
            expected_count = _planner_integer(count, f"structure_targets[{key}]")
            if expected_count != actual_structure[key]:
                raise PlannerConfigurationError(
                    f"structure_targets[{key}] does not match the plan cells"
                )

    configuration = {
        "target_count": config.target_count,
        "seed": config.seed,
        "cells": [_cell_dict(cell) for cell in cells],
        "intent_targets": intent_targets,
        "dialogue_act_targets": dialogue_targets,
        "structure_targets": (
            dict(sorted(config.structure_targets.items()))
            if config.structure_targets is not None
            else None
        ),
    }
    return GenerationPlan(
        seed=config.seed,
        target_count=config.target_count,
        items=item_tuple,
        configuration=configuration,
        allocations=allocations,
    )
