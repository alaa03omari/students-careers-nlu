"""Versioned semantic vocabulary for V2 scenarios. No text or template fields.

An authoring catalog can validate and hash its own contents. Only the trusted
host's independently supplied catalog pin authorizes descriptors for use.
"""

import hashlib
import json
from dataclasses import asdict, dataclass, field
from types import MappingProxyType
from typing import Annotated, Literal
from weakref import ReferenceType, ref

from pydantic import Field, TypeAdapter
from pydantic.dataclasses import dataclass as contract

from src.data.taxonomy import (
    COMPARISON_ENTITY_TO_SLOT_TYPE_V2, ComparisonEntityType, DialectType,
    DialogueActType, EmotionType, IntentTypeV2, LanguageTypeV2, OrthographyType,
    ScriptStyleType, SlotTypeV2,
)

from .contracts import _Digest, _STRICT
from .integrity import _canonical, _digest


CATALOG_VERSION = "scnlu-v2-scenario-catalog-v1"
_DESCRIPTOR_DOMAIN = "scnlu-v2-scenario-descriptor-v1"
_ID = Annotated[str, Field(max_length=96, pattern=r"^[a-z][a-z0-9]*([._-][a-z0-9]+)*$")]
_Code = Annotated[str, Field(max_length=64, pattern=r"^[a-z][a-z0-9]*(_[a-z0-9]+)*$")]
_Dimension = Literal[
    "objective", "entity_family", "participant_family", "stage", "topic",
    "situation", "perspective", "motivation", "constraint",
    "other_language", "other_dialect", "other_script_style", "other_orthography",
    "other_emotion", "other_dialogue_act",
]
_OTHER_TAXONOMIES = MappingProxyType({
    "other_language": LanguageTypeV2,
    "other_dialect": DialectType,
    "other_script_style": ScriptStyleType,
    "other_orthography": OrthographyType,
    "other_emotion": EmotionType,
    "other_dialogue_act": DialogueActType,
})
_INTENTS = frozenset(intent.value for intent in IntentTypeV2)
_REPEATABLE = frozenset({"entity_family", "participant_family", "topic", "constraint"})
_ID_ADAPTER = TypeAdapter(_ID)
_DIGEST_ADAPTER = TypeAdapter(_Digest)


class CatalogError(ValueError):
    """Invalid catalog, incompatible references or failed approval check."""


@contract(frozen=True, slots=True, config=_STRICT)
class ScenarioDescriptor:
    """One semantic code. IDs are stable across edits, content pins are not.

    Objectives are exactly V2 intent codes. Context varies independently.
    Entity families refer to slot types, participant families to comparison
    entity types. An empty intent restriction allows any applicable intent.
    """

    descriptor_id: _ID
    dimension: _Dimension
    value: _Code
    compatible_intents: tuple[_Code, ...] = ()
    excludes: tuple[_ID, ...] = ()

    def __post_init__(self) -> None:
        if self.value in {"unknown", "other", "not_applicable"}:
            raise CatalogError("A descriptor requires an identified semantic value")
        for name in ("compatible_intents", "excludes"):
            values = getattr(self, name)
            if len(set(values)) != len(values):
                raise CatalogError(f"Duplicate {name} reference")
            object.__setattr__(self, name, tuple(sorted(values)))
        if self.descriptor_id in self.excludes:
            raise CatalogError("A descriptor cannot exclude itself")
        if not _INTENTS.issuperset(self.compatible_intents):
            raise CatalogError("Unknown V2 intent restriction")
        if self.dimension == "objective":
            IntentTypeV2(self.value)
            if self.compatible_intents and self.compatible_intents != (self.value,):
                raise CatalogError("Objective conflicts with its intent restriction")
        elif self.dimension == "entity_family":
            SlotTypeV2(self.value)
        elif self.dimension == "participant_family":
            entity = ComparisonEntityType(self.value)
            if entity not in COMPARISON_ENTITY_TO_SLOT_TYPE_V2:
                raise CatalogError("Unsupported comparison participant family")
            if self.compatible_intents and self.compatible_intents != (IntentTypeV2.COMPARE_PATHS.value,):
                raise CatalogError("Participant families require compare_paths")
        elif self.dimension in _OTHER_TAXONOMIES:
            if self.value in {member.value for member in _OTHER_TAXONOMIES[self.dimension]}:
                raise CatalogError("An other descriptor cannot substitute a known taxonomy label")

    @property
    def descriptor_sha256(self) -> str:
        return _digest({"domain": _DESCRIPTOR_DOMAIN, "payload": asdict(self)})

    def to_dict(self) -> dict:
        return {
            "descriptor_id": self.descriptor_id, "dimension": self.dimension, "value": self.value,
            "compatible_intents": list(self.compatible_intents), "excludes": list(self.excludes),
            "descriptor_sha256": self.descriptor_sha256,
        }


@contract(frozen=True, slots=True, config=_STRICT)
class ScenarioCatalog:
    """Unapproved authoring data. Descriptor and reference order is immaterial."""

    descriptors: Annotated[tuple[ScenarioDescriptor, ...], Field(min_length=1)]

    def __post_init__(self) -> None:
        ids = {d.descriptor_id for d in self.descriptors}
        if len(ids) != len(self.descriptors):
            raise CatalogError("Duplicate descriptor ID")
        if len({(d.dimension, d.value) for d in self.descriptors}) != len(ids):
            raise CatalogError("Duplicate semantic descriptor")
        if any(not ids.issuperset(d.excludes) for d in self.descriptors):
            raise CatalogError("Unknown exclusion reference")
        ordered = tuple(sorted(self.descriptors, key=lambda d: d.descriptor_id))
        object.__setattr__(self, "descriptors", ordered)

    def _body(self) -> dict:
        return {"catalog_version": CATALOG_VERSION, "descriptors": [d.to_dict() for d in self.descriptors]}

    @property
    def scenario_catalog_sha256(self) -> str:
        return _digest(self._body())

    def to_catalog_dict(self) -> dict:
        body = self._body()
        return {**body, "scenario_catalog_sha256": _digest(body)}

    def to_json(self) -> str:
        return _canonical(self.to_catalog_dict())

    @classmethod
    def from_json(cls, encoded: str) -> "ScenarioCatalog":
        """Require the exact canonical wire form, including all embedded digests."""
        if type(encoded) is not str:
            raise CatalogError("Catalog must be canonical JSON text")
        try:
            data = json.loads(encoded)
            if data.pop("catalog_version") != CATALOG_VERSION:
                raise CatalogError("Unsupported catalog version")
            del data["scenario_catalog_sha256"]
            for entry in data["descriptors"]:
                del entry["descriptor_sha256"]
            catalog = _CATALOG_ADAPTER.validate_json(_canonical(data))
        except (KeyError, AttributeError, TypeError, RecursionError, json.JSONDecodeError) as error:
            raise CatalogError("Malformed catalog") from error
        # Re-encoding also rejects duplicated JSON keys and noncanonical ordering.
        if catalog.to_json() != encoded:
            raise CatalogError("Noncanonical catalog or incorrect embedded digest")
        return catalog


_CATALOG_ADAPTER = TypeAdapter(ScenarioCatalog)
_DESCRIPTOR_ADAPTER = TypeAdapter(ScenarioDescriptor)


def _approval_registry():
    # Value-based weak keys would conflate equal catalogs and depend on the
    # very fields being verified. Keep one write-once pin per live identity.
    bindings: dict[int, tuple[ReferenceType, str]] = {}

    def bind(catalog: "ApprovedScenarioCatalog", pin: str) -> None:
        key = id(catalog)

        def release(reference: ReferenceType) -> None:
            current = bindings.get(key)
            if current is not None and current[0] is reference and reference() is None:
                del bindings[key]

        binding = (ref(catalog, release), pin)
        if bindings.setdefault(key, binding) is not binding:
            raise CatalogError("An approved catalog cannot be reinitialized")

    def lookup(catalog: "ApprovedScenarioCatalog") -> str | None:
        binding = bindings.get(id(catalog))
        return binding[1] if binding is not None and binding[0]() is catalog else None

    return bind, lookup


_bind_approval, _approval_pin = _approval_registry()


def _verified_state(catalog: "ApprovedScenarioCatalog") -> tuple[str, bytes]:
    pin = _approval_pin(catalog)
    if pin is None:
        raise CatalogError("Missing catalog approval")
    try:
        claimed = object.__getattribute__(catalog, "scenario_catalog_sha256")
        body = object.__getattribute__(catalog, "_canonical_body")
    except AttributeError as error:
        raise CatalogError("Catalog integrity mismatch") from error
    if (
        type(claimed) is not str or claimed != pin
        or type(body) is not bytes or hashlib.sha256(body).hexdigest() != pin
    ):
        raise CatalogError("Catalog integrity mismatch")
    return pin, body


def _catalog_from_state(state: object) -> ScenarioCatalog:
    if not isinstance(state, (list, tuple)) or len(state) != 2:
        raise CatalogError("Malformed catalog state")
    pin, body = state
    if type(pin) is not str or type(body) is not bytes or hashlib.sha256(body).hexdigest() != pin:
        raise CatalogError("Catalog integrity mismatch")
    try:
        encoded = _canonical({**json.loads(body), "scenario_catalog_sha256": pin})
        catalog = ScenarioCatalog.from_json(encoded)
        if _canonical(catalog._body()).encode("utf-8") != body:
            raise CatalogError("Noncanonical catalog state")
    except (TypeError, ValueError, RecursionError) as error:
        raise CatalogError("Malformed catalog state") from error
    return catalog


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class ApprovedScenarioCatalog:
    """Detached, read-only catalog bound to the trusted run's scenario_catalog_sha256.

    Only immutable canonical bytes are retained. Lookups return independent
    frozen values so even a corrupted returned object cannot alter the approval.
    Copies and pickle round trips return unapproved authoring catalogs.
    Legacy pickles can be recovered as authoring data via as_unapproved().
    """

    scenario_catalog_sha256: str
    _canonical_body: bytes = field(repr=False)

    def __init__(self, catalog: ScenarioCatalog, *, expected_catalog_sha256: str) -> None:
        if _approval_pin(self) is not None:
            raise CatalogError("An approved catalog cannot be reinitialized")
        if type(catalog) is not ScenarioCatalog:
            raise CatalogError("A validated catalog is required")
        pin = _DIGEST_ADAPTER.validate_python(expected_catalog_sha256, strict=True)
        detached = ScenarioCatalog.from_json(catalog.to_json())
        if detached.scenario_catalog_sha256 != pin:
            raise CatalogError("Catalog approval mismatch")
        body = _canonical(detached._body()).encode("utf-8")
        _bind_approval(self, pin)
        object.__setattr__(self, "scenario_catalog_sha256", pin)
        object.__setattr__(self, "_canonical_body", body)

    def __getattribute__(self, name: str):
        # Keep the public dataclass field, but never expose a substituted pin.
        if name == "scenario_catalog_sha256":
            return _verified_state(self)[0]
        return object.__getattribute__(self, name)

    def __getstate__(self) -> list:
        # Never export corrupted slots as a valid state.
        return list(_verified_state(self))

    def __reduce_ex__(self, protocol: int):
        return ScenarioCatalog.from_json, (self.to_json(),)

    def __setstate__(self, state: object) -> None:
        # Legacy pickles restore data, not the identity-bound trusted approval.
        if _approval_pin(self) is not None:
            raise CatalogError("An approved catalog cannot be reinitialized")
        if not isinstance(state, (list, tuple)):
            raise CatalogError("Malformed catalog state")
        state = tuple(state)
        _catalog_from_state(state)
        pin, body = state
        object.__setattr__(self, "scenario_catalog_sha256", pin)
        object.__setattr__(self, "_canonical_body", body)

    def as_unapproved(self) -> ScenarioCatalog:
        """Recover authoring data without transferring the identity-bound approval."""
        if _approval_pin(self) is not None:
            return _catalog_from_state(_verified_state(self))
        try:
            state = (object.__getattribute__(self, "scenario_catalog_sha256"),
                     object.__getattribute__(self, "_canonical_body"))
        except AttributeError as error:
            raise CatalogError("Malformed catalog state") from error
        return _catalog_from_state(state)

    def _verified_body(self) -> dict:
        return json.loads(_verified_state(self)[1])

    def to_catalog_dict(self) -> dict:
        pin, body = _verified_state(self)
        return {**json.loads(body), "scenario_catalog_sha256": pin}

    def to_json(self) -> str:
        return _canonical(self.to_catalog_dict())

    def _lookup(self, descriptor_ids: tuple[str, ...]) -> tuple[ScenarioDescriptor, ...]:
        if type(descriptor_ids) is not tuple or not descriptor_ids:
            raise CatalogError("A nonempty tuple of descriptor IDs is required")
        keys = tuple(_ID_ADAPTER.validate_python(key, strict=True) for key in descriptor_ids)
        if len(set(keys)) != len(keys):
            raise CatalogError("Duplicate descriptor reference")
        records = {row["descriptor_id"]: row for row in self._verified_body()["descriptors"]}
        result = []
        for key in keys:
            if key not in records:
                raise CatalogError("Unknown or unauthorized descriptor")
            record = records[key]
            digest = record.pop("descriptor_sha256")
            descriptor = _DESCRIPTOR_ADAPTER.validate_json(_canonical(record))
            if descriptor.descriptor_sha256 != digest:
                raise CatalogError("Descriptor integrity mismatch")
            result.append(descriptor)
        return tuple(result)

    def descriptor(
        self, descriptor_id: str, *, expected_sha256: str | None = None,
    ) -> ScenarioDescriptor:
        descriptor, = self._lookup((descriptor_id,))
        if expected_sha256 is not None:
            if _DIGEST_ADAPTER.validate_python(expected_sha256, strict=True) != descriptor.descriptor_sha256:
                raise CatalogError("Stale descriptor reference")
        return descriptor

    def validate_combination(self, descriptor_ids: tuple[str, ...]) -> None:
        """Check a supplied semantic context for one objective, without choosing one.

        Multi-segment plans may have separate contexts. A partial combination
        must still admit at least one shared intent. Exclusions work both ways.
        """
        entries = self._lookup(descriptor_ids)
        ids = {entry.descriptor_id for entry in entries}
        dimensions = set()
        intents = set(_INTENTS)
        for entry in entries:
            if ids.intersection(entry.excludes):
                raise CatalogError("Incompatible descriptors")
            if entry.dimension in dimensions and entry.dimension not in _REPEATABLE:
                raise CatalogError("Conflicting values for one dimension")
            dimensions.add(entry.dimension)
            if entry.dimension == "objective":
                intents.intersection_update((entry.value,))
            elif entry.dimension == "participant_family":
                intents.intersection_update((IntentTypeV2.COMPARE_PATHS.value,))
            elif entry.compatible_intents:
                intents.intersection_update(entry.compatible_intents)
        if not intents:
            raise CatalogError("No common compatible intent")
