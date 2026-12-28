"""Immutable V2 run inputs. Their content identity conveys no approval."""

import json
from dataclasses import FrozenInstanceError, fields
from typing import Literal

from pydantic.dataclasses import dataclass

from .contracts import _Digest, _Identifier, _STRICT
from .integrity import _canonical, _digest


RUN_SPEC_VERSION = "scnlu-v2-run-spec-v1"
SMOKE_RUN_SPEC_VERSION = "scnlu-v2-run-spec-v2"


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate run specification key")
        result[key] = value
    return result


@dataclass(frozen=True, slots=True, kw_only=True, config=_STRICT)
class _RunInputs:
    run_id: _Identifier
    plan_sha256: _Digest
    scenario_catalog_sha256: _Digest
    descriptor_set_sha256: _Digest
    realization_policy_sha256: _Digest
    selection_policy_sha256: _Digest
    retry_policy_sha256: _Digest
    target_split: Literal["train", "validation"] | None = None


class RunSpecification(_RunInputs):
    """Required content pins for one run, independent of approval and execution state."""

    __slots__ = ()

    def __init__(self, /, **values: str) -> None:
        # The generated initializer can otherwise overwrite frozen slots on reuse.
        if hasattr(self, "run_id"):
            raise FrozenInstanceError("Cannot reinitialize a run specification")
        super().__init__(**values)

    def __reduce__(self):
        return RunSpecification.from_json, (self.to_json(),)

    def __setstate__(self, state: object) -> None:
        raise FrozenInstanceError("Cannot replace run specification state")

    def _body(self) -> dict:
        # The wire version is also the hash domain. The digest is never an input.
        payload = {field.name: getattr(self, field.name) for field in fields(_RunInputs)}
        if payload["target_split"] is None:
            del payload["target_split"]
            domain = RUN_SPEC_VERSION
        else:
            domain = SMOKE_RUN_SPEC_VERSION
        return {"domain": domain, "payload": payload}

    @property
    def run_spec_sha256(self) -> str:
        return _digest(self._body())

    def to_json(self) -> str:
        return _canonical(self._body())

    @classmethod
    def from_json(cls, encoded: str) -> "RunSpecification":
        """Accept only the exact canonical wire representation of this version."""
        if type(encoded) is not str:
            raise ValueError("Run specification must be canonical JSON text")
        try:
            body = json.loads(encoded, object_pairs_hook=_unique_object)
        except RecursionError as error:
            raise ValueError("Excessive run specification nesting") from error
        if not isinstance(body, dict) or body.keys() != {"domain", "payload"}:
            raise ValueError("Invalid run specification envelope")
        if body["domain"] not in (RUN_SPEC_VERSION, SMOKE_RUN_SPEC_VERSION):
            raise ValueError("Unsupported run specification version")
        if not isinstance(body["payload"], dict):
            raise ValueError("Invalid run specification payload")
        spec = cls(**body["payload"])
        if spec.to_json() != encoded:
            raise ValueError("Noncanonical run specification")
        return spec
