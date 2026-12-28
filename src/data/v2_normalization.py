"""Versioned V2 normalization and exact bidirectional span mapping.

This module is intentionally isolated from the V1 normalizer and all model,
tokenizer, API, and training code. Offsets are Python Unicode code-point
indices, with half-open ``[start, end)`` spans.
"""

from __future__ import annotations

import sys
import unicodedata
from dataclasses import dataclass
from enum import Enum
from typing import TypeAlias


NORMALIZATION_VERSION = "scnlu-norm-v2;ucd=16.0.0;whitespace=ws-set-v1"
PINNED_PYTHON_VERSION = (3, 14, 5)
PINNED_UNICODE_VERSION = "16.0.0"

# Unicode PropList.txt White_Space for the approved V2 policy. Keep this
# explicit: neither str.isspace() nor regular-expression \s defines this set.
WHITE_SPACE_CODEPOINTS = frozenset(
    (*range(0x0009, 0x000E), 0x0020, 0x0085, 0x00A0, 0x1680,
     *range(0x2000, 0x200B), 0x2028, 0x2029, 0x202F, 0x205F, 0x3000)
)

_ALEF_FOLD = {
    "\u0623": "\u0627",  # ALEF WITH HAMZA ABOVE -> ALEF
    "\u0625": "\u0627",  # ALEF WITH HAMZA BELOW -> ALEF
    "\u0622": "\u0627",  # ALEF WITH MADDA ABOVE -> ALEF
}

_OPERATION_ORDER = (
    "nfd_decomposition",
    "canonical_reordering",
    "mn_removal",
    "hamza_above_preservation",
    "tatweel_removal",
    "alef_folding",
    "whitespace_collapse",
    "whitespace_trim",
)

Span: TypeAlias = tuple[int, int]


class MappingStatus(str, Enum):
    MAPPED = "mapped"
    EMPTY = "empty"
    AMBIGUOUS = "ambiguous"
    INVALID = "invalid"


class UnsupportedNormalizationRuntime(RuntimeError):
    """Raised before normalization when the pinned runtime is not active."""


@dataclass(frozen=True, slots=True)
class RuntimeInfo:
    python_version: str
    unicode_database_version: str
    normalization_version: str


@dataclass(frozen=True, slots=True)
class NormalizationGroup:
    """An atomic, contiguous source interval and its output interval.

    ``nfd_source_indices`` is an immutable trace in canonical NFD order. It
    can contain repeated indices for one-to-many decomposition and can be in
    a different order from source indices after canonical reordering. Span
    mapping uses the group intervals, never this trace to split a group.
    """

    source_start: int
    source_end: int
    normalized_start: int
    normalized_end: int
    operations: tuple[str, ...]
    nfd_source_indices: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class NormalizationResult:
    original_text: str
    normalized_text: str
    normalization_version: str
    unicode_database_version: str
    groups: tuple[NormalizationGroup, ...]
    # Derived from groups and checked against them before every public mapping.
    boundary_index: tuple[tuple[int, tuple[int, ...]], ...]


@dataclass(frozen=True, slots=True)
class MappingResult:
    status: MappingStatus
    original_span: Span | None
    normalized_span: Span | None
    normalization_version: str
    reason_code: str | None = None


@dataclass(frozen=True, slots=True)
class _Atom:
    char: str
    source_index: int
    combining_class: int
    category: str


@dataclass(frozen=True, slots=True)
class _OutputUnit:
    char: str
    source_indices: tuple[int, ...]


def _check_runtime_values(
    python_version: tuple[int, int, int] | object,
    unicode_database_version: str,
) -> RuntimeInfo:
    """Validate supplied runtime facts; split out for direct unit testing."""

    observed_python = tuple(python_version[:3])  # type: ignore[index]
    expected_python = PINNED_PYTHON_VERSION
    expected_unicode = PINNED_UNICODE_VERSION
    if observed_python != expected_python:
        observed = ".".join(str(part) for part in observed_python)
        expected = ".".join(str(part) for part in expected_python)
        raise UnsupportedNormalizationRuntime(
            f"Python {expected} is required; observed Python {observed}."
        )
    if unicode_database_version != expected_unicode:
        raise UnsupportedNormalizationRuntime(
            f"Unicode database {expected_unicode} is required; observed "
            f"{unicode_database_version}."
        )
    return RuntimeInfo(
        python_version=".".join(str(part) for part in observed_python),
        unicode_database_version=unicode_database_version,
        normalization_version=NORMALIZATION_VERSION,
    )


def verify_runtime() -> RuntimeInfo:
    """Require Python 3.14.5 and the independently pinned UCD 16.0.0."""

    return _check_runtime_values(sys.version_info, unicodedata.unidata_version)


class _DisjointIntervals:
    """Union source indices, closing every requested interval contiguously."""

    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, value: int) -> int:
        parent = self.parent[value]
        if parent != value:
            self.parent[value] = self.find(parent)
        return self.parent[value]

    def union(self, left: int, right: int) -> None:
        root_left = self.find(left)
        root_right = self.find(right)
        if root_left == root_right:
            return
        if self.rank[root_left] < self.rank[root_right]:
            root_left, root_right = root_right, root_left
        self.parent[root_right] = root_left
        if self.rank[root_left] == self.rank[root_right]:
            self.rank[root_left] += 1

    def include_interval(self, start: int, end: int) -> None:
        """Join every source index in the half-open interval into one group."""

        for index in range(start + 1, end):
            self.union(start, index)


def _is_mark(category: str) -> bool:
    return category.startswith("M")


def _canonical_nfd_atoms(text: str, operations: list[set[str]]) -> list[_Atom]:
    per_source: list[_Atom] = []
    for source_index, source_char in enumerate(text):
        decomposition = unicodedata.normalize("NFD", source_char)
        if decomposition != source_char:
            operations[source_index].add("nfd_decomposition")
        for char in decomposition:
            per_source.append(
                _Atom(
                    char=char,
                    source_index=source_index,
                    combining_class=unicodedata.combining(char),
                    category=unicodedata.category(char),
                )
            )

    ordered: list[_Atom] = []
    nonstarters: list[_Atom] = []

    def flush_nonstarters() -> None:
        if not nonstarters:
            return
        before = tuple(nonstarters)
        # Python's sort is stable, preserving equal-class input order.
        nonstarters.sort(key=lambda atom: atom.combining_class)
        if tuple(nonstarters) != before:
            for atom in nonstarters:
                operations[atom.source_index].add("canonical_reordering")
        ordered.extend(nonstarters)
        nonstarters.clear()

    for atom in per_source:
        if atom.combining_class == 0:
            flush_nonstarters()
            ordered.append(atom)
        else:
            nonstarters.append(atom)
    flush_nonstarters()

    observed_nfd = "".join(atom.char for atom in ordered)
    expected_nfd = unicodedata.normalize("NFD", text)
    if observed_nfd != expected_nfd:
        raise RuntimeError("Provenance-aware NFD disagrees with Python NFD.")
    return ordered


def _add_source_interval(unions: _DisjointIntervals, source_indices: list[int]) -> None:
    if not source_indices:
        return
    start = min(source_indices)
    end = max(source_indices) + 1
    unions.include_interval(start, end)


def _post_nfd_atoms(
    nfd_atoms: list[_Atom], operations: list[set[str]]
) -> list[_Atom]:
    filtered: list[_Atom] = []
    last_base: str | None = None
    for atom in nfd_atoms:
        # Track the latest non-mark starter. This remains stable across
        # canonically reordered marks, and lets U+0654 be retained for both
        # precomposed U+0626/U+0624 and equivalent decomposed input.
        if atom.combining_class == 0 and not _is_mark(atom.category):
            last_base = atom.char
        if atom.category == "Mn":
            if atom.char == "\u0654" and last_base in ("\u064a", "\u0648"):
                operations[atom.source_index].add("hamza_above_preservation")
                filtered.append(atom)
                continue
            operations[atom.source_index].add("mn_removal")
            continue
        if atom.char == "\u0640":
            operations[atom.source_index].add("tatweel_removal")
            continue
        replacement = _ALEF_FOLD.get(atom.char)
        if replacement is not None:
            operations[atom.source_index].add("alef_folding")
            atom = _Atom(
                char=replacement,
                source_index=atom.source_index,
                combining_class=unicodedata.combining(replacement),
                category=unicodedata.category(replacement),
            )
        filtered.append(atom)
    return filtered


def _collapse_whitespace(
    filtered: list[_Atom], operations: list[set[str]]
) -> list[_OutputUnit]:
    units: list[_OutputUnit] = []
    index = 0
    while index < len(filtered):
        atom = filtered[index]
        if ord(atom.char) not in WHITE_SPACE_CODEPOINTS:
            units.append(_OutputUnit(atom.char, (atom.source_index,)))
            index += 1
            continue

        run: list[_Atom] = []
        while index < len(filtered) and ord(filtered[index].char) in WHITE_SPACE_CODEPOINTS:
            run.append(filtered[index])
            index += 1
        origins = tuple(atom.source_index for atom in run)
        if len(run) > 1:
            for source_index in origins:
                operations[source_index].add("whitespace_collapse")
        units.append(_OutputUnit(" ", origins))
    return units


def _normalization_groups(
    original_text: str,
    nfd_atoms: list[_Atom],
    filtered_atoms: list[_Atom],
    units: list[_OutputUnit],
    operations: list[set[str]],
) -> tuple[tuple[NormalizationGroup, ...], str]:
    source_length = len(original_text)
    unions = _DisjointIntervals(source_length)

    # Each NFD canonical sequence is atomic. A new class-zero atom starts a
    # new ordering sequence; preceding nonstarters form an orphan sequence.
    sequence: list[_Atom] = []
    for atom in nfd_atoms:
        if atom.combining_class == 0:
            if sequence:
                _add_source_interval(unions, [item.source_index for item in sequence])
            sequence = [atom]
        else:
            sequence.append(atom)
    if sequence:
        _add_source_interval(unions, [item.source_index for item in sequence])

    # A class-zero mark starts a canonical ordering sequence, but is still
    # grouped with the preceding starter under the approved mark rule.
    last_starter_source: int | None = None
    for atom in nfd_atoms:
        if atom.combining_class == 0:
            if _is_mark(atom.category) and last_starter_source is not None:
                _add_source_interval(
                    unions, [last_starter_source, atom.source_index]
                )
            last_starter_source = atom.source_index
        # Nonzero-class marks are already in the canonical sequence interval
        # with their starter. Avoid re-adding nested intervals here.

    # Initial mark atoms have no preceding starter. They remain an orphan
    # group and are never attached to the next non-mark source character.
    leading_marks: list[int] = []
    for atom in nfd_atoms:
        if not _is_mark(atom.category):
            break
        leading_marks.append(atom.source_index)
    _add_source_interval(unions, leading_marks)

    # A filtered whitespace run collapses after deletion. Joining the source
    # interval between its first and last whitespace origins retains any
    # deleted characters strictly inside that run.
    index = 0
    while index < len(filtered_atoms):
        if ord(filtered_atoms[index].char) not in WHITE_SPACE_CODEPOINTS:
            index += 1
            continue
        run_sources: list[int] = []
        while (
            index < len(filtered_atoms)
            and ord(filtered_atoms[index].char) in WHITE_SPACE_CODEPOINTS
        ):
            run_sources.append(filtered_atoms[index].source_index)
            index += 1
        _add_source_interval(unions, run_sources)

    # Trim only complete collapsed whitespace units at whole-message edges.
    left = 0
    right = len(units)
    while left < right and units[left].char == " ":
        for source_index in units[left].source_indices:
            operations[source_index].add("whitespace_trim")
        left += 1
    while right > left and units[right - 1].char == " ":
        for source_index in units[right - 1].source_indices:
            operations[source_index].add("whitespace_trim")
        right -= 1
    retained_units = units[left:right]

    # Intervals are closed over every intervening source index, producing a
    # source-order partition with no gaps or overlaps.
    roots = [unions.find(source_index) for source_index in range(source_length)]
    components: list[list[int]] = []
    for source_index, root in enumerate(roots):
        if not components or roots[components[-1][0]] != root:
            components.append([source_index])
        else:
            components[-1].append(source_index)
    if any(
        component != list(range(component[0], component[-1] + 1))
        for component in components
    ):
        raise RuntimeError("Normalization groups are not source-contiguous.")

    root_to_group = {roots[component[0]]: group_index
                     for group_index, component in enumerate(components)}
    units_by_group: list[list[_OutputUnit]] = [[] for _ in components]
    previous_group = -1
    for unit in retained_units:
        unit_groups = {root_to_group[roots[source_index]]
                       for source_index in unit.source_indices}
        if len(unit_groups) != 1:
            raise RuntimeError("An output unit crosses atomic source groups.")
        group_index = next(iter(unit_groups))
        if group_index < previous_group:
            raise RuntimeError("Normalized output crosses source group order.")
        previous_group = group_index
        units_by_group[group_index].append(unit)

    nfd_origins_by_group: list[list[int]] = [[] for _ in components]
    for atom in nfd_atoms:
        group_index = root_to_group[roots[atom.source_index]]
        nfd_origins_by_group[group_index].append(atom.source_index)

    groups: list[NormalizationGroup] = []
    normalized_cursor = 0
    for group_index, component in enumerate(components):
        group_operations = tuple(
            operation
            for operation in _OPERATION_ORDER
            if any(operation in operations[source_index] for source_index in component)
        )
        group_units = units_by_group[group_index]
        normalized_start = normalized_cursor
        normalized_cursor += sum(len(unit.char) for unit in group_units)
        groups.append(
            NormalizationGroup(
                source_start=component[0],
                source_end=component[-1] + 1,
                normalized_start=normalized_start,
                normalized_end=normalized_cursor,
                operations=group_operations,
                nfd_source_indices=tuple(nfd_origins_by_group[group_index]),
            )
        )
    normalized_text = "".join(
        unit.char for group_units in units_by_group for unit in group_units
    )
    return tuple(groups), normalized_text


def _build_boundary_index(
    groups: tuple[NormalizationGroup, ...],
) -> tuple[tuple[int, tuple[int, ...]], ...]:
    index: dict[int, set[int]] = {}
    for group_index, group in enumerate(groups):
        index.setdefault(group.normalized_start, set()).add(group_index)
        index.setdefault(group.normalized_end, set()).add(group_index)
    return tuple(
        (boundary, tuple(sorted(group_indices)))
        for boundary, group_indices in sorted(index.items())
    )


def normalize_with_offsets(text: str) -> NormalizationResult:
    """Normalize text with immutable source-contiguous provenance groups."""

    runtime = verify_runtime()
    if not isinstance(text, str):
        raise TypeError("V2 normalization input must be str.")

    operations = [set() for _ in text]
    nfd_atoms = _canonical_nfd_atoms(text, operations)
    filtered_atoms = _post_nfd_atoms(nfd_atoms, operations)
    units = _collapse_whitespace(filtered_atoms, operations)
    groups, normalized_text = _normalization_groups(
        text, nfd_atoms, filtered_atoms, units, operations
    )
    # _normalization_groups returns output intervals in source order. Verify
    # construction rather than trusting a derived index or stale cursor.
    if groups and groups[-1].normalized_end != len(normalized_text):
        raise RuntimeError("Normalization group output bounds are inconsistent.")
    if not groups and normalized_text:
        raise RuntimeError("Non-empty output has no normalization groups.")

    return NormalizationResult(
        original_text=text,
        normalized_text=normalized_text,
        normalization_version=NORMALIZATION_VERSION,
        unicode_database_version=runtime.unicode_database_version,
        groups=groups,
        boundary_index=_build_boundary_index(groups),
    )


def _validate_result(result: object) -> str | None:
    if not isinstance(result, NormalizationResult):
        return "invalid_result_type"
    if result.normalization_version != NORMALIZATION_VERSION:
        return "unsupported_normalization_version"
    if result.unicode_database_version != PINNED_UNICODE_VERSION:
        return "unsupported_unicode_database_version"
    if not isinstance(result.original_text, str) or not isinstance(
        result.normalized_text, str
    ):
        return "invalid_text_type"
    if not isinstance(result.groups, tuple):
        return "invalid_groups_container"

    source_cursor = 0
    normalized_cursor = 0
    for group in result.groups:
        if not isinstance(group, NormalizationGroup):
            return "invalid_group_type"
        offsets = (
            group.source_start,
            group.source_end,
            group.normalized_start,
            group.normalized_end,
        )
        if any(type(offset) is not int for offset in offsets):
            return "invalid_group_offset_type"
        if group.source_start != source_cursor:
            return "invalid_source_partition"
        if group.source_end <= group.source_start:
            return "invalid_source_group_bounds"
        if group.source_end > len(result.original_text):
            return "invalid_source_group_bounds"
        if group.normalized_start != normalized_cursor:
            return "invalid_normalized_partition"
        if group.normalized_end < group.normalized_start:
            return "invalid_normalized_group_bounds"
        if group.normalized_end > len(result.normalized_text):
            return "invalid_normalized_group_bounds"
        if not isinstance(group.operations, tuple) or any(
            not isinstance(operation, str) for operation in group.operations
        ):
            return "invalid_group_operations"
        if not isinstance(group.nfd_source_indices, tuple) or any(
            type(index) is not int
            or index < group.source_start
            or index >= group.source_end
            for index in group.nfd_source_indices
        ):
            return "invalid_group_provenance"
        source_cursor = group.source_end
        normalized_cursor = group.normalized_end

    if source_cursor != len(result.original_text):
        return "invalid_source_partition"
    if normalized_cursor != len(result.normalized_text):
        return "invalid_normalized_partition"
    expected_index = _build_boundary_index(result.groups)
    if result.boundary_index != expected_index:
        return "corrupt_boundary_index"
    if not isinstance(result.boundary_index, tuple):
        return "invalid_boundary_index"
    for entry in result.boundary_index:
        if (
            not isinstance(entry, tuple)
            or len(entry) != 2
            or type(entry[0]) is not int
            or not isinstance(entry[1], tuple)
            or any(type(index) is not int for index in entry[1])
        ):
            return "invalid_boundary_index"
    return None


def _mapping_result(
    status: MappingStatus,
    *,
    original_span: Span | None = None,
    normalized_span: Span | None = None,
    reason_code: str | None = None,
) -> MappingResult:
    return MappingResult(
        status=status,
        original_span=original_span,
        normalized_span=normalized_span,
        normalization_version=NORMALIZATION_VERSION,
        reason_code=reason_code,
    )


def _validate_requested_span(
    start: object, end: object, limit: int
) -> tuple[Span | None, MappingResult | None]:
    if start is None and end is None:
        return None, _mapping_result(
            MappingStatus.AMBIGUOUS, reason_code="coordinates_required"
        )
    if type(start) is not int or type(end) is not int:
        return None, _mapping_result(
            MappingStatus.INVALID, reason_code="invalid_offset_type"
        )
    if start < 0 or end < 0 or start > end or end > limit:
        return None, _mapping_result(
            MappingStatus.INVALID, reason_code="offsets_out_of_bounds"
        )
    if start == end:
        return None, _mapping_result(
            MappingStatus.EMPTY,
            original_span=(start, end),
            reason_code="zero_length_span",
        )
    return (start, end), None


def _group_indices_at_boundary(
    result: NormalizationResult, boundary: int
) -> tuple[int, ...]:
    # The tuple index is derived from the groups and validated immediately
    # before use. Include zero-output tombstones at shared boundaries.
    lower = 0
    upper = len(result.boundary_index)
    while lower < upper:
        index = (lower + upper) // 2
        if result.boundary_index[index][0] < boundary:
            lower = index + 1
        else:
            upper = index
    index = lower
    if index < len(result.boundary_index):
        indexed_boundary, group_indices = result.boundary_index[index]
        if indexed_boundary == boundary:
            return group_indices
    return ()


def _core_normalized_to_original(
    result: NormalizationResult, start: int, end: int
) -> MappingResult:
    selected: list[NormalizationGroup] = []
    for group in result.groups:
        if group.normalized_end <= group.normalized_start:
            continue
        if group.normalized_end <= start or group.normalized_start >= end:
            continue
        if group.normalized_start < start or group.normalized_end > end:
            return _mapping_result(
                MappingStatus.AMBIGUOUS, normalized_span=(start, end),
                reason_code="partial_atomic_group",
            )
        selected.append(group)

    if not selected:
        return _mapping_result(
            MappingStatus.AMBIGUOUS, normalized_span=(start, end),
            reason_code="no_provenance_for_normalized_span",
        )
    cursor = start
    for group in selected:
        if group.normalized_start != cursor:
            return _mapping_result(
                MappingStatus.AMBIGUOUS, normalized_span=(start, end),
                reason_code="discontinuous_normalized_projection",
            )
        cursor = group.normalized_end
    if cursor != end:
        return _mapping_result(
            MappingStatus.AMBIGUOUS, normalized_span=(start, end),
            reason_code="incomplete_normalized_projection",
        )

    first = selected[0]
    last = selected[-1]
    # Inspect, but do not absorb, tombstones sharing the selected edge
    # boundaries. Tombstones between first and last are inside the source span.
    start_boundary_groups = _group_indices_at_boundary(result, start)
    end_boundary_groups = _group_indices_at_boundary(result, end)
    _ = tuple(
        result.groups[index]
        for index in start_boundary_groups
        if result.groups[index].normalized_start
        == result.groups[index].normalized_end
        and result.groups[index].source_end <= first.source_start
    )
    _ = tuple(
        result.groups[index]
        for index in end_boundary_groups
        if result.groups[index].normalized_start
        == result.groups[index].normalized_end
        and result.groups[index].source_start >= last.source_end
    )
    return _mapping_result(
        MappingStatus.MAPPED,
        original_span=(first.source_start, last.source_end),
        normalized_span=(start, end),
    )


def _core_original_to_normalized(
    result: NormalizationResult, start: int, end: int
) -> MappingResult:
    selected: list[NormalizationGroup] = []
    for group in result.groups:
        if group.source_end <= start or group.source_start >= end:
            continue
        if group.source_start < start or group.source_end > end:
            return _mapping_result(
                MappingStatus.AMBIGUOUS, original_span=(start, end),
                reason_code="partial_atomic_group",
            )
        selected.append(group)

    if not selected:
        return _mapping_result(
            MappingStatus.AMBIGUOUS, original_span=(start, end),
            reason_code="no_provenance_for_original_span",
        )
    source_cursor = start
    for group in selected:
        if group.source_start != source_cursor:
            return _mapping_result(
                MappingStatus.AMBIGUOUS, original_span=(start, end),
                reason_code="discontinuous_source_projection",
            )
        source_cursor = group.source_end
    if source_cursor != end:
        return _mapping_result(
            MappingStatus.AMBIGUOUS, original_span=(start, end),
            reason_code="incomplete_source_projection",
        )

    emitted = [group for group in selected
               if group.normalized_end > group.normalized_start]
    if not emitted:
        return _mapping_result(
            MappingStatus.EMPTY, original_span=(start, end),
            reason_code="deleted_only_span",
        )
    return _mapping_result(
        MappingStatus.MAPPED,
        original_span=(start, end),
        normalized_span=(emitted[0].normalized_start, emitted[-1].normalized_end),
    )


def _source_edge_is_whitespace_sensitive(text: str) -> bool:
    """Whether isolated normalization would trim context-sensitive edges."""

    operations = [set() for _ in text]
    atoms = _canonical_nfd_atoms(text, operations)
    filtered = _post_nfd_atoms(atoms, operations)
    if not filtered:
        return False
    return (
        ord(filtered[0].char) in WHITE_SPACE_CODEPOINTS
        or ord(filtered[-1].char) in WHITE_SPACE_CODEPOINTS
    )


def _independently_normalize(text: str) -> str:
    operations = [set() for _ in text]
    atoms = _canonical_nfd_atoms(text, operations)
    filtered = _post_nfd_atoms(atoms, operations)
    units = _collapse_whitespace(filtered, operations)
    left = 0
    right = len(units)
    while left < right and units[left].char == " ":
        left += 1
    while right > left and units[right - 1].char == " ":
        right -= 1
    return "".join(unit.char for unit in units[left:right])


def _round_trip_failure(
    result: NormalizationResult,
    original_span: Span,
    normalized_span: Span,
) -> str | None:
    normalized_back = _core_original_to_normalized(
        result, original_span[0], original_span[1]
    )
    if (
        normalized_back.status is not MappingStatus.MAPPED
        or normalized_back.normalized_span != normalized_span
    ):
        return "normalized_round_trip_mismatch"
    original_back = _core_normalized_to_original(
        result, normalized_span[0], normalized_span[1]
    )
    if (
        original_back.status is not MappingStatus.MAPPED
        or original_back.original_span != original_span
    ):
        return "original_round_trip_mismatch"

    normalized_projection = "".join(
        result.normalized_text[group.normalized_start:group.normalized_end]
        for group in result.groups
        if group.normalized_end > group.normalized_start
        and group.normalized_start >= normalized_span[0]
        and group.normalized_end <= normalized_span[1]
    )
    expected_normalized = result.normalized_text[
        normalized_span[0]:normalized_span[1]
    ]
    if normalized_projection != expected_normalized:
        return "group_projection_mismatch"

    original_slice = result.original_text[original_span[0]:original_span[1]]
    if not _source_edge_is_whitespace_sensitive(original_slice):
        if _independently_normalize(original_slice) != expected_normalized:
            return "substring_normalization_mismatch"
    return None


def _prepare_mapping(
    result: object, start: object, end: object, limit_kind: str
) -> tuple[NormalizationResult | None, Span | None, MappingResult | None]:
    try:
        verify_runtime()
    except UnsupportedNormalizationRuntime:
        return None, None, _mapping_result(
            MappingStatus.INVALID, reason_code="unsupported_runtime"
        )
    result_error = _validate_result(result)
    if result_error is not None:
        return None, None, _mapping_result(
            MappingStatus.INVALID, reason_code=result_error
        )
    assert isinstance(result, NormalizationResult)
    limit = (
        len(result.original_text)
        if limit_kind == "original"
        else len(result.normalized_text)
    )
    span, early = _validate_requested_span(start, end, limit)
    if (
        early is not None
        and early.status is MappingStatus.EMPTY
        and limit_kind == "normalized"
        and type(start) is int
        and type(end) is int
    ):
        early = _mapping_result(
            MappingStatus.EMPTY,
            normalized_span=(start, end),
            reason_code="zero_length_span",
        )
    return result, span, early


def original_span_to_normalized(
    result: NormalizationResult,
    start: int | None,
    end: int | None,
) -> MappingResult:
    """Map a complete original-text span to normalized coordinates exactly."""

    prepared, span, early = _prepare_mapping(result, start, end, "original")
    if early is not None:
        return early
    assert prepared is not None and span is not None
    candidate = _core_original_to_normalized(prepared, span[0], span[1])
    if candidate.status is not MappingStatus.MAPPED:
        return candidate
    assert candidate.normalized_span is not None
    failure = _round_trip_failure(
        prepared, span, candidate.normalized_span
    )
    if failure is not None:
        return _mapping_result(
            MappingStatus.AMBIGUOUS,
            original_span=span,
            normalized_span=candidate.normalized_span,
            reason_code=failure,
        )
    return candidate


def normalized_span_to_original(
    result: NormalizationResult,
    start: int | None,
    end: int | None,
) -> MappingResult:
    """Map a complete normalized-text span to original coordinates exactly."""

    prepared, span, early = _prepare_mapping(result, start, end, "normalized")
    if early is not None:
        return early
    assert prepared is not None and span is not None
    candidate = _core_normalized_to_original(prepared, span[0], span[1])
    if candidate.status is not MappingStatus.MAPPED:
        return candidate
    assert candidate.original_span is not None
    failure = _round_trip_failure(
        prepared, candidate.original_span, span
    )
    if failure is not None:
        return _mapping_result(
            MappingStatus.AMBIGUOUS,
            original_span=candidate.original_span,
            normalized_span=span,
            reason_code=failure,
        )
    return candidate
