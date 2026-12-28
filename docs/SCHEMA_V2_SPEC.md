# Schema v2 — Architecture Specification

**Status:** Architecture specification for future implementation. Schema v2 is
not implemented by this document. The current v1 schemas, data, models, API,
and behavior remain unchanged until implementation is separately approved.

## 1. Versioning and compatibility

- A v2 record has `schema_version: "2.0"`.
- Existing v1 records remain valid and unchanged. V1 and v2 records coexist
  during migration and must be distinguishable by schema version or by the
  explicitly selected v1/v2 reader.
- No reader silently converts v1 to v2. Every v1-to-v2 conversion is an
  explicit, documented operation with a conversion report and preserved
  source provenance.
- Existing v1 approvals do not approve newly introduced v2 annotations.
  V2 annotations require their own review and approval.
- Existing v1 API endpoints and response contracts remain unchanged. V2 uses
  explicit v2 API contracts; clients must not infer v2 from a v1 response.

## 2. Annotation granularity

| Task | Granularity | Cardinality |
| --- | --- | --- |
| Intent | Segment | Single-label |
| Dialogue act | Segment | Single-label |
| Emotion | Message | Multi-label, with exclusive `neutral` and `unknown` |
| Dialect | Message | Single-label |
| Language | Message | Single-label |
| Script style | Message | Single-label |
| Orthography | Message | Single-label |
| Slots | Text span | Typed span with nullable segment owner |

A message may contain multiple segments and therefore multiple intents. Each
segment has exactly one intent and one dialogue act. Message-level labels are
not copied to segments. Span-level slots are not duplicated merely because a
message contains multiple segments.

## 3. V2 record shape

The v2 message is the unit of identity, splitting, and provenance. Its
annotation payload contains:

- `schema_version`, exactly `"2.0"`;
- stable record `id`;
- exact original `text`;
- `normalization_version` and derived `normalized_text`;
- message-level `emotion` (a list), `dialect`, `language`, `script_style`, and
  `orthography`;
- ordered `segments`;
- `slots` (each with a stable `slot_id` unique within the message);
- `comparisons` (empty when no comparison is annotated);
- message-level `split`, one of `train`, `validation`, or `test`, and
  lifecycle/provenance metadata appropriate to the record store.

The v2 dataset contract must reject unknown fields unless a field is
explicitly designated as extensible metadata. The v2 draft contract remains
distinct from the approved record. Drafts may be incomplete only when each
missing or unresolved item is explicitly represented in a reviewable way.
Use a draft-only `unresolved_items` list whose entries identify a `field_path`
and explain the missing or ambiguous evidence in `reason`. A missing draft
value may be null only where the draft schema explicitly permits null; it
must not be confused with a valid semantic null such as an unowned slot's
`segment_id`. Missing IDs or offsets must never be guessed or approximated.
Deterministic generation is allowed only when source evidence makes the
result unambiguous; otherwise the draft records the unresolved item for human
review. A draft is not a final v2 record or a training-ready record.

All final v2 records contain every required annotation field. Before approval,
a final record must pass complete structural and semantic validation,
including all task labels, spans, IDs, relationships, and split constraints.
Unknown taxonomy values are rejected; they are not coerced to `other`,
`unknown`, or another label.

### Common validation invariants

- Every populated ID is a non-empty string. Final records require every ID;
  unresolved draft IDs must be represented through the draft-only
  `unresolved_items` mechanism, not fabricated. IDs are unique within their
  declared scope: record IDs within the dataset, segment and slot IDs within
  a message, comparison IDs within a message, and participant IDs within a
  comparison.
- Segment and slot offsets are integers, not booleans. `end` is greater than
  `start`; both endpoints and the full span remain within original-text
  bounds.
- Every slot `value` exactly equals its original-text substring.
- Emotion labels contain no duplicates. `neutral` and `unknown` are each
  mutually exclusive with every other emotion label, including each other.
- All enum/taxonomy-valued fields reject values outside their declared
  taxonomy.

## 4. Segments and task annotations

Each segment contains exactly:

- `segment_id` — unique within its message;
- `start` — inclusive original-text code-point offset;
- `end` — exclusive original-text code-point offset;
- `intent` — one value from the v2 intent taxonomy;
- `dialogue_act` — one value from the dialogue-act taxonomy.

Segment text is derived as `text[start:end]`; it is not separately editable or
stored as an independent annotation. Segments are ordered by source position,
must be in range, and must not overlap. Adjacent segments are valid.

Annotate the smallest meaningful span expressing a communicative task.
Multiple clauses that express the same task may share one segment. Independent
tasks use separate segments. A social-only segment may use `no_task`; a
message containing both social and task content should annotate those spans
separately when their boundaries are clear. Do not force gratitude, greeting,
or politeness into an existing task intent.

`no_task` is for social-only or other non-task communicative segments,
including greetings, thanks, and statements without a supported
information-seeking task. `out_of_scope` is for meaningful requests outside
the supported project domain. For example, a greeting such as “مرحبا” has
intent `no_task` and dialogue act `greeting`; “شكراً” has intent `no_task`
and dialogue act `thanks`; “أنا بدرس هندسة البرمجيات” has intent `no_task`
and dialogue act `statement`; “كم راتب مهندس البرمجيات؟” has intent
`ask_salary` and dialogue act `question`; “قارن بين هندسة البرمجيات وعلم
الحاسوب” has intent `compare_paths` and dialogue act `request` when it is
primarily asking the assistant to perform the comparison; “ما عاصمة اليابان؟”
has intent `out_of_scope` and dialogue act `question`. These examples show
that intent describes the task/domain while dialogue act describes the
communicative action.

## 5. V2 normalization and offset mapping

### 5.1 Coordinate and compatibility contract

- All v2 segment and slot offsets refer to the exact, immutable original
  `text`, never to `normalized_text`. Offsets are Python Unicode code-point
  indices, start-inclusive and end-exclusive. A stored slot's `value` remains
  exactly `text[start:end]`.
- JavaScript string indices are UTF-16 code units. A frontend must explicitly
  convert v2 code-point offsets before slicing or highlighting the original
  JavaScript string; it must not pass Python offsets directly to `slice` or
  `substring`.
- V2 normalization is deterministic and versioned. It is a separate
  representation used for model input and label projection. V1 normalization,
  offsets, models, training and inference behavior, and API contracts remain
  unchanged.
- The future isolated implementation module is `src/data/v2_normalization.py`.
  It must not replace or alter the v1 normalizer.

### 5.2 Version and reproducibility

`normalization_version` identifies the complete v2 normalization policy,
including its algorithm revision, Unicode database version, and whitespace
policy revision. The exact Unicode database version is a required
implementation-time pinned value; this specification intentionally does not
invent it. At runtime, the implementation records and checks the active
`unicodedata.unidata_version` against that pinned value. A mismatch fails
closed with an unsupported-version result; it must not silently produce a
different normalized string or mapping.

The implementation must pin its supported Python runtime and use the same
provenance-aware NFD algorithm and policy code in every supported environment.
NFD decomposition, canonical combining classes, and general categories must
come from the pinned Unicode database. The implementation must not rely on
locale-sensitive behavior, platform defaults, `str.isspace()`, or regular
expression `\\s` for v2 whitespace classification. Given the same original
code-point sequence, normalization version, and pinned runtime data, the
normalized text, groups, and mapping results must be identical. The version
identifier and runtime compatibility check make drift detectable rather than
silently accepting it.

Final records must declare the supported normalization version and contain
exactly the text derived from their immutable original. Every final segment
and slot span must map with the exact round-trip guarantees below. Validation,
canonical serialization, hashing, approval, and promotion reject inconsistent
records; these boundaries do not repair or silently normalize them.
Final canonical serialization and hashing require a `DatasetRecordV2` model;
generic Pydantic payloads cannot stand in for validated final records.

### 5.3 Normalization pipeline

The v2 pipeline applies these steps in order, while carrying provenance
through every step:

1. Canonically decompose to NFD and apply Unicode canonical combining-class
   ordering. Reordering is stable for marks with equal combining class.
2. Remove code points whose Unicode general category is `Mn`, except retain
   U+0654 ARABIC HAMZA ABOVE when its canonical combining sequence is attached
   to the most recent non-mark starter U+064A ARABIC LETTER YEH or U+0648
   ARABIC LETTER WAW. A new non-mark starter begins a new association scope.
   This rule applies identically to precomposed `ئ`/`ؤ` after NFD and to the
   equivalent decomposed sequences `ي\u0654`/`و\u0654`. U+0654 that is orphaned
   or attached to another base is removed; all other `Mn` code points,
   including ordinary vowel marks and U+0655 HAMZA BELOW, are removed.
3. Remove Arabic tatweel U+0640.
4. Map only U+0623 (`أ`), U+0625 (`إ`), and U+0622 (`آ`) to U+0627 (`ا`).
   No broader Arabic-letter folding is implied.
5. Classify whitespace using exactly the Unicode `White_Space` set below.
   Replace each maximal run with one ASCII space U+0020, then remove such
   runs at the beginning and end of the complete message.

For this policy, `White_Space` is exactly U+0009–U+000D, U+0020, U+0085,
U+00A0, U+1680, U+2000–U+200A, U+2028, U+2029, U+202F, U+205F, and U+3000.
U+200B ZERO WIDTH SPACE, U+200C ZERO WIDTH NON-JOINER, U+200D ZERO WIDTH
JOINER, and variation selectors are not in this set and are not removed by
the whitespace step. They are preserved unless a preceding explicit
normalization rule applies. Arabizi, Latin text, emoji, and other scripts
receive no unlisted transliteration or script-specific folding.

### 5.4 Provenance groups and boundary index

Normalization groups are the authoritative mapping representation. Each
group records a contiguous original source interval `[source_start,
source_end)`, its normalized output interval `[normalized_start,
normalized_end)`, and the transformation/provenance needed to explain the
result. The groups partition the original text in source order; a group may
emit zero, one, or several normalized code points. Zero-output groups are
retained as tombstones for deleted or trimmed source material. A whitespace
run that collapses to one space is one many-to-one group. A source code point
that decomposes to multiple NFD code points is represented within its source
group, not as invented source positions.

Groups preserve source order and contiguous source coverage. Canonical
reordering occurs only within the relevant normalization group; provenance
for reordered outputs remains attached to that group. A derived boundary
index may accelerate lookup from normalized boundaries to candidate groups,
but is only an optimization. It is rebuilt from and checked against the
groups; it is never a second source of truth.

NFD may decompose one source code point into multiple code points. The
implementation carries that source code point's provenance through every
decomposition output and through stable canonical reordering. For example,
`a\u0315\u0300` is canonically reordered at the NFD stage to
`a\u0300\u0315` (U+0315 has combining class 232 and U+0300 class 230 in the
relevant Unicode data). Under this pipeline both marks are then removed as
`Mn`, leaving `a`; the group still records the complete original interval
and the intermediate provenance. A span that cuts through an atomic group
cannot claim only part of the reordered/decomposed provenance and is
ambiguous.

`Mn` code points are removed after NFD. `Mc` and `Me` are not removed merely
because they are marks: they are retained unless another explicit pipeline
rule removes them. Their actual canonical combining class still governs NFD
ordering, and any retained/reordered output remains associated with its
whole source group. A leading combining mark with no preceding starter is an
orphan group; it is not attached to an arbitrary following character. If it
is removed, its source interval remains a tombstone. A mark following a
starter belongs to that starter's normalization group, so a boundary that
would split the starter from its marks is not assumed to be unambiguous.

### 5.5 Mapping contract and deleted-character boundaries

The mapper accepts a span in one coordinate system plus the exact
normalization result/version and returns a structured result in the other
coordinate system. It does not locate a slot by searching for its text
value. Callers must provide the span coordinates, so repeated values at
different positions remain distinct and mapping does not depend on slot
order.

For normalized-to-original mapping, the mapper selects complete non-empty
groups covering the requested normalized span. The requested boundaries must
coincide with group boundaries. The candidate original span begins at the
first selected group's source start and ends at the last selected group's
source end. Any tombstones strictly between those selected groups lie inside
the resulting contiguous original span and are included. Tombstones
immediately before or after the selected output are inspected as well: they
are excluded from the candidate span, rather than silently absorbed at an
edge. This permits a normalized word to map to its exact source word even
when deleted material is adjacent to it, while making an attempt to include
that edge deletion a distinct, potentially ambiguous original span.

For original-to-normalized mapping, source boundaries must align with
complete groups. A span may include tombstones strictly between selected
output groups; those deletions are internal and are represented by the
contiguous source interval. A span that includes only deleted material has
no normalized span and returns `empty`. A boundary that cuts through a
decomposition, combining-mark, or other atomic group is `ambiguous`, not
rounded to a nearby boundary. Standalone leading/trailing tombstones are not
automatically assigned to the adjacent output group. If the supplied source
span includes such a boundary tombstone, the mapper must establish that both
mapping directions return the same exact span; otherwise it reports
`ambiguous` rather than guessing.

Every successful mapping is contiguous and satisfies both round trips:

- For a mapped original span, original → normalized → original returns the
  identical original `[start, end)`.
- For a mapped normalized span, normalized → original → normalized returns
  the identical normalized `[start, end)`.

The result must also agree with the group-projected text. Where an extracted
original slot substring is independently normalizable without changing its
span-edge meaning, its normalized form must equal the predicted normalized
slot value. Whole-message trimming is context-sensitive, so this check must
not re-run global trim on an isolated substring and misclassify an internal
collapsed whitespace group. Round-trip and group-projection checks remain
mandatory. A discontinuous source projection, partial group, multiple
candidate spans, version mismatch, or failed round trip cannot be returned
as a successful mapping.

Repeated normalized values are not inherently ambiguous when the caller
supplies distinct normalized spans: each span is mapped by its provenance
coordinates. A value-only lookup, missing occurrence coordinates, or
multiple provenance candidates is ambiguous. The mapper must not use
`.find()`, slot ordering, or a prior slot's location to choose an occurrence.

### 5.6 Results and handling

Mapping results use explicit statuses:

- `mapped`: both spans and the normalization version are returned, and
  contiguity and round-trip checks passed.
- `empty`: the requested valid span emits no normalized content, such as a
  span containing only deleted marks/tatweel or a zero-length span. It is
  not a valid slot span.
- `ambiguous`: a boundary cuts a group, a value-only/repeated occurrence
  cannot be resolved, provenance is discontinuous, or exact round-trip
  checks fail.
- `invalid`: malformed offsets, booleans used as integers, negative or
  out-of-bounds spans, corrupt group data, or a mismatched/unsupported
  normalization version.

For draft annotation, `ambiguous` mapping is recorded in
`unresolved_items` with the affected field path and reason; it is never
replaced by an approximate offset. `empty` cannot supply a slot span.
`invalid` input is rejected or quarantined at the relevant data boundary.
At inference time, only `mapped` results can ground a returned span;
ambiguous, empty, or invalid results must not be emitted as guessed V2 slot
offsets. Exact API error/omission presentation is defined by the future V2
API contract, not by the mapper.

### 5.7 Separation from semantic validation

The mapper is responsible only for coordinate conversion, normalization
version checks, source contiguity, group-boundary validity, and bidirectional
round-trip correctness. It does not decide whether a span is a slot, whether
two slots overlap, which segment owns a slot, whether ownership is
semantically clear, or whether a comparison participant is compatible.

V2 schema and dataset validators remain responsible for integer and
original-text bounds, exact `slot.value == text[start:end]`, slot overlap
policy, segment containment, nullable ownership, comparison references, and
all other semantic rules in this specification. The integration contract is:
the caller supplies a valid coordinate span and the matching versioned
normalization result; the mapper returns either a round-trip-verified
coordinate result or an explicit failure status; validators then apply V2
structural and semantic rules to original-text annotations. A successful
mapping does not itself establish semantic ownership or make an annotation
valid.

### 5.8 Required tests

Tests must cover:

- Pinned normalization version and Unicode database mismatch behavior;
  identical outputs/groups across supported environments; exact `White_Space`
  membership and exclusions (including U+200B, ZWJ, and variation selectors).
- NFD one-to-many decomposition; canonical combining-mark reordering with
  preserved provenance; equal-class stability; orphan marks; `Mn` removal
  with the U+0654-on-yeh/waw exception; `Mc`/`Me` retention; decomposed and
  precomposed Arabic text, including equivalent `ئ`/`ؤ` and decomposed forms.
- Arabic hamza regression examples `الأسئلة`, `مسؤول`, `البيئة`, `بئر`, and
  `سُئل`; ordinary harakat removal; U+0654 orphan/other-base deletion; and
  continued folding of `أ`, `إ`, and `آ` to `ا`.
- Tatweel removal; the three explicitly folded alef forms; unchanged
  unsupported alef forms; whitespace run collapse and leading/trailing trim.
- Arabic, English, Arabizi, mixed-script, emoji, variation-selector, and ZWJ
  input, including supplementary characters before, inside, and after spans.
- Full and partial normalization groups, boundaries inside a group, deleted
  characters strictly inside a span and immediately before/after it, leading
  and trailing tombstones, and a span containing only deleted content.
- Repeated slot values with explicit coordinates, value-only repeated lookup,
  overlapping candidate spans, and deterministic behavior independent of
  slot order.
- Both mapping directions, contiguous source projection, group-projection
  agreement, exact bidirectional round trips, zero-length and out-of-bounds
  spans, booleans as offsets, corrupted provenance, and unsupported versions.
- Python code-point offsets and explicit JavaScript UTF-16 conversion around
  multiple emoji, with exact original substring assertions.

Tokenizer configuration and implementation are not changed by this mapping
design. When model labels are projected, tests must verify normalized-span
mapping first and then the existing tokenizer offset projection separately.

## 6. Slot structure and ownership

Each v2 slot contains `slot_id`, `name`, `value`, `start`, `end`, and
`segment_id`. `slot_id` is stable and unique within its message. `segment_id`
is either an existing ID in the same message or null.

- Slot span must be non-empty and exactly equal to `text[start:end]`.
- Slot offsets use the original-text convention above.
- A non-null `segment_id` identifies the segment that semantically owns the
  slot, and the complete slot span must be contained within that segment's
  original-text boundaries.
- Spatial containment alone does not establish semantic ownership. Annotators
  assign a segment only when the slot is semantically owned by it; if that
  ownership is unclear, `segment_id` is null.
- Null means no single segment can be assigned reliably, including shared or
  unclear ownership. Null does not authorize an invented or best-guess owner.
- A slot has at most one owner. V2 does not allow multiple owners.
- Slot types are drawn from the existing supported slot taxonomy unless that
  taxonomy is explicitly revised in a later approved specification.

A slot crossing multiple segment boundaries must have null ownership. Since
v2 segments cannot overlap and a slot cannot have multiple owners, no
cross-boundary slot can have a non-null owner.

### Slot span overlap policy

Slot overlap is evaluated within one record using each slot's half-open
`[start, end)` span over the immutable original text, in Python Unicode
code-point offsets. For any two slots, their spans overlap exactly when
`max(start_a, start_b) < min(end_a, end_b)`.

- Any overlap between two slots is invalid, regardless of slot type. This
  rejects partial overlap, full containment, and identical spans.
- Adjacent spans are valid: `end_a == start_b` (or `end_b == start_a`) is not
  overlap.
- Repeated slot values are valid when they occupy distinct, non-overlapping
  positions in the original text. Each occurrence has its own `slot_id` and
  explicit offsets; value equality does not merge occurrences.
- An overlap never licenses automatic span inference, shifting, trimming, or
  repair. A final record with overlapping slots fails validation. In a draft,
  the annotator must correct the evidence-backed spans, or omit the affected
  unresolved span annotation and record the relevant field path and reason in
  `unresolved_items`. The draft must not retain an overlapping candidate as
  if it were a resolved annotation.
- Non-overlapping character spans do not by themselves guarantee that every
  span can be represented as a BIO label sequence after tokenization. Dataset
  preparation must independently check tokenizer alignment and token-level
  representability; this policy does not change the tokenizer or BIO scheme.

Expected examples for `text = "abcdef"`:

| Slot spans | Expected result | Reason |
| --- | --- | --- |
| `[0, 2)` (`"ab"`), `[2, 4)` (`"cd"`) | Accept | Adjacent spans |
| `[0, 2)` (`"ab"`), `[4, 6)` (`"ef"`) | Accept | Disjoint spans |
| `[0, 4)` (`"abcd"`), `[3, 6)` (`"def"`) | Reject | Partial overlap |
| `[0, 6)` (`"abcdef"`), `[1, 4)` (`"bcd"`) | Reject | One span contains the other |
| `[0, 3)` and `[0, 3)` | Reject | Identical spans, even with different slot types |

The same value may occur more than once: for `text = "CS CS"`, slots
`[0, 2)` and `[3, 5)` both have value `"CS"` and are accepted. Expected
validation tests must cover each accept/reject case above, confirm that
different slot types do not permit overlap, verify that repeated values at
distinct positions remain valid, and verify that an unresolved draft does not
silently retain or repair an overlapping span. A separate training-data test
must check BIO representability after the existing tokenizer projection.

## 7. Taxonomies

### Intent — one label per segment

`compare_paths`, `ask_admission_score`, `ask_salary`, `ask_university_info`,
`ask_tuition_fees`, `ask_scholarship`, `ask_job_requirements`,
`ask_career_path`, `ask_university_location`, `ask_major_courses`,
`ask_job_opportunities`, `out_of_scope`, `no_task`.

- `out_of_scope`: a meaningful request outside the supported project domain.
- `no_task`: no supported information-seeking or task-oriented request,
  including greetings, thanks, and social-only messages.
- Do not use `no_task` merely because a message is short.
- Emotion and dialect do not determine intent.
- `compare_paths` supports two or more explicitly mentioned supported
  education/career path participants, including majors, jobs, and industries.

### Dialogue act — one label per segment

`question`, `request`, `greeting`, `thanks`, `apology`, `confirmation`,
`correction`, `disagreement`, `acknowledgment`, `clarification_request`,
`complaint`, `farewell`, `statement`, `other`, `unknown`.

Classify the primary communicative function, not grammatical form alone.
Intent identifies the information/task requested; dialogue act identifies
the communicative action. For mixed question/request cases, use `request`
when the utterance primarily asks the assistant to perform an action;
otherwise use `question`. `thanks` is a dialogue act; `gratitude` is an
emotion label.

### Emotion — message-level, multi-label

`neutral`, `confusion`, `frustration`, `anger`, `satisfaction`, `gratitude`,
`sadness`, `excitement`, `anxiety`, `other`, `unknown`.

Multiple clearly expressed emotions may coexist. `neutral` is exclusive and
means no non-neutral emotion is annotated. `unknown` is exclusive and means
the evidence is insufficient. `other` means a clear emotion outside the
taxonomy. Do not infer emotion from intent alone. Emotion intensity is not in
v2. Every final message has a non-empty, duplicate-free emotion annotation;
use `neutral` when no non-neutral emotion is expressed and `unknown` when
evidence is insufficient.

### Dialect — message-level, single-label

`jordanian`, `palestinian`, `syrian`, `lebanese`, `egyptian`, `saudi`,
`emirati`, `kuwaiti`, `qatari`, `bahraini`, `omani`, `iraqi`, `yemeni`,
`sudanese`, `maghrebi`, `msa`, `mixed_dialect`, `other`, `unknown`,
`not_applicable`.

Use `mixed_dialect` only when multiple dialects are clearly present. Do not
infer dialect from one shared or ambiguous word. `unknown` means insufficient
evidence; `other` means an identifiable dialect outside the taxonomy;
`not_applicable` applies when dialect classification does not apply, such as
an entirely English message. `msa` is retained as a practical category.

### Language — message-level, single-label

`arabic`, `english`, `mixed`, `other`, `unknown`. Arabizi is Arabic expressed
using Latin characters; it is not English.

### Script style — message-level, single-label

`arabic_script`, `latin_script`, `mixed_arabic_latin`, `other`, `unknown`.
This describes writing system, not language or dialect.

### Orthography — message-level, single-label

`standard_arabic`, `informal_arabic`, `arabizi`, `standard_english`, `mixed`,
`other`, `unknown`.

- Fully Arabizi Arabic text uses `arabizi`.
- Informal Arabic in Arabic script uses `informal_arabic`.
- Standard Arabic uses `standard_arabic`; standard English uses
  `standard_english`.
- Combining distinct orthographic conventions uses `mixed`.
- Orthography is distinct from language and script classification.

### Unknown, other, and not applicable

- `unknown`: evidence is insufficient for a reliable label.
- `other`: the phenomenon is identifiable but outside the supported taxonomy.
- `not_applicable`: the task or attribute does not meaningfully apply.

These values are not interchangeable. Confidence scores, if introduced later,
are metadata and never replace annotation labels.

## 8. Comparison representation

A comparison is represented as a relation attached to the relevant
`compare_paths` segment, not as an expanding enum for every entity-type pair.
Its structure is:

```json
{
  "comparison_id": "cmp-1",
  "segment_id": "seg-2",
  "operation": "compare",
  "participants": [
    {
      "participant_id": "part-1",
      "entity_type": "major",
      "entity_value": "هندسة البرمجيات",
      "slot_id": "slot-1"
    },
    {
      "participant_id": "part-2",
      "entity_type": "major",
      "entity_value": "علم الحاسوب",
      "slot_id": "slot-2"
    }
  ]
}
```

`operation` is a controlled, extensible value. `compare` is the initial
supported operation. New operation values require an explicit taxonomy and
validation update; arbitrary strings are invalid.

Validation rules:

- `comparison_id` is unique within its message.
- `participant_id` is unique within its comparison.
- `segment_id` references an existing segment whose intent is
  `compare_paths`.
- Each comparison has at least two participants.
- Participants are ordered by the original-text `start` offset of their
  referenced slots. Tied or otherwise ambiguous mention order is invalid and
  must be reviewed rather than resolved by array order.
- Every participant references an existing compatible slot by `slot_id`.
  That slot's `segment_id` must equal the comparison's `segment_id`; a slot
  with null segment ownership cannot be a comparison participant. The
  participant's `entity_value` must exactly equal the referenced slot's
  `value`, and the slot type must be compatible with `entity_type`.
- A participant cannot reuse another participant's `slot_id` within the same
  comparison; participants represent distinct explicit entity spans.
- Participants require explicit entity spans. Do not invent implicit or
  unresolved participants.

`entity_type` is independent of the slot taxonomy. Initially, supported
comparison entity types map to slot types as follows: `major` → `major`,
`job` → `job_title`, and `industry` → `industry`. Add future entity types
through the entity taxonomy and its explicit compatibility mapping to slot
types; the comparison structure remains unchanged. A future entity type that
has no compatible slot type requires an approved span/type representation
change before it can be used as a participant.

This representation supports mixed entity types and three or more
participants. Preserve deterministic mappings for the v1 comparison types:
`major_major`, `job_job`, `major_job`, `industry_industry`, `industry_job`,
and `industry_major`. If a v1 record cannot map deterministically, leave it
v1 or flag it for review; do not guess. Array position is not identity;
comparisons reference slots only by stable `slot_id`, never by array index
or implicit ordering.

## 9. Data lifecycle and review

Keep these states distinct:

1. **Draft:** generated or authored candidate not yet approved.
2. **Human-reviewed:** a reviewer recorded a decision on an exact version.
3. **Approved:** all required v2 annotations passed the human-review gate.
4. **Promoted:** an approved record was explicitly added to the
   training-ready dataset through the promotion workflow, which references
   the exact approved payload version.
5. **Synthetic test:** generated evaluation material in its isolated test
   lifecycle; not a training record or human-authored gold benchmark.

Generated records remain drafts until reviewed. Pending, rejected, and
needs-revision records are not approved. Approved records are not
training-ready until promoted. Review history is append-only and auditable;
retain versioned snapshots, source hashes, reviewer decisions, corrections,
and promotion provenance. Approval is bound to the exact schema version and
exact annotation payload reviewed by a reproducible payload hash or
equivalent immutable snapshot. Promotion references that approved payload
version; later edits require a new review and approval.

Synthetic test records stay separate from training, validation, drafts, and
few-shot examples, with distinct dataset provenance and storage isolation.
The `test` split designation alone is insufficient to distinguish synthetic
test data from an independent human-authored test benchmark. Synthetic test
results must not be used to improve prompts or train models. Synthetic
evaluation is not equivalent to an independently human-authored gold
benchmark.

## 10. Dataset counting and splitting

Report separate counts for messages, segments, intent instances, dialogue-act
instances, emotion labels, dialect labels, language labels, script-style
labels, orthography labels, slot spans, and comparison participants. Intent
quotas count segment-level intent instances, not messages. A message counts
toward a fully annotated target only when all required v2 annotations are
present and valid.

Assign splits at message level; every segment and annotation from one message
stays in that split. Check exact-text and normalized-text duplicates across
splits. Preserve source/group information when available and check related
message leakage. Keep synthetic test data physically and logically separate
from training and validation.

## 11. Model and evaluation strategy

Intent classification and slot extraction remain the first priorities.
Establish separate task-specific baselines before experimenting with a
shared encoder and multiple task heads. Existing AraBERT intent and slot
models and Qwen integration are v1 implementations; this specification does
not claim that v2 heads or multi-task learning already exist.

- Evaluate segment boundary detection separately from intent classification
  on gold segments.
- Also evaluate end-to-end segmentation plus intent prediction.
- Evaluate dialogue act, emotion, dialect, language, script style, and
  orthography at their declared granularity with task-appropriate metrics.
- Evaluate slots by exact span/type and segment association, including null
  ownership.
- Report negative transfer in any later shared-model experiment. Do not
  assume multi-task learning is superior; retain a separate intent model if
  shared training reduces intent performance.
- Keep training, validation, synthetic test, and independent human benchmark
  roles distinct. Do not use synthetic test results for model or prompt
  improvement.

## 12. API and frontend compatibility

Existing v1 endpoints and response contracts remain unchanged. Add explicit
v2 API contracts. V1 and v2 frontend response handling remain distinguishable;
do not silently reinterpret a v1 `intent` string or flat slots as v2
segments. V2 responses expose message-level annotations, segments, slots,
ownership, and comparisons under the v2 contract. A v2 client validates
segment/slot offsets against original text and renders each segment and its
associated slots while representing null ownership explicitly.

When rendering spans, the frontend converts each Python code-point offset to
the corresponding UTF-16 code-unit index in the original JavaScript string.
It performs the conversion before any highlight, slice, or selection
operation, and uses the original text as the target. Supplementary characters
such as emoji must not shift the displayed slot or segment boundaries.

## 13. Migration phases

1. Freeze and review this specification.
2. Create a canonical taxonomy module.
3. Introduce versioned v2 schemas and explicit converters.
4. Implement normalization offset mapping and validation.
5. Implement segment, slot, and comparison validation.
6. Upgrade generation and review workflows without weakening human review.
7. Build task-specific training and evaluation baselines.
8. Introduce v2 API and frontend support while preserving v1.
9. Conduct scientific evaluation using appropriately separated benchmarks.

Every phase must preserve v1 behavior and data. Conversion is explicit,
review provenance is retained, and no generated or converted annotation
becomes approved or training-ready without the required v2 review and
promotion steps.
\n
