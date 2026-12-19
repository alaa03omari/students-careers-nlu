# Project Decisions

This document records decisions visible in the current repository.
It does not claim mentor approval or invent decision dates.

## Project Scope

**Decision:** Build a Students & Careers Arabic NLU project for intent
classification and slot extraction.

**Rationale:** The repository defines 12 student/career intents, 8 slot
types, 5 language categories, and an annotation-guideline document.

**Status:** Implemented for the taxonomy and data schema; planned for the
completed model application.

## 12-Intent Taxonomy

**Decision:** Use exactly 12 intents:

- `compare_paths`
- `ask_admission_score`
- `ask_salary`
- `ask_university_info`
- `ask_tuition_fees`
- `ask_scholarship`
- `ask_job_requirements`
- `ask_career_path`
- `ask_university_location`
- `ask_major_courses`
- `ask_job_opportunities`
- `out_of_scope`

**Rationale:** The intent names are repeated in the configuration,
validation models, generation prompts, and annotation guidelines.

**Status:** Implemented.

## `compare_paths` Industry Expansion

**Decision:** Expand `compare_paths` to support comparisons involving
industries, not only majors and job titles.

**Rationale:** The current manager and quality rules include `industry`
as a comparable entity and define three industry comparison types.

**Status:** Implemented in configuration and validation logic.

## Six Comparison Types

**Decision:** Support:

- `major_major`
- `job_job`
- `major_job`
- `industry_industry`
- `industry_job`
- `industry_major`

**Rationale:** The manager maps slot-category pairs to these six types,
and the quality validator applies corresponding required/forbidden slot
rules.

**Status:** Implemented.

## Eight Slot Types

**Decision:** Use exactly 8 slot types:

- `major`: academic major or field of study.
- `university`: university or educational institution.
- `city`: city.
- `job_title`: profession or occupational role.
- `degree_level`: academic degree level.
- `admission_year`: admission year.
- `country`: country.
- `industry`: economic or business sector.

**Rationale:** These values are defined in the current dataset schema,
generation configuration, and annotation guidelines.

**Status:** Implemented.

## Language Categories

**Decision:** Support five language categories:

- `jordanian_arabic`
- `formal_arabic`
- `code_switching`
- `arabizi`
- `english`

**Rationale:** These categories are present in the schema, configuration,
quality validators, and annotation guidelines.

**Status:** Implemented.

## Code-Switching and Arabizi Handling

**Decision:** Treat code-switching as meaningful Arabic-English mixing,
and treat Arabizi as Arabic written using Latin characters and numbers.

**Rationale:** The annotation guidelines describe these distinctions.
The quality validator checks code-switching for Arabic and English content,
and checks Arabizi for Latin letters and recognizable transliteration
markers.

**Status:** Implemented for validation; human adjudication remains required
for ambiguous cases.

## Final Dataset Schema

**Decision:** Preserve the final approved schema:

- `id`
- `text`
- `normalized_text`
- `language`
- `intent`
- `slots`
- `split`

Each slot contains `name`, `value`, `start`, and `end`.

**Rationale:** `DatasetRecord` and `Slot` in `validate_dataset.py` define
this schema and reject extra fields.

**Status:** Implemented.

## Draft Schema Separation

**Decision:** Keep generated drafts separate from the final dataset schema.

Drafts contain:

- `text`
- `intent`
- `language`
- `slots`
- `split`
- optional `comparison_type`

**Rationale:** Drafts do not yet have final IDs, normalized text, or
character offsets. A separate schema prevents draft records from being
mistaken for approved records.

**Status:** Implemented.

## Slot Offsets

**Decision:** Store slot offsets against `normalized_text`, using an
exclusive end offset.

**Rationale:** The final schema validator verifies that:

- `start < end`;
- `end` does not exceed normalized text length;
- the sliced normalized text equals the slot value.

**Status:** Implemented.

## Text Normalization

**Decision:** Normalize text by:

1. Removing Unicode diacritics.
2. Removing tatweel.
3. Normalizing alef variants to `ا`.
4. Collapsing whitespace and trimming.

**Rationale:** These operations are implemented in `normalization.py`.

**Status:** Implemented.

## Human Review

**Decision:** Generated drafts must be reviewed before promotion.

**Rationale:** The generation runner requires human review, and the review
sampling module records intent, slot, language, naturalness, and boundary
checks.

**Status:** Human review and protected-test publishing workflows are
implemented. The protected test set has not yet been curated.

## Train, Validation, and Test Targets

**Decision:** Target 2,016 records:

- 1,404 train
- 300 validation
- 312 test
- 168 per intent

**Rationale:** These totals are present in `config.py` and the annotation
guidelines.

**Status:** Agreed and configured; the protected test set is not populated.

## Protected Test-Set Policy

**Decision:** The protected human benchmark, if curated, remains independently
authored, human-reviewed, and isolated from training and generation. It is not
replaced or overwritten by synthetic data.

**Rationale:** The configuration says test targets are independently
curated and the generation runner rejects `test` as a generation split.
The manager also rejects draft records marked `test`.

**Status:** Generation guards and manual protected-test curation are
implemented. Candidates and reviews remain empty.

## Day 6 Synthetic Evaluation

**Decision:** Use a separate 312-record locally AI-generated synthetic
evaluation set for Day 6 instead of requiring 312 manually authored examples.
It follows the configured intent, language, and comparison quotas and is
never published automatically as the protected human benchmark.

**Limitations:** Synthetic examples and model-based reviews are not human
authorship, human approval, or an independent benchmark. Exact leakage checks
cover approved train/validation records only; drafts and the protected test
are not accessed. Model provenance, deterministic checks, disagreements,
review failures, and output hashes are recorded separately.

## Test-Curation Foundation

**Decision:** Create separate candidate and review records before approval.

The current foundation defines:

- `TestCandidate`
- `TestReview`
- review statuses: pending, approved, rejected, needs_revision

**Rationale:** Candidate and review decisions must remain separate.

**Status:** Schemas, manual entry and independent-review commands are
implemented. Candidate and review files are currently empty. Exact leakage
checks cover approved train/validation records, not the excluded drafts.

## BERT and LLM Comparison

**Decision:** Compare a fine-tuned Arabic BERT/AraBERT model with a local
Ollama LLM zero-shot/few-shot JSON baseline using the same protected test
set.

**Rationale:** The project brief requires both tracks to be evaluated
against the same independently held-out test set. The LLM baseline must
produce JSON validated by Pydantic.

**Status:** Planned.

## Evaluation Metrics

**Decision:** Evaluation must report:

- Intent Accuracy.
- Intent Macro-F1.
- Slot F1 calculated on normalized `(type, value)` pairs.
- Full-message Accuracy.
- Out-of-scope Recall.
- Latency p50 and p95.
- Error analysis of approximately 20 mistakes per track.

**Rationale:** These metrics are specified by the internship project
brief.

**Status:** Planned.

## NLU Extraction versus Entity Resolution

**Decision:** Keep NLU extraction separate from later entity resolution.

**Rationale:** The annotation guidelines explicitly state that relationships
between jobs and majors belong to a separate Entity Resolution layer.
The annotation task must preserve explicitly mentioned values and avoid
inferring missing entities.

**Status:** Agreed and documented.
