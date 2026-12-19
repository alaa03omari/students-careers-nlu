# Students & Careers NLU — Career Compass

## Overview

Students & Careers NLU — Career Compass is an experimental research and demo
system for understanding Arabic and English student and career questions.
The project is being developed in the context of the Shabab.ai Arabic NLU
team internship project brief.

The repository includes dataset validation and review workflows, separate
AraBERT intent and slot training, and a local Ollama intent baseline. A
three-epoch experimental AraBERT run and a validation comparison have
completed. Their results use weak labels, not human-verified benchmark
labels; independent evaluation remains incomplete.

Main features include 12-intent classification, eight entity slot types,
human-review and dataset-isolation workflows, a token-slot model and opt-in
character-slot model, a local Qwen 3.5 baseline, and a FastAPI/React demo.

## Problem Statement and Motivation

Students and job seekers ask questions about:

- admission averages;
- salaries;
- university information;
- tuition and scholarships;
- job requirements;
- career paths;
- university locations;
- major courses;
- job opportunities;
- comparisons between majors, jobs, or industries.

These requests can be written in Jordanian Arabic, Modern Standard Arabic,
code-switching, Arabizi, or English. A reliable NLU system must identify
the user's intent and extract explicit entities without treating a
generated draft as approved data.

## Project Objectives

The project aims to:

1. Define a consistent Arabic NLU taxonomy.
2. Create a normalized, validated dataset schema.
3. Separate approved records from generated drafts.
4. Preserve human review as a required quality gate.
5. Protect train, validation, and test splits from leakage.
6. Compare a BERT-style classifier with an LLM-based approach.
7. Report reproducible evaluation results.

The data/schema, validation, draft-generation, and review foundations
are implemented. AraBERT training supports both an approved-only gate and a
separate, explicit experimental weak-label mode.

## Current Project Status

The current repository state is:

- 12 intents are defined.
- 8 slot types are defined.
- 5 language categories are supported.
- The approved dataset contains 60 records.
- The generated draft file contains 1,644 records.
- The approved dataset contains only train-split `compare_paths` records.
- The draft file contains train and validation records only.
- An independent human-verified test benchmark is not yet available.
- Manual test curation, independent review, and protected publishing exist.
- Protected test material and the synthetic holdout are not published.
- One-epoch smoke and three-epoch experimental AraBERT runs trained separate
  intent and slot models. No approved-only model has been trained.
- The trained intent model has been compared with local `qwen3.5:4b` on
  251 weak-label validation records. The synthetic holdout was not accessed.
- An experimental inference API and Arabic-first React interface are available.
- A separate experimental character-aware slot head is available locally;
  its best exact-character-entity validation F1 was **0.3724** on weak labels.
  A protected human-verified benchmark and full held-out evaluation are not implemented.

The 1,644 generated drafts do not satisfy the requirement for 1,500–3,000
human-checked labeled messages. Every label in a draft must be reviewed
before that record can be considered approved and training-ready.

Generated drafts are **not** approved or training-ready. They require human
review and validation before promotion.

## Architecture

The current code implements the following pieces:

```text
Approved records -> schema validation -> approved-only training gate
Generated drafts -> validation and review -> versioned weak-label candidate
                                             |
                            explicit experimental training
                                /                 \
                      AraBERT intent     token BIO or optional character BIO slots
                            |
                 validation comparison with local Qwen

Manual protected-test curation -> independent review -> explicit publishing
```

The canonical approved-only gate is unchanged by experimental training.
The character head maps frozen AraBERT token representations to Unicode
characters and predicts 17 BIO labels; it is an explicit opt-in slot backend.
The historical Qwen comparison evaluates intent only. The experimental API
serves both AraBERT checkpoints and offers live Qwen intent-and-slot
comparison in Career Compass. Protected-test evaluation remains future work.

## Intent Taxonomy

The current 12-intent taxonomy is:

| Intent | Purpose |
| --- | --- |
| `compare_paths` | Compare two explicit majors, jobs, or industries |
| `ask_admission_score` | Ask about admission averages or eligibility |
| `ask_salary` | Ask about salary or compensation |
| `ask_university_info` | Ask for general university information |
| `ask_tuition_fees` | Ask about tuition or study costs |
| `ask_scholarship` | Ask about scholarships or financial aid |
| `ask_job_requirements` | Ask about job qualifications or requirements |
| `ask_career_path` | Ask about steps toward a career |
| `ask_university_location` | Ask where a university is located |
| `ask_major_courses` | Ask about courses or study plans |
| `ask_job_opportunities` | Ask about employment opportunities |
| `out_of_scope` | Ask about an unrelated topic |

## Slot Schema

The supported slot types are:

| Slot | Meaning |
| --- | --- |
| `major` | Academic major or field of study |
| `university` | University or educational institution |
| `city` | City |
| `job_title` | Profession or occupational role |
| `degree_level` | Degree level |
| `admission_year` | Admission year |
| `country` | Country |
| `industry` | Economic or business sector |

Slot extraction is limited to explicitly mentioned values. The project does
not infer a missing entity type from another entity type.

## Supported Arabic Language Varieties

The supported language categories are:

- `jordanian_arabic`
- `formal_arabic`
- `code_switching`
- `arabizi`
- `english`

`code_switching` requires meaningful Arabic and English content in the same
message. `arabizi` uses Latin characters and Arabic transliteration markers.
The current quality validators check these patterns for generated drafts.

## Dataset Schema and Normalization

The approved dataset schema is:

```text
id
text
normalized_text
language
intent
slots
split
```

Each slot contains:

```text
name
value
start
end
```

The final schema rejects extra fields. `normalized_text` must equal
`normalize_text(text)`. Slot offsets are character offsets in normalized
text, and the end offset is exclusive.

The normalization policy:

1. Remove Unicode diacritics.
2. Remove Arabic tatweel.
3. Normalize alef variants to `ا`.
4. Collapse whitespace and trim the text.

The current draft schema is intentionally different:

```text
text
intent
language
slots
split
comparison_type
```

Drafts do not contain final dataset IDs, normalized text, or character
offsets. `comparison_type` is derived from the annotated entity pattern
for `compare_paths`.

## Data Quality and Human Review

The repository currently implements:

- Pydantic schema validation.
- Exact slot-substring checks.
- Exact duplicate-message checks.
- Draft-versus-approved duplicate checks.
- Train/validation leakage checks.
- Language-quality checks.
- Direct-comparison checks for `compare_paths`.
- Comparison-type slot-pattern checks.
- Stratified draft-review sampling.

Human review is required. The existing generation runner enforces
`REQUIRE_HUMAN_REVIEW`. Generated drafts must be reviewed for intent,
slots, language, naturalness, and entity boundaries before promotion.

The current review sample is a review artifact, not an approved dataset.

### Risk-based draft review

The offline review planner audits only the existing train/validation
drafts against approved train/validation data. It uses the existing
30-record automated benchmark only after checking its source and line
hashes; it makes no model calls. Deterministic errors, benchmark
disagreements and previous human decisions needing attention are
prioritized. An unflagged draft is **not** an automated or human approval:
most drafts have not been assessed by the automated reviewer.

The planner queues every draft in batches of 100. The first batch covers
all 12 intents, five languages, six comparison types and both splits.
Each batch includes up to 20 reproducibly sampled unflagged records when
available; the remaining positions prioritize flagged records. Existing
human reviews are linked only when the full historical draft uniquely
matches a current draft, never by stale line number. Unmatched review IDs
are recorded for manual reconciliation. Historical decisions are not
transferred as approvals.

To create a separate plan, choose a new directory name:

```powershell
python -m src.data.review.risk_review --output-name risk_based_new --seed 42
```

The human-review CLI below is configured for the existing
`risk_based_20261219` plan, not an arbitrarily named new plan. The planner
refuses to overwrite an existing output directory. The directory
contains a provenance and coverage `manifest.json`, an immutable-by-policy
`plan.jsonl` with automated findings, and a pending `human_reviews.jsonl`
template. The CLI below stores decisions in a separate audit ledger; it
does not edit the template. If that template already contains human input,
the CLI stops rather than silently ignoring it. Reconcile linked historical
reviews before duplicating work. Review files contain dataset text and
should be handled accordingly.

### Human review and promotion

List a batch and inspect each item, including its risk signals and prior
review references:

```powershell
python -m src.data.review.human_review list --batch 1
python -m src.data.review.human_review show --review-id draft_line_40
```

After personally checking intent, slots, entity boundaries, language and
naturalness, a reviewer records a decision. `--confirm` is an explicit
attestation of all five checks on the final annotation; machine
recommendations are not approval. Reviewer identity is self-reported, not
authenticated.

```powershell
python -m src.data.review.human_review decide --review-id draft_line_40 --reviewer "Reviewer Name" --status approved --confirm
python -m src.data.review.human_review decide --review-id draft_line_40 --reviewer "Reviewer Name" --status needs_revision --reason "Explain the issue"
python -m src.data.review.human_review decide --review-id draft_line_40 --reviewer "Reviewer Name" --status rejected --reason "Explain the issue"
```

For an approval with corrections, supply `--corrections` pointing to a
UTF-8 JSON object with any of `intent`, `language`, `slots`, and
`comparison_type`. For example:

```json
{"intent":"ask_job_opportunities","slots":[{"name":"job_title","value":"nurse"}]}
```

The original text and split cannot be changed through corrections. For
ambiguous repeated slot values, specify `start` and `end` for every slot,
using offsets in normalized text. For `compare_paths`, correct
`comparison_type` alongside the slots; when changing away from that intent,
set it to `null`. Schema, quality heuristics, normalization, offsets, and
non-overlapping spans must pass before approval. A rejected or revision
decision can record an invalid annotation, but its validation failure is
preserved and it cannot be promoted. Invalid corrections are never silently
approved.

Decisions are append-only through the CLI; the latest decision controls
promotion. The separate `data/review/human_review_ledger.sqlite3` retains
reviewer, UTC timestamp, original and corrected annotations, checks,
validation and promotion records. The ledger contains a pre-promotion
dataset snapshot and must be protected and backed up with the dataset.
Previously approved dataset records predate this ledger and have no
per-record reviewer evidence in their schema.

Only when ready, explicitly promote the latest approved, unpromoted
decisions in a batch:

```powershell
python -m src.data.review.human_review promote --batch 1
```

Promotion revalidates approvals and rejects duplicate IDs, duplicate
normalized messages and train/validation leakage. A durable prepared
transaction is recorded before the dataset is atomically replaced.
Reviewers should not edit the dataset or ledger outside this CLI during
promotion. If interrupted, run:

```powershell
python -m src.data.review.human_review recover
```

Recovery checks the before/after hashes and completes the transaction
without duplicating records; a conflicting external change is left untouched
for manual investigation. No pending, rejected, revision, or automated
recommendation is promoted.

To investigate the historical review IDs that could not be linked by
full-record identity, run:

```powershell
python -m src.data.review.reconcile_history --output-name historical_reconciliation_new.json
```

The separate report records input hashes, current-draft candidates, field
differences and evidence from train/validation draft snapshots. Stable
record IDs and exact text can identify candidates, but only a unique
full-record match establishes identity; duplicate candidates are
ambiguous. The report never transfers decisions and refuses to overwrite
an existing file. Missing current text does not establish why a record
disappeared.

## Train, Validation, and Test Separation

The configured target is:

- 2,016 total records.
- 1,404 train records.
- 300 validation records.
- 312 protected test records.
- 168 records per intent.

The canonical approved data and generated drafts contain:

- 60 approved train records.
- 1,644 generated drafts.
- 1,344 draft train records.
- 300 draft validation records.
- 0 protected test records.

The test set is independently curated by policy. The current generation
runner rejects `test` as a generation split. The current manager rejects
draft records marked `test`.

The protected test file and manifest do not yet exist. Manual curation,
independent review, validation, and non-overwriting publication are available.

## Experimental weak-label candidate

The separate versioned candidate was built from existing approved records and
generated drafts. Its manifest records the following splits:

| Split | Records | Use |
|---|---:|---|
| Train | 1,272 | Experimental training |
| Validation | 251 | Experimental checkpoint selection and comparison |
| Synthetic holdout | 169 | Reserved; not used in training or comparison |

The train split contains 1,212 AI-generated records and 60 legacy-approved
records of unknown original authorship. Eight AI-generated train records have
recorded approvals, one with a placeholder reviewer identity; therefore
AI-generated and approval counts overlap. All 251 validation labels are
unreviewed AI-generated weak labels. The candidate and its synthetic holdout
are **not** a human-verified independent benchmark.

The earlier separate 312-record synthetic-generation effort was stopped
after unsuccessful runs; no completed set from that effort is claimed.
Its code and failed checkpoints are retained as historical artifacts, not
as the current evaluation dataset. Do not start new generation runs without
an explicit decision and cost review.

## Manual protected-test curation

Only independently human-authored messages may be entered: do not use
training drafts or LLM-generated text. Use actual, distinct author and
reviewer identities. `AUTHOR_NAME` and `REVIEWER_NAME` below are placeholders,
not identities; replace them before running the commands.

```powershell
python -m src.data.test_curation.manual add --id test-001 --intent ask_salary --language jordanian_arabic --author "AUTHOR_NAME" --source "independently human-authored" --attest-human-authored
python -m src.data.test_curation.manual show --id test-001
python -m src.data.test_curation.manual review --id test-001 --reviewer "REVIEWER_NAME" --status approved --attest-independent
```

The author enters the message interactively, then each slot name and its exact
text, and presses Enter at an empty slot-name prompt to finish. For
`compare_paths`, also supply `--comparison-type` with one of `major_major`,
`job_job`, `major_job`, `industry_industry`, `industry_job`, or
`industry_major`. A slot's normalized value must occur unambiguously in the
normalized message; offsets are calculated and validated automatically.
The independent reviewer checks the intent, language, every slot and boundary,
and naturalness before attesting. For rejection or correction, use
`--status rejected --notes "reason"` or `--status needs_revision --notes
"reason"`; author a corrected candidate with a new ID and review it separately.
Candidates and reviews are append-only and linked by a content hash.
Use one operator at a time; if a process is interrupted and leaves
`data/test/.curation.lock`, confirm no curation process is running before
manually removing that specific lock.

### Author batch 01 interactively

```powershell
.\.venv\Scripts\python.exe -m src.data.test_curation.manual author-batch
```

The command walks through `data/test/batch-01.jsonl` and asks a human for each
message, author, timezone-aware creation timestamp, source, and slots. It does
not suggest text. Type `yes` to attest that each message was written by a
human without AI or drafts. Enter `:quit` at any prompt or press Ctrl+C to stop;
run the same command to resume.

Valid entries are saved immediately and atomically in the separate
`data/test/batch-01-authored.jsonl` file; the template is not changed. The
progress file contains only completed, unreviewed entries. After all 20 are
complete, have a different person review the batch independently before any
import. This command does not import, approve, or publish records.

### Bulk import

Save manually authored examples as UTF-8 JSONL, one object per line. Replace
all placeholders with the actual text and identities; the reviewer must have
independently reviewed that exact text and annotation:

```jsonl
{"candidate":{"candidate_id":"test-001","target_intent":"ask_salary","target_language":"jordanian_arabic","target_comparison_type":null,"text":"<HUMAN_AUTHORED_TEXT>","slots":[],"author":"<AUTHOR>","created_at":"2026-12-19T12:00:00+03:00","source":"independently human-authored","human_authored":true},"review":{"review_id":"review-001","reviewer":"<REVIEWER>","reviewed_at":"2026-12-19T12:30:00+03:00","status":"approved","independent_review":true,"reviewer_notes":""}}
```

`slots` contains objects such as `{"name":"major","value":"<EXACT_TEXT>"}`;
slot values must appear unambiguously in the message. Set
`target_comparison_type` for `compare_paths`. Timestamps require a timezone.
Omit `review` or set it to `null` for a candidate not yet reviewed; use the
manual `show` and `review` commands later. A review's status may be `approved`,
`rejected`, or `needs_revision`; the latter two require `reviewer_notes`.
Candidate and review IDs must be unique. The importer computes the candidate
hash and binds any review to it; if provided, `candidate_sha256` and a review's
`candidate_id` must match. Attestations are provided by people and cannot
automatically prove authorship or independence.

```powershell
python -m src.data.test_curation.manual import --file .\data\test\batch.jsonl
```

The whole batch is validated before an atomic import, without changing text,
existing review decisions, or the protected test. Imported batches are stored
as private `.test-bulk-*.json` files in `data/test/`, and are read by the
existing review and curation commands along with the original JSONL files.
Keep those batch files with the original files; removing them removes their
records from curation.

For each of the 11 non-comparison intents, author 10 Jordanian Arabic,
5 formal Arabic, 5 code-switching, 3 Arabizi and 3 English records.
For `compare_paths`, the exact language quotas are:

| Comparison | Jordanian | Formal | Code-switching | Arabizi | English |
|---|---:|---:|---:|---:|---:|
| major_major | 1 | 0 | 0 | 0 | 0 |
| job_job | 2 | 1 | 1 | 0 | 1 |
| major_job | 2 | 1 | 1 | 0 | 1 |
| industry_industry | 2 | 0 | 1 | 1 | 1 |
| industry_job | 1 | 0 | 1 | 2 | 1 |
| industry_major | 1 | 0 | 2 | 2 | 0 |

Once 312 candidates have independent approvals, validate, publish, and verify:

```powershell
python -m src.data.test_curation.workflow
python -m src.data.test_curation.workflow --publish
python -m src.data.test_curation.workflow --verify
```

Validation alone writes nothing and exits unsuccessfully until the exact quota
and other checks pass. Publishing is explicit, never overwrites existing output,
and commits the manifest last. If interrupted after the protected file is
created but before the manifest exists, preserve the file; publication refuses
to retry until the orphan is investigated and explicitly resolved. The manifest
includes the output SHA-256, which `--verify` checks.

The workflow checks exact normalized duplicates and leakage against the
approved train/validation dataset, **not the excluded train/validation drafts**;
the manifest records that limitation. A PASS therefore does not establish
independence from those drafts or detect near-duplicates. Resolve that limitation
before claiming complete cross-split isolation. Git ignores `data/test/`, but
do not force-add it or use its contents in training or prompts.

## Technology Stack

The current repository uses:

- Python
- Pydantic 2
- Requests
- PyTorch and Transformers for AraBERT
- FastAPI and Uvicorn for experimental inference
- React, TypeScript, and Vite for the Arabic-first interface
- Ollama for local generation, review, and intent comparison
- JSONL data files
- SQLite for the human-review ledger
- Git

Base dependencies are in `requirements.txt`; optional model-training
dependencies are in `requirements-training.txt`.

## Repository Structure

```text
src/data/          schemas, normalization, generation, review and test curation
src/models/        approved-only and experimental AraBERT training
src/api/           experimental AraBERT inference API
src/evaluation/    intent and slot metrics; Ollama comparison
frontend/          Career Compass React interface and frontend tests
tests/             validation, isolation, review and training tests
data/processed/    annotation guidelines; private candidate is local-only
models/            model asset instructions; checkpoints are local-only
reports/           research summaries; raw generated artifacts are local-only
docs/              architecture and project documentation
README.md          project overview and usage
DECISIONS.md       historical project decisions
requirements*.txt dependency manifests
```

The local approved data, drafts, review records, candidate package, protected
test material, model weights, and raw generated reports are not included in
the public repository. Historical report links to those artifacts require a
separately retained local copy. The synthetic holdout is separate from the
protected human-test workflow.

See [model asset instructions](models/README.md) and
[research report notes](reports/README.md). The
[architecture overview](docs/architecture.md) describes the inference and
data boundaries.

## Installation and Setup

From the repository root, create a Python virtual environment:

```bash
python -m venv .venv
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS or Linux:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For training and comparison, install the additional dependencies:

```powershell
python -m pip install -r requirements-training.txt
```

The completed run used Python 3.14.5, PyTorch 2.9.1+cu128, Transformers
4.57.6, and CUDA 12.8. The project has not declared a tested Python support
range. A GPU run requires a compatible CUDA-enabled PyTorch environment and
NVIDIA driver.
Check the selected environment without training:

```powershell
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

### Experimental inference API (Git Bash on Windows)

This backend uses weak-label models. Its predictions are **experimental,
not human-verified**, and it is **not production-ready**. It loads the local
checkpoints once per server worker; no dataset or Ollama service is needed
for AraBERT-only requests.
From the repository root in Git Bash:

```bash
python -m venv .venv
source "$(cygpath -u '.venv\Scripts\activate')"
python -m pip install -r requirements-training.txt
export ARABERT_DEVICE=cpu
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Set `ARABERT_DEVICE=cuda` instead only with a compatible CUDA-enabled PyTorch
installation and NVIDIA driver. An unavailable CUDA device causes startup to
fail; there is no silent CPU fallback. The selected checkpoint directories are
`models/arabert/experimental_weak/weak-full-seed42-cuda-01/intent/epoch-003`
and `models/arabert/experimental_weak/weak-full-seed42-cuda-01/slot/epoch-002`.
These Git-ignored artifacts must be present locally; the API does not download
them. Each additional server worker loads its own models.

#### Opt-in experimental character slot head

The default remains the token-level slot checkpoint above. To use the separate
character head with the unchanged intent model, run this from the repository
root in PowerShell with a compatible CUDA-enabled Python environment:

```powershell
$env:ARABERT_DEVICE = 'cuda'
$env:ARABERT_CHARACTER_SLOT_CHECKPOINT = 'models\arabert\experimental_weak\character-weak-seed42-20261219-01\best'
$env:HF_HUB_OFFLINE = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Remove `ARABERT_CHARACTER_SLOT_CHECKPOINT` from the environment to use the default
token-level slot model. An invalid opt-in path or checkpoint fails startup
rather than silently falling back. All character checkpoint files must remain
together; startup validates the metadata, tokenizer, vocabulary and model
state. The checkpoint has no signed integrity manifest, so structural
validation does not authenticate its contents.

The character head is **experimental / weak-label**, not human-verified or a
production benchmark. Its best validation exact character-entity F1 was
**0.3724**, selected on the same weak-label validation set; this is not an
independent gold-standard score. The public response schema is unchanged. Normalized
inputs above 512 Python characters or above 128 physical tokens for either
tokenizer are rejected, never truncated.

In another Git Bash terminal:

```bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text":"software engineering salary"}'
```

The health response is:

```json
{
  "status": "ready",
  "device": "cpu",
  "disclaimer": "Experimental weak-label model; predictions are not human-verified and the backend is not production-ready."
}
```

Example response shape (labels are illustrative, not guaranteed predictions):

```json
{
  "normalized_text": "software engineering salary",
  "intent": "ask_salary",
  "slots": [{"name": "major", "value": "software engineering", "start": 0, "end": 20}],
  "disclaimer": "Experimental weak-label model; predictions are not human-verified and the backend is not production-ready."
}
```

Slot offsets are start-inclusive and end-exclusive Python character offsets
into `normalized_text`, not the original request. AraBERT rejects empty input
and inputs exceeding 128 tokens for either of its tokenizers instead of
truncating them.
Run its mocked tests with `python -m unittest tests.test_api`. To also run
the optional offline CPU smoke test against the local checkpoints:

```bash
ARABERT_LOCAL_SMOKE=1 HF_HUB_OFFLINE=1 python -m unittest tests.test_api
```

For live Qwen or comparison mode, start the local Ollama service with
`qwen3.5:4b` installed. The existing `/health` endpoint indicates AraBERT API
readiness only; it does not check Ollama. `/predict` retains its existing
AraBERT-only contract. `/compare` accepts a model of `arabert`, `qwen`, or
`both`:

```bash
curl -X POST http://127.0.0.1:8000/compare \
  -H "Content-Type: application/json" \
  -d '{"text":"software engineering salary","model":"both"}'
```

The response contains the shared `normalized_text`, the unchanged experimental
disclaimer, and a `results` array. Each entry identifies the model and reports
`status`, `latency_ms`, and either a `prediction` or an `error`. Comparison
runs sequentially on the same normalized text; a model failure does not discard
the other result. Qwen returns intent and slot name/value pairs; Python derives
character offsets only for exact, unique values in the normalized text.
Absent, repeated, ambiguous, or duplicate slot predictions are rejected.
Invalid or truncated output is reported as an error, not as empty slots.
Latency includes preprocessing and service overhead and can include model
loading; it is not a benchmark.

The live Qwen intent-and-slot prompt is different from the historical
intent-only comparison. Its results are experimental and cannot be treated as
equivalent to that benchmark or as a human-verified evaluation. The new
value-alignment prompt also differs from the earlier joint Qwen evaluation
that requested model-generated offsets.

### Career Compass frontend

The Arabic-first frontend calls the experimental API for intent classification
and slot extraction, with AraBERT, Qwen, and side-by-side comparison modes;
it does not generate answers or recommendations. Start the API and, for Qwen
mode, Ollama as described above, then in a second Git Bash terminal:

```bash
cd frontend
npm ci
npm run dev
```

Open the local address printed by Vite (normally `http://127.0.0.1:5173`).
The frontend test runner supports Node.js 20, 22, or 24 and later; Node 22.11
was used locally. Vite proxies
`/api` to `http://127.0.0.1:8000` and removes the prefix, so the browser uses
the same origin. Set `API_PROXY_TARGET` before starting Vite to use a different
backend. The UI displays connection failures and never substitutes mock
predictions.

Run `npm test` and `npm run build` in the frontend directory. The Vite proxy
is development-only: when serving `frontend/dist`, configure the web server
to forward `/api/health`, `/api/predict`, and `/api/compare` to the backend
without the `/api` prefix. Alternatively, set `VITE_API_BASE_URL` at build time to a suitable
API base URL; a cross-origin deployment also requires an appropriate CORS
policy. The backend and its weak-label predictions remain experimental and
are not production-ready.

### Validation and tests

The local approved-data and draft validators require separately retained
datasets, which are not included in a public clone. Focused API and character
tests use synthetic fixtures and do not train a model:

```powershell
python -m unittest discover -s tests -p 'test_api.py' -v
python -m unittest discover -s tests -p 'test_character_*.py' -v
```

Generation, promotion, publishing, training, and comparison commands may write
data or artifacts and should be run only intentionally. The generation manager
can read a protected test file for status if a PASS manifest exists.

## Training and Evaluation

The AraBERT pipeline trains separate intent-classification and token-level
slot models. The default mode selects checkpoints using approved validation
data; the explicit experimental mode uses weakly supervised validation data.
It reports intent accuracy/macro-F1 and exact BIO-entity slot precision,
recall and F1. Macro-F1 includes all 12 intents; invalid `I` transitions
are treated as new entities for scoring.

The canonical `data/raw/dataset.jsonl` is the trusted human-approved
dataset. Its schema has no reviewer identity; the separate human-review
ledger records approvals made through the new promotion CLI. Older
approved records do not have per-record reviewer evidence in that ledger.
Maintainers must ensure that only human-approved records are placed there.
For canonical training, drafts and protected test files are never inputs. The loader
rejects non-train/validation records, duplicate IDs and duplicate normalized
messages, including train/validation duplicates.

The training gate requires at least **1,404 approved train records** and
**300 approved validation records**, with **all 12 intents present in each
split**. The current approved file has 60 train records, all
`compare_paths`, and no validation records. Thus it needs at least 1,344
additional train records and 300 validation records, including the missing
intent coverage. The preflight also reports missing slot types; these are
not part of the agreed hard gate, but missing types cannot be learned or
meaningfully assessed. Passing the gate does not replace human review.

Install the optional training dependencies, then check readiness:

```powershell
python -m pip install -r requirements-training.txt
python -m src.models.train_arabert --check-data
```

Once the gate passes, start a new experiment, for example:

```powershell
python -m src.models.train_arabert --run-name arabert-01 --device auto --seed 42 --epochs 3 --batch-size 8 --learning-rate 0.00002
```

Use `--device cpu` or `--device cuda` to choose hardware explicitly,
`--max-length` to change the token limit, and `--local-files-only` to
require an already cached checkpoint. The first non-cached run downloads
the pinned `aubmindlab/bert-base-arabertv02` checkpoint (approximately
543 MB); no dataset is sent to the model provider. A new experiment
directory is required. Model checkpoints are stored under
`models/arabert/<run-name>/`, and logs and experiment metadata under
`reports/arabert/<run-name>/`. The best intent and slot checkpoints
are recorded separately in the metadata.
Each epoch retains model and optimizer checkpoints for both tasks, so
allow several gigabytes of free disk space. CUDA requires a compatible
PyTorch build and GPU; an explicit unavailable `cuda` request fails.
The appropriate CUDA-enabled PyTorch build and driver depend on the target
machine; the review workflow does not change the GPU stack.

### Experimental weak-label training

The separate, opt-in `--experimental-weak-labels` mode uses only the
versioned weak-label candidate's `train.jsonl` and `validation.jsonl`.
It verifies their hashes and record-level provenance against the manifest
and never opens `test.jsonl`. It does not change the approved-only gate.
Most records are unreviewed AI-generated examples; counts of AI origin
and recorded approval overlap. Legacy-approved records have unknown original
authorship, and one recorded approval has a placeholder reviewer identity.
Validation metrics are **experimental results on weakly supervised labels**,
not independent human-grounded benchmark scores.

Check the source without training:

```powershell
python -m src.models.train_arabert --experimental-weak-labels --check-data
```

The explicit exclusion option is necessary for annotated slots whose
boundaries cannot be represented by the AraBERT tokenizer. Those records
still train or validate the intent model, but are excluded from the slot
model and listed individually in metadata; other alignment errors remain
fatal. In the completed run, 107 train and 20 validation records were
excluded from the slot task: intent training used 1,272/251 records and
slot training used 1,165/231. Experimental outputs are isolated in
`models/arabert/experimental_weak/<run-name>/` and
`reports/arabert/experimental_weak/<run-name>/`. Every metrics log is
labeled experimental. Each run requires a new name and never overwrites
existing outputs.

The completed three-epoch run used seed 42, batch size 8, learning rate
`2e-5`, weight decay `0.01`, and maximum length 128. It used the cached
`aubmindlab/bert-base-arabertv02` revision
`016fb9d6768f522a59c6e0d2d5d5d43a4e1bff60`; its selected intent checkpoint
is epoch 3 and selected slot checkpoint is epoch 2. A new run can be started
only when explicitly intended, using a new run name and a CUDA-enabled
environment:

```powershell
python -m src.models.train_arabert --experimental-weak-labels --exclude-unalignable-slots --run-name weak-full-new --device cuda --seed 42 --epochs 3 --batch-size 8 --learning-rate 0.00002 --local-files-only
```

Use `--device cpu` if appropriate. This command trains both models and writes
new checkpoints; it does not resume the completed run. The full recorded
model directory occupies approximately 9.73 GB.

Both models tokenize the project's `normalized_text` with the fast
tokenizer. Every subword receives a BIO label from the annotated character
offsets; special and padding tokens are ignored. Overlapping slots,
unrepresentable boundaries, and examples over the maximum length are
rejected instead of silently truncated, except for the explicit experimental
slot-only exclusions described above. The v0.2 checkpoint does not use
Farasa segmentation. Unlike the model card's recommended AraBERT
preprocessor, this pipeline uses only project normalization to preserve
the approved character offsets; this may affect model quality.

Deterministic PyTorch algorithms and seeded data shuffling are enabled.
Exact reproducibility across hardware and library versions is not
guaranteed; the report records versions and configuration. Checkpoints
include optimizer and random state, but automatic resume is not yet
implemented. No approved-only trained checkpoints or full protected-test
evaluation exist yet.

## Experimental results: AraBERT vs Qwen

The completed intent comparison used the same ordered 251 validation
records for the selected AraBERT intent model and zero-shot local
`qwen3.5:4b`. All labels are unreviewed AI-generated weak labels, **not
human-verified gold**. These are experimental validation results, not
independent benchmark scores.

| Metric | AraBERT | Qwen |
|---|---:|---:|
| Intent accuracy | 0.7091633466135459 | 0.6812749003984063 |
| Intent macro-F1 | 0.6976719109279395 | 0.6718713339153424 |
| Latency p50 (ms) | 8.392699994146824 | 2520.6787000061013 |
| Latency p95 (ms) | 9.930500003974885 | 2571.123000001535 |
| Failure count | 0 | 0 |
| Failure rate | 0.0 | 0.0 |

| Intent F1 | Validation support | AraBERT | Qwen |
|---|---:|---:|---:|
| `compare_paths` | 18 | 0.7096774193548387 | 0.5625 |
| `ask_admission_score` | 21 | 0.782608695652174 | 0.8444444444444444 |
| `ask_salary` | 22 | 0.8333333333333334 | 0.8695652173913043 |
| `ask_university_info` | 21 | 0.26666666666666666 | 0.22857142857142856 |
| `ask_tuition_fees` | 22 | 0.8837209302325582 | 0.8108108108108109 |
| `ask_scholarship` | 21 | 0.8648648648648649 | 0.8108108108108109 |
| `ask_job_requirements` | 21 | 0.6956521739130435 | 0.72 |
| `ask_career_path` | 21 | 0.47368421052631576 | 0.42857142857142855 |
| `ask_university_location` | 21 | 0.6666666666666666 | 0.5365853658536586 |
| `ask_major_courses` | 21 | 0.7894736842105263 | 0.782608695652174 |
| `ask_job_opportunities` | 21 | 0.72 | 0.7804878048780488 |
| `out_of_scope` | 21 | 0.6857142857142857 | 0.6875 |

The separately trained AraBERT slot model achieved experimental exact
BIO-entity precision **0.47104247104247104**, recall
**0.6421052631578947**, and F1 **0.5434298440979956** on its 231
representable weak-label validation records. Qwen slot extraction was
not evaluated in this comparison.

Latency is single-record wall-clock inference including preprocessing; the
warm-up is excluded and failures are included. Ollama includes local service
overhead and may use different device offloading, so the timings are not an
architecture-only speed comparison. Total recorded comparison runtime was
665.0705441 seconds.

AraBERT checkpoint selection used these same validation records, and Qwen
was configured as the draft generator. These introduce model-selection and
potential source-model bias. No statistical significance or generalization
to real users is claimed. Neither the synthetic holdout nor a protected
human test set was used in this comparison.

### Reproducing the experimental comparison

The local [scientific comparison report](reports/intent_comparison/weak-full-seed42-qwen-01/COMPARISON_REPORT.md)
and [training metadata](reports/arabert/experimental_weak/weak-full-seed42-cuda-01/metadata.json)
record configuration and results; these Git-ignored artifacts may be absent
from a clone. Preserve the candidate manifest, provenance, train and
validation files; training metadata; selected intent checkpoint and tokenizer;
evaluation code; and the local Ollama model. The recorded validation SHA-256
is `49980829eb9605b2d96e7b9c212a94a07521b4a07a78bd6e3e9c221a1fb13288`.
The recorded Qwen model digest is
`d8b0f5e9760cd1682034f292d7ef72ec46f432149be0df7574bf2d6e92e38c04`.

The comparison uses Ollama 0.40.21 with temperature 0, seed 42, thinking
disabled, and a 64-token output limit. The current runner fixes the recorded
candidate and full-run name and checks an absolute checkpoint path stored in
metadata; moving the repository can prevent a repeat without addressing that
portability constraint. Seeds and recorded versions do not guarantee
identical results or timings across hardware.

With the required local artifacts present, check inputs without inference:

```powershell
python -m src.evaluation.compare_intents --check-inputs
```

Only when a new benchmark is intended, start Ollama with `qwen3.5:4b`
available and run the following in a CUDA-enabled environment. It performs
251 local Qwen requests plus a warm-up, runs AraBERT inference, and writes a
new report directory; choose a name that does not already exist:

```powershell
python -m src.evaluation.compare_intents --run-name weak-intent-comparison-new --device cuda
```

Reports contain per-record predictions, failures, latency, hashes, and the
checkpoint's label mappings. Failed predictions count as incorrect. The
runner does not open the synthetic holdout.

### Experimental few-shot intent evaluation

The separate few-shot runner uses eight fixed, normalized demonstrations from
the candidate's **training split only**. They cover eight intents in
Jordanian Arabic, formal Arabic, and English; the prompt still lists all 12
allowed intents. Most demonstrations have unreviewed AI-generated labels,
so they are not human-verified gold. The runner verifies the selected IDs,
labels, current and original training splits, dataset hashes, and absence of
exact normalized validation overlap. It uses the same ordered weak-label
validation records and intent scoring as the zero-shot comparison; it does
not evaluate slots.

Check the demonstration IDs, texts, labels, and input hashes without calling
Ollama:

```powershell
python -m src.evaluation.compare_fewshot_intents --check-inputs
```

Only after explicitly planning a new local evaluation, the following performs
251 Qwen requests plus one warm-up and writes a new report directory. Actual
runtime depends on the local model and hardware; the longer prompt may cost
more time than zero-shot inference. The standalone runner has not completed
a full run; the unified evaluation below includes few-shot intent results.

```powershell
python -m src.evaluation.compare_fewshot_intents --run-name fewshot-new
```

The new report and each prediction are labeled `qwen_few_shot`; reports
record per-example latency, aggregate accuracy and macro-F1, and separate
malformed-response and API-failure counts. Failed predictions count as
incorrect. These results remain experimental weak-label validation results,
not an independent test or a comparison of slot extraction.

### Unified experimental evaluation

The unified runner compares AraBERT and zero-shot Qwen on intent and slots,
and few-shot Qwen on intent only, using the same ordered 251 weak-label
validation records. It uses the project normalization and scores slot
multisets as exact, case-sensitive `(type, normalized value)` pairs. Duplicate
pairs count separately. Failed predictions remain in the denominator and
contribute missed gold slots; few-shot slot F1 and full-message accuracy are
`null` with an unsupported reason.

Preflight checks dataset provenance, both selected checkpoint identities, and
few-shot training demonstrations without inference or an Ollama connection:

```powershell
python -m src.evaluation.unified --check-inputs
```

Only when an evaluation has been explicitly approved, run:

```powershell
python -m src.evaluation.unified --run-name unified-new --device cpu
```

The run requires the local `qwen3.5:4b` model and makes 502 evaluation
requests plus two warm-ups. It also runs AraBERT on all records plus a
warm-up. Runtime depends on hardware; one full unified evaluation has been
completed. Reports are written to a new `reports/unified_evaluation/<run-name>/`
directory and include experimental scope, input and checkpoint hashes,
model and prompt configuration, per-record predictions, errors, and latency.
Existing reports are not overwritten.

New Qwen failure diagnostics include a bounded category without raw responses or
exception text. Offset failures also include a reason, allowed slot type,
integer bounds when available, and normalized-text length. Error-analysis slot
summaries contain types and counts, not slot values. Per-record prediction
artifacts still contain gold and predicted slot
values and should be handled as dataset content. Earlier reports are unchanged.
Few-shot failures without enough structured detail use `unknown_error`.

Results are not an independent human benchmark. Checkpoint selection used
this validation set and Qwen was used to generate drafts. The few-shot
intent-only latency is not directly comparable to joint intent-and-slot
latency; the different Qwen prompts also prevent a controlled comparison of
few-shot versus zero-shot prompting. The synthetic holdout is not read.

## Evaluation Metrics

The project brief requires the following evaluation contract:

- Intent Accuracy.
- Intent Macro-F1.
- Slot F1 calculated on normalized `(type, value)` pairs.
- Full-message Accuracy.
- Out-of-scope Recall.
- Latency p50 and p95.
- Error analysis of approximately 20 mistakes per track.

Experimental validation intent and BIO-entity slot metrics are implemented.
The completed Ollama comparison covers intent only. The unified runner
implements pair-based slot scoring, full-message accuracy, out-of-scope
recall, and structured error data and has been run experimentally. Human error
analysis and independent protected-test evaluation remain future work.

## Roadmap

1. Decide and document the independent, human-verified evaluation policy.
2. Resolve the protected-test leakage-check limitation before publishing.
3. Expand human-checked training and validation data for the approved-only
   gate, without relabeling machine checks as approvals.
4. Complete the remaining slot and end-to-end evaluation metrics.
5. Improve environment and checkpoint portability and artifact retention.
6. Improve the experimental application after independent evaluation.

## Limitations and Current Status

Current limitations:

- The approved dataset is small.
- Generated drafts are not approved data.
- The protected human test set is not populated or published.
- Experimental training and comparison use weak labels, not independent gold.
- The comparison is affected by checkpoint-selection and source-model bias.
- Protected-test leakage against excluded drafts has not been checked.

The repository has experimental trained models, an inference API, and a
frontend, but is not an independently validated benchmark or production
service.

## Acknowledgment

This project is developed in the context of the Shabab.ai Arabic NLU team
internship project brief. The repository records the current implementation
and planned work without claiming that the full brief has been completed.
