# Release verification · 28 December 2026

The original assignment file was unavailable. This review follows the existing submission checklist and its 2–4 page report limit. The local technical demo works. The requirement to verify all labels with human reviewers and the independent benchmark of at least 300 messages remain unmet. The 303 protected candidates are an inventory count only. No protected test records were opened.

## Workstation and checks

Windows with Python 3.14.5, Unicode 16.0.0, torch 2.9.1+cpu, Node 22.11.0, npm 11.12.0. The existing environment passed `python -m pip check`. No clean dependency installation, GPU validation or new training was performed. The prepared CPU backend runs on loopback. `ollama list` showed qwen3.5:4b, local ID prefix d8b0f5e9760c. Tools used to capture screenshots and produce the report were isolated outside the application environment.

Use [the two startup commands](../../README.md#run-the-demo). These are the checks run in the prepared checkout, with the project interpreter and the offline environment from the README.

| Command | Result |
|---|---|
| `python -B -m tests.run_offline` | 758 tests, 748 passed, 10 skipped, 0 failures. The initial sandboxed worker stalled at a TestClient case. The same guarded suite completed outside the socket restriction. |
| `npm.cmd --prefix frontend test` | 26 passed across five files, no failures or skips |
| `npm.cmd --prefix frontend run build -- --outDir dist/release --emptyOutDir false` | TypeScript and Vite production build passed |
| `python -B -m src.evaluation.submission --check` | Both local replay files matched, including 494 archived disagreements and 20 selected error examples per track |
| `python -B -m src.evaluation.demo_results` | Matched the public snapshot to all three replay tracks and five saved MARBERT runs |
| `python -B -m tests.demo_smoke` | Health, dataset summary, evaluation, 41 valid result envelopes from 38 requests, three 422 input rejections and three Python parser calls |
| `python -B -m src.models.train_arabert --help` | CLI and options verified without starting training |

Four offline skips require protected records. The remainder cover two optional checkpoint tests, two live Qwen tests, a Windows symlink privilege and CUDA. The API, UI and smoke checks also exercised the baseline without requiring CUDA. Existing tests use temporary synthetic fixtures for review decisions.

The optional rerun set `ARABERT_LOCAL_SMOKE=1`, `RUN_LOCAL_QWEN=1` and `RUN_QWEN_GROUNDING=1` for the same guarded suite. It ran 758 tests with seven skips. AraBERT passed. One Qwen test had three failed subcases and another raised a validation error. These outcomes are separate from the offline run.

- Two requested majors were missed. An industry span included the generic suffix “sector”. A shared major was assigned to just the first question.
- Qwen repeated an emotion label in a longer mixed message. The direct parser rejected the invalid set. The HTTP layer reports an invalid prediction per model. No guessed replacement was inserted.

## Fresh examples and software checks

[Live inputs](../../tests/demo_smoke.py) cover simple, formal, Jordanian and Egyptian Arabic, English, Arabizi, code-switching, multiple and repeated requests, many entities, comparisons, ambiguous names, invented institutions, misspellings, elongated characters, absent punctuation, greetings, thanks, unrelated questions, single and mixed emotions, empty/blank text, symbols, emoji, combining marks, long input, markup and instruction-like text. These are selected probes with no aggregate semantic accuracy claim.

All 35 filtered MARBERT, one unfiltered, two AraBERT and three Qwen results in this particular run had source-consistent offsets. The long in-budget Arabic request completed. An input of 1,501 emoji and both blank inputs returned 422. The separate mocked tests cover malformed and duplicate JSON, invalid token references, unavailable assets, timeouts and comparison isolation. The three Python calls returned a salary intent for a fresh English question. Server latency includes model loading on the first call.

The browser run used Chrome at 1,250 and 390 pixels wide. It checked highlights, a literal script tag rendered as text, Arabic and English direction, the example with two tasks, model comparison, evaluation and dataset navigation, oversize input blocking and page errors. The [screenshot](../../docs/demo.png) shows a live comparison. All three model pairings were exercised via the API.

**Semantic errors observed in MARBERT** include predicting only tuition for a combined admission/fee question, splitting Amman into two mentions, truncating a job title, assigning an admission intent to numbers and symbols, missing a scholarship request after thanks, and treating an Arabizi admission question as out-of-scope. Grounded text can still be semantically wrong. The structured comparison is a rule-based projection of predicted spans.

## Data and provenance

The original train and validation SHA-256 values matched [the candidate inventory](../../data/careers_candidates/summary.json). All 1,713 authorized rows passed the existing candidate validator and DatasetRecordV2, including taxonomy values, segment order, normalization, original offsets, owner relationships, comparison participants and emotion evidence. No duplicate IDs, canonical texts or shared source groups were found across these two partitions.

| Partition | Messages | Segments | Slots | Comparisons |
|---|---:|---:|---:|---:|
| Training | 1,411 | 2,559 | 2,345 | 205 |
| Validation | 302 | 543 | 462 | 27 |
| Inventory including isolated candidates, from metadata | 2,016 | 3,647 | 3,263 | 263 |

The inventory records 2,009 internal candidates and seven imported [MASSIVE](../../models/README.md#dataset-attribution) examples. All seven provenance entries matched the pinned training source. The separate legacy replay validated 1,272 training and 251 validation records. The projected MARBERT training cohort comprised 1,404 internal contexts and 540 authored additions, with 48 further Jordanian auxiliary utterances.

**Claude pilot · AI_PROPOSED_NOT_HUMAN_APPROVED.** All six private outputs were located. The manifest's five output hashes and nine input hashes matched. The 60 unique IDs and original texts matched the 60-row training source. None of the 20 development prompts had been annotated. The manifest attributes the work to Claude. File integrity cannot independently establish annotator identity.

The supplied substitute normalization version caused all 60 final-schema checks to fail. The pinned runtime regenerated identical normalized text in every case. With the version corrected in memory, all 60 passed both draft and final structural schemas. Mapping the pilot's emotion and text keys to label and quote in memory also passed all evidence checks. The source files and review ledger were left unchanged. No item was imported, approved or promoted.

## Reading the evidence

[Historical paired scores](RESULTS.md) include p50/p95, failures and the 249-row sensitivity analysis. [Multi-task scores](../../experiments/phase6/TABLES.md) use five matched seeds on a different sample. The [aggregate snapshot](../../frontend/src/results.json) additionally gives MARBERT exact slot precision 74.34%, recall 77.71%, untyped boundary F1 80.51%, dialogue-act agreement 95.76% and dialect agreement 97.44% on 78 eligible messages. Out-of-scope recall was 100% on only six reference segments per seed. The archived hallucination flag counts messages with a predicted entity overlapping no reference span, averaging 29.6 per 302. It does not mean the text was invented. No calibrated emotion metric or human accuracy is available.

Only the aggregate results, methodology and code accompany the public submission. Local replay additionally requires the historical weak-label files, saved prediction streams, error archive and seed metrics. Detailed research, queues, pilot files, raw data, SQLite stores and weights stay private. No review or generation gate was relaxed.
