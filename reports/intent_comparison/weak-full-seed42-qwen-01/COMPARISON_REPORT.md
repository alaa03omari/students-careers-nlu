# Day 6: Experimental Intent Classification Comparison

## Objective and methodology

This experiment compares the saved AraBERT intent classifier with the local
Ollama `qwen3.5:4b` model on the same ordered set of 251 validation
records. The comparison covers all 12 intent labels. Predictions were
paired by record ID and scored against the recorded validation labels.
Accuracy, macro-F1, and per-intent F1 use those labels as the reference;
failed predictions count as incorrect.

Both systems were measured using single-record wall-clock inference,
including preprocessing. Warm-up measurements are excluded from the
reported latency percentiles, which include failures. The Ollama latency
also includes local service overhead and may reflect different device
offloading.

## Dataset and experimental setup

All 251 validation records are unreviewed AI-generated weak labels, not
human-annotated gold labels. The validation file SHA-256 recorded by the
experiment is
`49980829eb9605b2d96e7b9c212a94a07521b4a07a78bd6e3e9c221a1fb13288`.
No synthetic test holdout records were accessed.

The recorded execution device was an NVIDIA GeForce RTX 4070 Laptop GPU,
with CUDA 12.8. The recorded software versions were Python 3.14.5, PyTorch
2.9.1+cu128, Transformers 4.57.6, and Ollama 0.40.21.

### AraBERT

The saved intent checkpoint was
`models/arabert/experimental_weak/weak-full-seed42-cuda-01/intent/epoch-003`.
Its recorded `model.safetensors` SHA-256 is
`f9b030c06a69cd834cea0ef65763341b7b7dc01e477516a75064f440690e2314`.
The experiment recorded both label mappings from the checkpoint and used a
maximum input length of 128. Checkpoint selection used this same validation
set.

### Qwen

The local model was `qwen3.5:4b`, with recorded digest
`d8b0f5e9760cd1682034f292d7ef72ec46f432149be0df7574bf2d6e92e38c04`.
The zero-shot prompt specified the 12 intent labels and their definitions.
The response was constrained to a JSON object with one required `intent`
field. The recorded request settings were temperature 0, seed 42,
`num_predict` 64, thinking disabled, and a 30-second timeout. The complete
prompt and JSON schema are preserved in [report.json](report.json).

## Results

The values below reproduce the recorded metrics without rounding.

| Metric | AraBERT | Qwen |
|---|---:|---:|
| Accuracy | 0.7091633466135459 | 0.6812749003984063 |
| Macro-F1 | 0.6976719109279395 | 0.6718713339153424 |
| Latency p50 (ms) | 8.392699994146824 | 2520.6787000061013 |
| Latency p95 (ms) | 9.930500003974885 | 2571.123000001535 |
| Failure count | 0 | 0 |
| Failure rate | 0.0 | 0.0 |

### Per-intent F1

| Intent | Validation support | AraBERT | Qwen |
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

The recorded total wall-clock runtime was 665.0705441 seconds. The recorded
timestamps were `2026-12-19T14:07:49.8049899Z` and
`2026-12-19T14:18:54.9115230Z`. Their interval exceeds the recorded
wall-clock duration by 0.0359890 seconds; these are separately recorded
timing values.

## Interpretation and limitations

On these validation labels, AraBERT had higher accuracy and macro-F1 and
lower recorded p50 and p95 latency. Qwen had higher F1 for admission score,
salary, job requirements, job opportunities, and out-of-scope requests.
Both systems had comparatively low F1 for university information.

These are **experimental results on AI-generated weak labels**, not scores
against independently human-annotated gold. AraBERT checkpoint selection
used the same validation records, introducing model-selection bias. Qwen was
previously used to generate synthetic drafts, introducing a potential
source-model bias. Latencies include different serving overhead and may
reflect different offloading, so they are not an architecture-only speed
comparison. No statistical significance or generalization to real-world
users is claimed.

## Reproducibility and source artifacts

The complete configuration, validation provenance, checkpoint hashes,
label mappings, prompt, schema, and recorded metrics are in
[report.json](report.json). Ordered paired predictions and per-record
latencies are in [predictions.jsonl](predictions.jsonl); timestamps and
total runtime are in [runtime.json](runtime.json). The validation manifest
SHA-256 was
`e41e013847f9cced41fb8e9c44d384ede6568c003abfa43bde31374a9a6cb668`;
the provenance sidecar SHA-256 was
`233bb7b0a0eebac83d515294cf92abdce678ff187ccf327e021ef9ce27dc2ec5`.

All overall metrics, all 12 per-intent F1 values for each system, support
counts, failure counts, and latency percentiles were checked against the
paired prediction artifact. The validation ID order matches the order
recorded in the report. Seed and version metadata support reproducibility
but do not guarantee identical outputs or timing across environments.
