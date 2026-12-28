# Students & Careers NLU

Career Compass turns student and career questions into structured predictions. Try Arabic, English, mixed text or Arabizi. The interface shows which requests it found, the words behind each entity, and the time each model took. It provides language analysis only.

**Local demonstration · Weak supervision · Human verification pending**

[Final report](reports/final-report.pdf) · [Model setup](models/README.md) · [Verification and errors](reports/submission/VERIFICATION.md) · [Recorded scores](reports/submission/RESULTS.md) · [Decisions](DECISIONS.md)

## Run the demo

On the prepared Windows machine, open two PowerShell terminals at the repository root. Leave both processes running. The existing environment uses Python **3.14.5**, Unicode **16.0.0**, PyTorch **2.9.1+cpu**, Node **22.11.0** and npm **11.12.0**. Keep the exact Python patch and Unicode versions for [offset mapping](docs/V2_RUNTIME.md).

**Terminal 1 · FastAPI**

```powershell
$env:HF_HUB_OFFLINE='1'
$env:NLU_DEVICE='cpu'
$env:ARABERT_DEVICE='cpu'
$env:OMP_NUM_THREADS='4'
$env:NO_PROXY='localhost,127.0.0.1'
.\.venv\Scripts\python.exe -B -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

**Terminal 2 · React**

```powershell
npm.cmd --prefix frontend run dev -- --port 5173 --strictPort
```

Open [Message Analysis](http://127.0.0.1:5173/). Choose **طلبات متعددة** and click **حلّل الرسالة**. Try **مقارنة** to see two highlighted majors. The comparison tab runs two models on identical text. The first request can be slower while local assets load.

<details>
<summary>New environment and missing assets</summary>

Use a separate checkout. A clean installation has not been verified. Confirm Python reports 3.14.5 before installing. The training requirements include the API and inference packages.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip install -r requirements-training.txt
.\.venv\Scripts\python.exe -m pip check
npm.cmd --prefix frontend ci
ollama list
```

Restore authorized copies to the paths in [Model setup](models/README.md). Git excludes weights, local datasets and per-record predictions. With only Ollama and the local qwen3.5:4b model, select Qwen. Missing AraBERT assets give degraded health. Missing MARBERT assets trigger an explicit model error. Aggregate scores ship with the UI. Private replay, annotation and data-dependent tests need additional local files.
</details>

<details>
<summary>Screenshot of a live Arabic-English comparison</summary>

![Two highlighted majors with verified source spans, ownership, comparison and language details](docs/demo.png)
</details>

## What each model does

| Model | Live output | Important limits |
|---|---|---|
| MARBERT · Multi-task | Boundaries, intent, act, typed spans, ownership, dialect | Default frozen seed 42. Intent-based filtering can remove useful mentions. Evaluation → تجربة ترشيح الكيانات في MARBERT offers the unfiltered control with identical weights. |
| AraBERT · Baseline | Separate intent and BIO slot classifiers per punctuation-delimited segment | No social label, dialogue act, emotion, language or dialect head. Ownership follows punctuation. |
| Qwen 3.5 · 4B | Local structured LLM calls for segments and token-grounded entities, language, dialect and emotion | Invalid quotes, owners or token references are rejected. Few-shot is a separate intent-only evaluation. |

React → Vite proxy → FastAPI → selected local models → validated original-text spans. Rules derive script, orthography and comparisons. A comparison needs two distinct, eligible mentions owned by a comparison segment. MARBERT uses fastText and language cues plus a separate **uncalibrated** emotion classifier. Qwen emotions are experimental too. Unknown and unavailable fields remain visible.

Each in-domain request counts separately, including repeated intents. Greetings and other `no_task` segments and out-of-scope requests do not increase the task count. The API accepts 1–1,500 Unicode code points with non-whitespace content. MARBERT allows 512 tokenizer positions including special tokens. AraBERT allows 16 segments of up to 128 tokens each. Oversize requests are rejected without silently truncating the text. Qwen uses two local calls with a 120-second read timeout each.

## API

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
$body = @{text='What is the salary of a software engineer in Dubai?'; model='marbert'} | ConvertTo-Json
Invoke-RestMethod http://127.0.0.1:8000/analyze -Method Post -ContentType 'application/json' -Body $body | ConvertTo-Json -Depth 12
.\.venv\Scripts\python.exe -B -c "from src.api.parser import parse; print(parse('What is the salary of a software engineer?', 'marbert'))"
```

[Interactive API](http://127.0.0.1:8000/docs) · `POST /analyze` returns the original text and one result per model with latency and either a prediction or an error. Select `marbert`, `marbert_control`, `arabert`, `qwen`, `marbert_arabert`, `marbert_qwen` or `both` (AraBERT + Qwen). Offsets are half-open Python code-point indices. JavaScript uses `Array.from(text)` before slicing.

The local Python client requires the running API. For MARBERT it returns original-text segments. For AraBERT and Qwen, `parse(text, model)` preserves the single-intent assignment contract via `/compare`, with offsets into `normalized_text`. Failures raise exceptions. The analysis UI always uses `/analyze`.

## Sources and limitations

The local stack uses [MARBERT](https://huggingface.co/UBC-NLP/MARBERT), [AraBERT](https://huggingface.co/aubmindlab/bert-base-arabertv02), [multilingual emotion classification](https://huggingface.co/AnasAlokla/multilingual_go_emotions_V1.2) and [Qwen](https://ollama.com/library/qwen3.5:4b). The candidate inventory includes 2,009 internally generated messages and seven Arabic [MASSIVE](https://huggingface.co/datasets/AmazonScience/massive) training utterances, with 3,647 segments, 3,263 slots and 263 comparisons in total. See [revisions and attribution](models/README.md).

Arabizi and joined requests can be misclassified. Correct source offsets do not guarantee a correct entity type or boundary. Qwen can omit mentions or return invalid emotion sets. The [60-record AI annotation pilot](reports/submission/VERIFICATION.md#data-and-provenance) remains unapproved.

## Results and data

**Legacy weak validation** used 1,272 training and 251 unreviewed validation messages. Saved predictions were replayed with failures counted as misses. Slots match normalized types and values with multiplicity. Full agreement requires the correct single intent and complete slot multiset.

| Track | Intent accuracy | Macro F1 | Slot F1 | Full | Failed |
|---|---:|---:|---:|---:|---:|
| AraBERT | 70.92% | 69.77% | 51.50% | 30.28% | 0 |
| Qwen zero-shot | 17.53% | 25.99% | 18.86% | 8.37% | 186 |
| Qwen few-shot | 64.54% | 65.69% | N/A | N/A | 0 |

**MARBERT development** averaged five seeds on 302 different messages with 543 segments. Segment intent agreement was **86.00%**, macro F1 **80.99%**, exact typed slot F1 **75.98%**, full agreement **56.29%** and multi-intent full agreement **38.41%**. Full scoring includes segment boundaries and owners. The legacy table uses different data and scoring. See the [seed tables](experiments/phase6/TABLES.md).

**Careers candidates** comprise 1,411 training, 302 validation and 303 protected candidate messages according to the [aggregate inventory](data/careers_candidates/summary.json). The MARBERT study used 1,404 internal training contexts with 540 additional contexts and 48 auxiliary Jordanian utterances. Seven imported training messages were excluded. Human verification and the independent 300-message benchmark are unfinished. No protected examples were used for this submission.

## Reproduce and test

Run from the prepared checkout. The last command needs both servers and Ollama.

```powershell
.\.venv\Scripts\python.exe -B -m src.evaluation.submission --check
.\.venv\Scripts\python.exe -B -m src.evaluation.demo_results
.\.venv\Scripts\python.exe -B -m tests.run_offline
npm.cmd --prefix frontend test
npm.cmd --prefix frontend run build -- --outDir dist/release --emptyOutDir false
.\.venv\Scripts\python.exe -B -m tests.demo_smoke
```

For training, inspect `python -m src.models.train_arabert --help` in the environment. [Training instructions and pinned sources](models/README.md) describe the saved experiment. Training creates new artifacts and is outside the demo. Keep proposed annotations separate and preserve the [independent evaluation gates](experiments/phase7/EVALUATION_PROTOCOL.md).

## Repository guide

- `src/api` serves predictions, comparison and evidence. `frontend/src/Workspace.tsx` is the main interface.
- `src/data` owns the [taxonomy](src/data/taxonomy.py), normalization and validation. `src/annotation` supports independent review.
- `src/models` and `experiments` contain inference, training and the original checkpoint-compatible modules. Numbered paths remain for reproducibility.
- `src/evaluation`, `reports` and `tests` separate historical scoring from fresh diagnostics. `reports/final-report.pdf` is the three-page submission. `docs` holds technical notes.
