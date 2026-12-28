# Paired weak-validation replay

**Experimental / Weakly Supervised / Not Approved**

Historical predictions only. No new inference or independent human evaluation.
All three systems share ordered validation IDs and reference labels within each panel.
The 249-row panel removes two known same-request overlaps after checkpoint selection.
It reuses timings and predictions from the original 251-row run.

## Recorded run · 251 messages

| Track | Intent accuracy | Macro F1 | Slot F1 | Full match | OOS recall | p50 ms | p95 ms | Failed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AraBERT | 70.92% | 69.77% | 51.50% | 30.28% | 57.14% | 48.82 | 69.92 | 0 |
| Qwen zero-shot | 17.53% | 25.99% | 18.86% | 8.37% | 52.38% | 3914.53 | 4502.17 | 186 |
| Qwen few-shot | 64.54% | 65.69% | N/A | N/A | 61.90% | 2596.95 | 2649.94 | 0 |

OOS support = 21.

## Overlap sensitivity · 249 messages

| Track | Intent accuracy | Macro F1 | Slot F1 | Full match | OOS recall | p50 ms | p95 ms | Failed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AraBERT | 71.08% | 69.85% | 51.31% | 30.12% | 57.14% | 48.87 | 69.92 | 0 |
| Qwen zero-shot | 17.67% | 26.17% | 19.05% | 8.43% | 52.38% | 3914.53 | 4502.17 | 184 |
| Qwen few-shot | 64.66% | 65.77% | N/A | N/A | 61.90% | 2596.95 | 2649.94 | 0 |

OOS support = 21.

## Interpretation

Macro F1 averages all 12 intent classes equally. Slot F1 pools exact normalized type/value pairs with multiplicity per message. It does not score offsets or owners. A full match requires a successful response, correct intent and the entire slot multiset. Failures count as incorrect, with no predicted slots. Few-shot is intent-only, so slot and full scores are unavailable.

The wall-clock timer starts after common normalization. It covers prediction, local transport for Qwen, response checks and failures. One warm-up per system and model setup are excluded. p50 is the median and p95 the sorted observation at one-based rank ceil(0.95 × n). The historical AraBERT run used CPU. The Ollama model was qwen3.5:4b. The prompts and task scopes differ. These timings cannot measure the current multi-segment interface.

All 251 references were unreviewed AI labels. Qwen participated in drafting. AraBERT used validation for checkpoint selection. Neither panel establishes human accuracy.

## Source checks

Run directory reports/unified_evaluation/unified-weak-val-20261219T154315Z

- report.json · d04cd1ea23adbf1286c3717e6a4dd6e035b5bfb10f6cc37ffb21e467efa652b1
- predictions.jsonl · 5f3e8602fa74c8e7335700da65678a5c15d5651a77b2a3e816ce4cd5af1b3a8a
- error_analysis.jsonl · 34473efd183afc1df198dd647d895302a0506382a1fff13bc81da161b79ae238
- Original validation · 49980829eb9605b2d96e7b9c212a94a07521b4a07a78bd6e3e9c221a1fb13288
- Derived validation · 50bf212b2a4b00c6429c783c57daafdcd0a2759ad91adaeedae1be6e479f046c

The replay checks both source partitions, eight training demonstrations, three ordered prediction streams, every archived score field produced by the shared scorer and all 494 archived error entries. It never sends a prompt, reruns training or accesses protected examples.
