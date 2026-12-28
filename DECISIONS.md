# Submission decisions

## Default model

Filtered MARBERT is the primary demonstration because it handles independent requests, their boundaries, dialogue acts and slot ownership. The [development tables](experiments/phase6/TABLES.md) show multi-intent full agreement rising from 33.63% to 38.41% over the same five seeds when applying the observed intent-slot filter. This selection is conditional on weak labels and unusually good coverage of allowed pairs. The same filter can drop valid entities.

The frozen [reference](experiments/phase7/references.json) uses the original seed 42 checkpoint from arm C with decoder F. The unfiltered control reuses the same weights. Numbered modules stay in place to preserve imports and fingerprints. No training or remapping was performed during release preparation.

## Baselines

AraBERT preserves the assignment's supervised architecture and normalized single-intent API. Qwen provides a locally runnable LLM comparison. Its saved zero-shot track attempted intent and slots. The eight-example prompt only predicted intent. The current two-call interface grounds token IDs in the original input. We keep these experiments separate because their prompts and scoring differ.

## Data and compatibility

The [taxonomy](src/data/taxonomy.py) fixes legacy label order. The [structured schema](docs/SCHEMA_V2_SPEC.md) adds segment IDs, social acts, comparisons and ownership without changing those trained label IDs. Pydantic validates records. The pinned offset mapper requires Python 3.14.5 and Unicode 16.0.0. Ambiguous spans are rejected or counted as unmapped. The UI derives comparisons from eligible owned slots and never adds missing participants.

The provisional 1,272/251 train/validation data are separate from the 2,016 Careers candidates. Seven CC BY 4.0 MASSIVE training messages retain their original text and proposed project labels. They were excluded from the MARBERT projection. Human review, adjudication and sealing remain mandatory. The AI pilot is separate from both approval and evaluation.

## Evidence and stopping point

The original assignment file was unavailable. We used the existing submission audit, including the two-to-four-page report constraint. The model choices and timing results describe development behavior. Qwen helped draft legacy references, AraBERT used validation for selection, and two known overlapping cases are examined separately. No model has an independently validated score here.

We stopped research to prioritize reproducible local inference, accurate display and a reviewable release. Additional tuning on the same development rows would leave the main evidence gap unresolved. [Verification notes](reports/submission/VERIFICATION.md) document the remaining errors and release exclusions.
