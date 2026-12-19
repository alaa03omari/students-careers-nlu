# Model assets

Model weights and tokenizers are not included in this repository. No trained
project checkpoints are hosted by this project. The upstream pretrained encoder
is `aubmindlab/bert-base-arabertv02`, pinned by the training code to revision
`016fb9d6768f522a59c6e0d2d5d5d43a4e1bff60`.

To cache that public base encoder and its tokenizer (approximately 543 MB),
after installing `requirements-training.txt`:

```powershell
python -c "from transformers import AutoModel, AutoTokenizer; n='aubmindlab/bert-base-arabertv02'; r='016fb9d6768f522a59c6e0d2d5d5d43a4e1bff60'; AutoTokenizer.from_pretrained(n, revision=r, use_fast=True); AutoModel.from_pretrained(n, revision=r)"
```

This obtains only the upstream base model, not the trained project checkpoints.

The API expects these local directories:

| Purpose | Local directory |
| --- | --- |
| Intent classifier | `models/arabert/experimental_weak/weak-full-seed42-cuda-01/intent/epoch-003` |
| Default token-slot classifier | `models/arabert/experimental_weak/weak-full-seed42-cuda-01/slot/epoch-002` |
| Optional character-slot head | `models/arabert/experimental_weak/character-weak-seed42-20261219-01/best` |

Each checkpoint must include its tokenizer and model files. The character
checkpoint additionally needs its complete encoder and head state, encoder
config, character vocabulary, and versioned metadata. The API validates these
assets locally and does not download them at startup. Set
`ARABERT_CHARACTER_SLOT_CHECKPOINT` to the character directory to opt in;
otherwise the token-slot checkpoint is used. See the [API instructions](../README.md#experimental-inference-api-git-bash-on-windows).

If the original assets are unavailable, the existing training workflows can
create new experimental checkpoints, but only with the separately held,
authorized weak-label candidate and its provenance. That candidate, including
its protected synthetic holdout, is not distributed here. The exact trained
checkpoints cannot be recreated from this public repository alone; no
alternative download location is claimed.

With the required train/validation inputs and a compatible CUDA environment,
the existing workflows are, for example:

```powershell
python -m src.models.train_arabert --experimental-weak-labels --exclude-unalignable-slots --run-name weak-full-new --device cuda --seed 42 --epochs 3 --batch-size 8 --learning-rate 0.00002 --local-files-only
python -m src.models.train_character_slot --run-name character-weak-new --epochs 3
```

These are training commands, not setup or download commands: they create new
outputs and should be run only intentionally. The character trainer requires
CUDA, uses seed 42, batch size 4, a frozen encoder and local-only pretrained
assets. The upstream encoder must already be cached for these examples.
Outputs use the new run names, so their paths differ from the API defaults and
selection or numerical results are not guaranteed to match the recorded run.
All trained checkpoints and validation results remain experimental weak-label
artifacts, not human-verified benchmarks.
