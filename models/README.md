# Model assets

## Local inference

The workstation runs PyTorch on CPU. Restore only authorized local copies. A model ID alone cannot recreate a fine-tuned checkpoint. No model weights are redistributed.

| Component | Source and provenance | Expected local assets |
|---|---|---|
| MARBERT | [UBC-NLP/MARBERT](https://huggingface.co/UBC-NLP/MARBERT) at `88e1fa192dd723cf0b3563500aec46209762eb22`. Redistribution unresolved. | Tokenizer and config in `models/stack/marbert`. Restore the trained safetensors file at the exact `C-42` path in [references](../experiments/phase7/references.json). |
| AraBERT | [aubmindlab/bert-base-arabertv02](https://huggingface.co/aubmindlab/bert-base-arabertv02). No checkpoint redistribution assumed. | Restore `models/arabert/experimental_weak/weak-full-seed42-cuda-01` with `intent/epoch-003` and `slot/epoch-002`, including tokenizers, configs and weights. |
| Emotion | [AnasAlokla/multilingual_go_emotions_V1.2](https://huggingface.co/AnasAlokla/multilingual_go_emotions_V1.2) at `edcd30de498a9a09d4217accada8f0ca169646fa`. Publisher card lists MIT. | `models/stack/emotion`, including classifier, label map and tokenizer. Experimental message-level output. |
| Language | [fastText language identification](https://fasttext.cc/docs/en/language-identification.html), CC BY-SA 3.0 | `models/stack/fasttext/lid.176.bin` |
| Qwen | [Ollama qwen3.5:4b](https://ollama.com/library/qwen3.5:4b), Apache 2.0 on the model page. Local ID prefix `d8b0f5e9760c`. | Run Ollama locally on port 11434 and check `ollama list`. If missing, install separately using `ollama pull qwen3.5:4b`. A tag may change. |

See the [asset inventory](../src/models/local_assets.json) for SHA-256 digests. The loader verifies the selected MARBERT weights, configuration and tokenizer before use. The original upstream base weights are unnecessary for inference. Missing auxiliary models produce explicit warnings. To check the main reference, run `python -B -c "from src.models.local_stack import reference; print(reference()[0])"` in the prepared environment.

## Dataset attribution

The seven verbatim ar-SA training utterances in [the candidate builder](../src/data/careers/build.py) come from [AmazonScience/massive](https://huggingface.co/datasets/AmazonScience/massive), © Amazon.com, Inc. or its affiliates, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The text is unchanged. Project labels are new, unapproved proposals. The recorded revision is `ed58ac423a2f4121720918bf5301577edce4ffd3` and the card revision is `ff6bd8e4b27c3543e4f8fe2108f32bb95a6f8740`. No imported examples enter the MARBERT development evaluation. No endorsement is implied.

## Historical training workflow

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
