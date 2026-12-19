# Architecture

Career Compass is a research/demo NLU system. It classifies the intent of a
student or career question and extracts explicitly stated entities; it does not
provide career advice or generate an answer.

```text
React UI -> Vite /api proxy -> FastAPI
                                |
                    normalize input text
                       /             \
                 AraBERT             local Qwen via Ollama
              intent + slots         intent + exact-value slots
```

For AraBERT, separate checkpoints provide intent classification and token BIO
slot extraction. A separately trained, opt-in character-slot backend uses a
frozen AraBERT encoder and a character-level BIO head instead of the default
token-slot model. It aligns fast-tokenizer offsets to Python Unicode code
points and uses constrained BIO decoding. The character backend rejects
normalized text exceeding 512 characters or either tokenizer's physical width
of 128 tokens; it does not truncate.

Both AraBERT backends return the same API schema. Slot offsets are
start-inclusive and end-exclusive positions in the normalized text. The
frontend checks returned slot values against those offsets.

The approved-only training path is gated on human-approved train and
validation records. The separate experimental path uses a local weak-label
candidate; the candidate and protected synthetic holdout are not published.
Qwen's historical few-shot evaluation is intent-only. Experimental validation
results are not independent human-gold benchmarks.

See the [README](../README.md) for setup, metrics, and limitations, and the
[model asset guide](../models/README.md) for checkpoint requirements.
