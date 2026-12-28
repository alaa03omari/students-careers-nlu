import requests
import json
import os

from .config import (
    GENERATION_DRAFTS_PATH,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    MAX_GENERATION_ATTEMPTS,
)

from .prompts import build_generation_prompt

from .quality import (
    validate_generated_batch,
    load_existing_messages,
)

from ..normalization import normalize_text


def check_ollama_connection() -> bool:
    try:
        response = requests.get(
            f"{OLLAMA_BASE_URL}/api/tags",
            timeout=10,
        )
        response.raise_for_status()

        payload = response.json()
        if not isinstance(payload, dict):
            raise ValueError("Ollama response must be a JSON object.")

        models = payload.get("models", [])
        if not isinstance(models, list):
            raise ValueError("Ollama response 'models' must be a list.")

        available_models = {
            model.get("name")
            for model in models
            if isinstance(model, dict)
        }

        if OLLAMA_MODEL not in available_models:
            print(f"Model not found: {OLLAMA_MODEL}")
            return False

        return True

    except (requests.RequestException, ValueError) as error:
        print(f"Ollama connection failed: {error}")
        return False


def save_drafts(examples: list[dict]) -> None:
    existing_messages = load_existing_messages()
    batch_messages = set()

    # Validate the entire batch before writing
    for example in examples:
        split = example.get("split")
        if not isinstance(split, str) or split not in {"train", "validation"}:
            raise ValueError("Draft split must be train or validation.")
        normalized = normalize_text(example["text"]).casefold()

        if normalized in existing_messages:
            raise ValueError(
                f"Duplicate existing message: {example['text']}"
            )

        if normalized in batch_messages:
            raise ValueError(
                f"Duplicate message inside batch: {example['text']}"
            )

        batch_messages.add(normalized)

    # Save only after all checks pass
    descriptor = os.open(GENERATION_DRAFTS_PATH, os.O_WRONLY | os.O_APPEND)
    with os.fdopen(descriptor, "a", encoding="utf-8") as file:
        for example in examples:
            file.write(
                json.dumps(example, ensure_ascii=False) + "\n"
            )


def generate_examples(
    intent: str,
    language: str,
    count: int,
    existing_examples: list[str] | None = None,
    comparison_type: str | None = None,
) -> list[dict]:

    prompt = build_generation_prompt(
        intent=intent,
        language=language,
        count=count,
        existing_examples=existing_examples,
        comparison_type=comparison_type,
    )

    last_error = None

    for attempt in range(1, MAX_GENERATION_ATTEMPTS + 1):
        existing_messages = load_existing_messages()
        try:
            response = requests.post(
                f"{OLLAMA_BASE_URL}/api/chat",
                json={
                    "model": OLLAMA_MODEL,
                    "messages": [{"role": "user", "content": prompt}],
                    "stream": False,
                    "think": False,
                    "format": {
                        "type": "object",
                        "properties": {
                            "examples": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "text": {"type": "string"},
                                        "intent": {"type": "string"},
                                        "language": {"type": "string"},
                                        "slots": {
                                            "type": "array",
                                            "items": {
                                                "type": "object",
                                                "properties": {
                                                    "name": {"type": "string"},
                                                    "value": {"type": "string"}
                                                },
                                                "required": ["name", "value"]
                                            }
                                        }
                                    },
                                    "required": [
                                        "text", "intent", "language", "slots"
                                    ]
                                }
                            }
                        },
                        "required": ["examples"]
                    },
                    "options": {
                        "temperature": 0.7,
                        "num_predict": 2048
                    }
                },
                timeout=300
            )

            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, dict):
                raise ValueError("Ollama response must be a JSON object.")

            if "message" not in payload:
                raise ValueError(
                    "Ollama response is missing 'message'."
                )

            message = payload["message"]
            if not isinstance(message, dict):
                raise ValueError("Ollama response 'message' must be an object.")

            if "content" not in message:
                raise ValueError(
                    "Ollama response 'message' is missing 'content'."
                )

            raw_output = message["content"]
            if not isinstance(raw_output, str):
                raise ValueError(
                    "Ollama response 'message.content' must be a string."
                )

            parsed_output = json.loads(raw_output)

            if isinstance(parsed_output, dict):
                parsed_output = parsed_output.get("examples")

            if not isinstance(parsed_output, list) or len(parsed_output) != count:
                raise ValueError(f"Expected exactly {count} examples.")

            errors = validate_generated_batch(
                examples=parsed_output,
                expected_intent=intent,
                expected_language=language,
                expected_count=count,
                existing_messages=existing_messages,
                comparison_type=comparison_type,
            )

            if errors:
                raise ValueError("\n".join(errors))

            return parsed_output

        except (requests.RequestException, ValueError, json.JSONDecodeError) as error:
            last_error = error
            print(
                f"Attempt {attempt}/{MAX_GENERATION_ATTEMPTS} failed: {error}"
            )

    raise RuntimeError(
        f"Generation failed after {MAX_GENERATION_ATTEMPTS} attempts."
    ) from last_error
