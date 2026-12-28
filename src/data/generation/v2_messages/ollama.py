"""Non-streaming loopback-only Ollama chat. No model management or redirects."""

from dataclasses import dataclass

import requests

from .execution_policy import ExecutionPolicy, strict_json
from .integrity import _canonical


@dataclass(frozen=True, slots=True)
class LocalModel:
    name: str
    digest: str
    runtime_version: str
    architecture: str
    context_tokens: int
    capabilities: tuple[str, ...]


class OllamaFailure(RuntimeError):
    def __init__(self, diagnostic: str, kind: str = "FATAL"):
        self.kind = kind
        self.diagnostic = diagnostic
        super().__init__(diagnostic)


def chat_body(policy: ExecutionPolicy, prompt: str, length: str, seed: int) -> bytes:
    return _canonical({
        "model": policy.model, "messages": [{"role": "user", "content": prompt}],
        "think": False, "stream": False,
        "format": {
            "type": "object", "properties": {"text": {"type": "string"}},
            "required": ["text"], "additionalProperties": False,
        },
        "options": {
            "seed": seed & ((1 << 63) - 1), "temperature": 0,
            "num_ctx": policy.context_tokens,
            "num_predict": policy.short_tokens if length == "short" else policy.long_tokens,
        },
    }).encode("utf-8")


def _request(session, policy, endpoint, body=None):
    generating = endpoint == "chat"
    try:
        with session.request(
            "GET" if body is None else "POST", "http://127.0.0.1:11434/api/" + endpoint,
            data=body, headers={"Content-Type": "application/json"}, allow_redirects=False,
            timeout=(policy.connect_timeout, policy.request_timeout), stream=True,
        ) as response:
            if response.status_code in (429, 503):
                raise OllamaFailure("BUSY", "TRANSPORT")
            if response.status_code != 200:
                if response.status_code >= 500 or response.status_code == 408:
                    raise OllamaFailure("SERVER_ERROR", "UNKNOWN" if generating else "TRANSPORT")
                raise OllamaFailure("ENDPOINT_REJECTED")
            raw = bytearray()
            for chunk in response.iter_content(8192):
                if len(raw) + len(chunk) > policy.max_response_bytes:
                    raise OllamaFailure("RESPONSE_LIMIT")
                raw.extend(chunk)
    except requests.ConnectTimeout as error:
        raise OllamaFailure("CONNECT_TIMEOUT", "TRANSPORT") from error
    except (requests.Timeout, requests.ConnectionError, requests.exceptions.ChunkedEncodingError) as error:
        # Once a POST may have reached the server, never assume it was not processed.
        raise OllamaFailure("CONNECTION_LOST", "UNKNOWN" if generating else "TRANSPORT") from error
    except requests.RequestException as error:
        raise OllamaFailure("HTTP_CONFIGURATION") from error
    try:
        data = strict_json(raw.decode("utf-8"))
    except (ValueError, RecursionError) as error:
        raise OllamaFailure("INVALID_ENVELOPE") from error
    if type(data) is not dict or "error" in data:
        raise OllamaFailure("INVALID_ENVELOPE")
    return data


def _installed(session, policy: ExecutionPolicy) -> LocalModel:
    models = _request(session, policy, "tags").get("models")
    if type(models) is not list or any(type(m) is not dict for m in models):
        raise OllamaFailure("INVALID_MODEL_LIST")
    matches = [m for m in models if m.get("name") == policy.model]
    if len(matches) != 1 or matches[0].get("digest") != policy.model_sha256:
        raise OllamaFailure("LOCAL_MODEL_MISMATCH")
    model = matches[0]
    if (
        model.get("model", policy.model) != policy.model
        or type(model.get("size")) is not int or model["size"] <= 0
        or type(model.get("details")) is not dict or model["details"].get("format") != "gguf"
        or model.get("remote_host") or model.get("remote_model")
    ):
        raise OllamaFailure("LOCAL_MODEL_REQUIRED")
    version = _request(session, policy, "version").get("version")
    if version != policy.runtime_version:
        raise OllamaFailure("RUNTIME_VERSION_MISMATCH")
    query = _canonical({"model": policy.model}).encode("utf-8")
    shown = _request(session, policy, "show", query)
    info = shown.get("model_info")
    caps = shown.get("capabilities")
    template = shown.get("template")
    if (
        shown.get("remote_host") or shown.get("remote_model")
        or type(shown.get("details")) is not dict or shown["details"].get("format") != "gguf"
        or type(info) is not dict or type(info.get("general.architecture")) is not str
        or not info["general.architecture"].strip()
        or type(template) is not str or not template.strip()
        or type(caps) is not list or any(type(c) is not str or not c.strip() for c in caps)
        or "completion" not in caps or len(set(caps)) != len(caps)
        or ("capabilities" in model and model["capabilities"] != caps)
    ):
        raise OllamaFailure("UNVERIFIED_CHAT_CAPABILITIES")
    architecture = info["general.architecture"]
    context = info.get(architecture + ".context_length")
    if (
        type(context) is not int or context < policy.context_tokens
        or model["details"].get("context_length", context) != context
    ):
        raise OllamaFailure("UNVERIFIED_CONTEXT_WINDOW")
    return LocalModel(model["name"], model["digest"], version, architecture, context, tuple(sorted(caps)))


def inspect_local(policy: ExecutionPolicy) -> LocalModel:
    """Metadata only. The caller must separately establish policy approval."""
    with requests.Session() as session:
        session.trust_env = False
        return _installed(session, policy)


def _verify_prompt_fit(policy: ExecutionPolicy, body: bytes, model: LocalModel) -> None:
    """Ollama metadata does not establish rendered chat token counts."""
    raise OllamaFailure("PROMPT_FIT_UNVERIFIED")


def chat(policy: ExecutionPolicy, body: bytes, check_active) -> tuple[str, bool]:
    """Return the assistant content and whether the completion was truncated."""
    with requests.Session() as session:
        session.trust_env = False
        before = _installed(session, policy)
        check_active()
        _verify_prompt_fit(policy, body, before)
        result = _request(session, policy, "chat", body)
        if result.get("model") != policy.model or result.get("remote_host") or result.get("remote_model"):
            raise OllamaFailure("RESPONSE_MODEL_MISMATCH")
        message = result.get("message")
        if (
            result.get("done") is not True or result.get("done_reason") not in ("stop", "length")
            or type(message) is not dict or message.get("role") != "assistant"
            or type(message.get("content")) is not str or message.get("tool_calls") or message.get("images")
        ):
            raise OllamaFailure("INVALID_ENVELOPE")
        try:
            if _installed(session, policy) != before:
                raise OllamaFailure("MODEL_METADATA_CHANGED")
        except OllamaFailure as error:
            # Model identity must still be provable after the call.
            raise OllamaFailure("MODEL_RECHECK_FAILED") from error
        return message["content"], result["done_reason"] == "length"
