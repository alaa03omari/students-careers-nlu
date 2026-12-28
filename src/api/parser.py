"""Local parser. MARBERT uses original text, legacy models use normalized text."""
import requests

from src.api.schemas import ComparisonRequest, ComparisonResponse


def parse(text: str, model: str) -> dict:
    """Return validated predictions with server latency in milliseconds.

    Start src.api.main:app on loopback port 8000. MARBERT offsets index text.
    AraBERT and Qwen use the original assignment's normalized_text contract.
    A model failure is an exception, never a synthetic out_of_scope prediction.
    """
    if model in ("marbert", "marbert_control"):
        from src.api.careers import Input, grounded_analysis
        body = Input(text=text, model=model)
        with requests.Session() as client:
            client.trust_env = False
            response = client.post("http://127.0.0.1:8000/analyze", json=body.model_dump(),
                                   timeout=(4, 110), allow_redirects=False)
            response.raise_for_status()
            data = response.json()
        result, = data["results"]
        if data["text"] != text or result["model"] != model:
            raise ValueError("Unexpected analysis")
        if result["error"]:
            raise RuntimeError(f"{model}: {result['error']}")
        return {**grounded_analysis(text, result["prediction"]), "text":text,
                "latency_ms":result["latency_ms"]}
    if model not in ("arabert", "qwen"):
        raise ValueError("Choose marbert, marbert_control, arabert or qwen")
    body = ComparisonRequest(text=text, model=model)
    with requests.Session() as client:
        client.trust_env = False
        response = client.post("http://127.0.0.1:8000/compare", json=body.model_dump(),
                               timeout=(4, 110), allow_redirects=False)
        response.raise_for_status()
        if response.status_code != 200:
            raise RuntimeError("Unexpected local API response")
        comparison = ComparisonResponse.model_validate_json(response.content)
    if len(comparison.results) != 1 or comparison.results[0].model != model:
        raise ValueError("Unexpected model result")
    result = comparison.results[0]
    if result.error:
        raise RuntimeError(f"{model}: {result.error.code}")
    pred = result.prediction
    if pred.normalized_text != comparison.normalized_text or any(
        s.end > len(pred.normalized_text) or s.start >= s.end or
        pred.normalized_text[s.start:s.end] != s.value for s in pred.slots
    ):
        raise ValueError("Model returned inconsistent normalized spans")
    return {**pred.model_dump(mode="json"), "latency_ms": result.latency_ms}
