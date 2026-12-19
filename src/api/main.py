"""Experimental weak-label AraBERT REST API."""

import logging
import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from src.api.inference import AraBertInference, InvalidInputError, ModelParser
from src.api.qwen import QwenInvalidResponse, QwenUnavailable
from src.api.schemas import (
    ComparisonRequest, ComparisonResponse, HealthResponse, ModelError, ModelResult,
    PredictionRequest, PredictionResponse,
)
from src.data.normalization import normalize_text


logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    device = os.environ.get("ARABERT_DEVICE", "cpu")
    app.state.inference = AraBertInference.load(device)
    app.state.parser = ModelParser(app.state.inference)
    yield
    del app.state.parser
    del app.state.inference


app = FastAPI(title="Experimental Students & Careers NLU", lifespan=lifespan)


@app.get("/health", response_model=HealthResponse)
def health(request: Request):
    service = getattr(request.app.state, "inference", None)
    if service is None:
        raise HTTPException(status_code=503, detail="Models are not ready")
    return HealthResponse(status="ready", device=service.device)


@app.post("/predict", response_model=PredictionResponse)
def predict(body: PredictionRequest, request: Request):
    service = getattr(request.app.state, "inference", None)
    if service is None:
        raise HTTPException(status_code=503, detail="Models are not ready")
    try:
        result = service.predict(body.text)
        return PredictionResponse(**result)
    except InvalidInputError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception:
        logger.error("Experimental inference failed")
        raise HTTPException(status_code=500, detail="Inference failed") from None


@app.post("/compare", response_model=ComparisonResponse)
def compare(body: ComparisonRequest, request: Request):
    parser = getattr(request.app.state, "parser", None)
    if parser is None:
        raise HTTPException(status_code=503, detail="Models are not ready")
    normalized = normalize_text(body.text)
    if not normalized:
        raise HTTPException(status_code=422, detail="Text is empty after normalization")
    models = ("arabert", "qwen") if body.model == "both" else (body.model,)
    results = []
    for model in models:
        start = time.perf_counter()
        prediction = None
        error = None
        try:
            prediction = PredictionResponse(**parser.parse(normalized, model))
            if prediction.normalized_text != normalized:
                raise ValueError("Model returned inconsistent normalized text")
        except InvalidInputError:
            error = ModelError(code="invalid_input", message="Input exceeds the model limit")
        except QwenUnavailable:
            error = ModelError(code="unavailable", message="Qwen service unavailable or timed out")
        except QwenInvalidResponse:
            error = ModelError(code="invalid_response", message="Qwen returned an invalid prediction")
        except Exception:
            logger.error("Experimental %s inference failed", model)
            error = ModelError(code="inference_failed", message="Model inference failed")
        results.append(ModelResult(
            model=model,
            status="error" if error else "success",
            latency_ms=(time.perf_counter() - start) * 1000,
            prediction=prediction if error is None else None,
            error=error,
        ))
    return ComparisonResponse(normalized_text=normalized, results=results)
