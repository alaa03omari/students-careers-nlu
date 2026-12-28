"""Local Students & Careers NLU API."""

import logging
import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from pydantic import ValidationError

from src.api.evidence import load_evidence
from src.api.careers import router as careers_router
from src.api.review_routes import router as review_router
from src.api.inference import AraBertInference, InvalidInputError, ModelParser
from src.api.projections import ProjectionRequest, project_slots
from src.api.qwen import QwenInvalidResponse, QwenUnavailable
from src.api.schemas import (
    ComparisonRequest, ComparisonResponse, HealthResponse, ModelError, ModelResult,
    PredictionRequest, PredictionResponse,
)
from src.data.normalization import normalize_text
from src.data.v2_normalization import UnsupportedNormalizationRuntime


logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    device = os.environ.get("ARABERT_DEVICE", "cpu")
    try:
        app.state.inference = AraBertInference.load(device)
    except (OSError, ValueError, RuntimeError, ImportError):
        logger.warning("AraBERT unavailable. Check local checkpoints and ARABERT_DEVICE.")
        app.state.inference = None
    app.state.parser = ModelParser(app.state.inference)
    yield
    del app.state.parser
    del app.state.inference


app = FastAPI(title="Experimental Students & Careers NLU", lifespan=lifespan)
app.include_router(careers_router)
app.include_router(review_router)


@app.get("/evaluation")
def evaluation():
    try:
        return load_evidence()
    except (OSError, ValueError, KeyError, TypeError, ValidationError):
        logger.exception("Recorded evaluation evidence is unavailable or invalid")
        raise HTTPException(status_code=503, detail="Recorded evaluation evidence is unavailable") from None


@app.post("/project-slots")
def project_original_slots(body: ProjectionRequest):
    try:
        return {"slots": project_slots(body)}
    except UnsupportedNormalizationRuntime:
        logger.warning("Original-text slot mapping requires the supported normalization runtime")
        raise HTTPException(status_code=503, detail="Original-text offset mapping is unavailable") from None


@app.get("/health", response_model=HealthResponse)
def health(request: Request):
    service = getattr(request.app.state, "inference", None)
    if service is None:
        if getattr(request.app.state, "parser", None) is not None:
            return HealthResponse(status="degraded", device="AraBERT unavailable")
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
            if model == "arabert" and getattr(request.app.state, "inference", None) is None:
                raise FileNotFoundError
            prediction = PredictionResponse(**parser.parse(normalized, model))
            if prediction.normalized_text != normalized:
                raise ValueError("Model returned inconsistent normalized text")
        except FileNotFoundError:
            error = ModelError(code="unavailable", message="Model assets unavailable")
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
