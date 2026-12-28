"""Request and response models for experimental inference."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.data.validate_dataset import IntentType, SlotType


DISCLAIMER = (
    "Experimental weak-label model; predictions are not human-verified "
    "and the backend is not production-ready."
)


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    text: str = Field(min_length=1, max_length=1500)

    @field_validator("text")
    @classmethod
    def text_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Text must not be blank")
        return value


class PredictedSlot(BaseModel):
    name: SlotType
    value: str
    start: int = Field(ge=0)
    end: int = Field(gt=0)


class PredictionResponse(BaseModel):
    normalized_text: str
    intent: IntentType
    slots: list[PredictedSlot]
    disclaimer: str = DISCLAIMER


class HealthResponse(BaseModel):
    status: str
    device: str
    disclaimer: str = DISCLAIMER


class ComparisonRequest(PredictionRequest):
    model: Literal["arabert", "qwen", "both"]


class ModelError(BaseModel):
    code: Literal["invalid_input", "unavailable", "invalid_response", "inference_failed"]
    message: str


class ModelResult(BaseModel):
    model: Literal["arabert", "qwen"]
    status: Literal["success", "error"]
    latency_ms: float = Field(ge=0)
    prediction: PredictionResponse | None
    error: ModelError | None

    @model_validator(mode="after")
    def validate_status(self):
        if self.status == "success" and (self.prediction is None or self.error is not None):
            raise ValueError("Successful results require a prediction and no error")
        if self.status == "error" and (self.error is None or self.prediction is not None):
            raise ValueError("Failed results require an error and no prediction")
        return self


class ComparisonResponse(BaseModel):
    normalized_text: str
    results: list[ModelResult]
    disclaimer: str = DISCLAIMER
