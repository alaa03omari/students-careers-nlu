"""Conservative display-only mapping from V1 normalized slots to source text."""

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.api.schemas import PredictedSlot
from src.data.normalization import normalize_text
from src.data.v2_normalization import (
    MappingStatus,
    normalize_with_offsets,
    normalized_span_to_original,
)


class ProjectionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=50000)
    normalized_text: str = Field(min_length=1, max_length=50000)
    slots: list[PredictedSlot]

    @model_validator(mode="after")
    def validate_spans(self):
        if normalize_text(self.text) != self.normalized_text:
            raise ValueError("Normalized text does not match the original text")
        for slot in self.slots:
            if (slot.end > len(self.normalized_text) or slot.start >= slot.end
                    or self.normalized_text[slot.start:slot.end] != slot.value):
                raise ValueError("Slot does not match normalized text")
        return self


def project_slots(body: ProjectionRequest) -> list[dict]:
    mapping = normalize_with_offsets(body.text)
    output = []
    for slot in body.slots:
        projected = None
        if mapping.normalized_text == body.normalized_text:
            result = normalized_span_to_original(mapping, slot.start, slot.end)
            if result.status is MappingStatus.MAPPED and result.original_span is not None:
                start, end = result.original_span
                original_value = body.text[start:end]
                if normalize_text(original_value) == slot.value:
                    projected = {"start": start, "end": end, "value": original_value}
        output.append(projected)
    return output
