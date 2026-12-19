"""Isolated code-switching experiment; not connected to dataset generation."""

import json
from typing import NamedTuple

from pydantic import BaseModel, ConfigDict, Field

from .synthetic import GeneratedItem, _ollama_json, _to_record
from src.data.validate_dataset import DatasetRecord


class IntentBank(NamedTuple):
    frames: tuple[str, ...]
    phrases: tuple[str, ...]
    entities: tuple[tuple[str, ...], ...]
    slot_name: str
    comparison_type: str | None = None


BANKS = {
    "ask_salary": IntentBank(
        (
            "قديش {phrase} لشغل {first}؟",
            "بدي أعرف عن {phrase} لو اشتغلت {first}، شو ممكن أتوقع؟",
            "كيف بكون {phrase} بشغل {first}؟",
        ),
        ("salary range", "starting salary", "monthly salary"),
        (("ممرض",), ("مهندس برمجيات",), ("محاسب",)),
        "job_title",
    ),
    "ask_job_requirements": IntentBank(
        (
            "شو {phrase} لشغل {first}؟",
            "بدي أعرف {phrase} لو حاب أشتغل {first}، شو لازم؟",
            "كيف بقدر أعرف عن {phrase} لشغل {first}؟",
        ),
        ("job requirements", "required skills", "required qualifications"),
        (("ممرض",), ("مهندس برمجيات",), ("محاسب",)),
        "job_title",
    ),
    "ask_major_courses": IntentBank(
        (
            "شو {phrase} بتخصص {first}؟",
            "بدي أعرف عن {phrase} بتخصص {first}، كيف بلاقيها؟",
            "كيف بقدر أشوف {phrase} لتخصص {first}؟",
        ),
        ("core courses", "study plan", "course content"),
        (("المحاسبة",), ("هندسة البرمجيات",), ("التمريض",)),
        "major",
    ),
    "ask_tuition_fees": IntentBank(
        (
            "قديش {phrase} بتخصص {first}؟",
            "بدي أعرف عن {phrase} لتخصص {first}، كيف بحسبها؟",
            "كيف بقدر أعرف {phrase} لدراسة {first}؟",
        ),
        ("tuition fees", "study costs", "semester fees"),
        (("المحاسبة",), ("هندسة البرمجيات",), ("التمريض",)),
        "major",
    ),
    "compare_paths": IntentBank(
        (
            "شو الفرق بين شغل {first} و{second} من ناحية {phrase}؟",
            "بدي أقارن بين شغل {first} و{second} من حيث {phrase}، شو الفرق؟",
            "من ناحية {phrase}، شو الفرق بين شغل {first} و{second}؟",
        ),
        ("career opportunities", "job market", "salary expectations"),
        (("ممرض", "محاسب"), ("مهندس برمجيات", "معلم"), ("محاسب", "مصمم جرافيك")),
        "job_title",
        "job_job",
    ),
}


class Selection(BaseModel):
    frame: int = Field(ge=0, le=2)
    phrase: int = Field(ge=0, le=2)
    entities: int = Field(ge=0, le=2)
    model_config = ConfigDict(extra="forbid")


def select_variant(intent: str, model: str, seed: int, previous: list[Selection]) -> Selection:
    bank = BANKS[intent]
    payload = {
        "intent": intent,
        "frames": list(bank.frames),
        "phrases": list(bank.phrases),
        "entities": [list(group) for group in bank.entities],
        "previous_selections": [item.model_dump() for item in previous],
    }
    response = _ollama_json(
        model,
        [
            {"role": "system", "content": (
                "Choose zero-based indices for a natural, context-appropriate Jordanian Arabic-English "
                "question. Return only the selected indices as JSON. Choose a different combination "
                "from previous selections; do not generate or modify text."
            )},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        Selection.model_json_schema(),
        seed,
        0.7,
    )
    return Selection.model_validate(response)


def render_variant(intent: str, selection: Selection, index: int) -> DatasetRecord:
    bank = BANKS[intent]
    entities = bank.entities[selection.entities]
    text = bank.frames[selection.frame].format(
        first=entities[0],
        second=entities[1] if len(entities) == 2 else "",
        phrase=bank.phrases[selection.phrase],
    )
    task = {
        "intent": intent,
        "language": "code_switching",
        "comparison_type": bank.comparison_type,
        "count": 1,
    }
    item = GeneratedItem(
        text=text,
        intent=intent,
        language="code_switching",
        slots=[{"name": bank.slot_name, "value": entity} for entity in entities],
    )
    return _to_record(item, task, index)
