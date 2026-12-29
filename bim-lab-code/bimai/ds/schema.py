"""Контракт датасета намерений NormaBIM (гл. 17). Им пользуются гл. 18, 19, 20–21, 22 и Capstone.

Строка `bimai/data/intents/intents.jsonl`:
    {"id": "hand-0007", "text": "...", "intent": "load_calculation", "split": "test", "source": "hand"}
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

# Порядок важен: индекс в этом кортеже — целочисленная метка (label id) для PyTorch и HF (гл. 18–19).
INTENTS: tuple[str, ...] = (
    "norms_question",         # вопрос, что говорит норма: значение, правило, формула, расценка из справочника
    "design_request",         # запрос на проектирование конкретного здания
    "load_calculation",       # посчитать нагрузки / проверить фундамент, элемент для заданных данных
    "estimate_request",       # посчитать стоимость: смета объекта или заданного объёма работ
    "documentation_request",  # состав разделов проектной документации, что должно быть в разделе
    "out_of_scope",           # всё, что не относится к проектированию по нормам
)
SPLITS: tuple[str, ...] = ("train", "val", "test")
SOURCES: tuple[str, ...] = ("template", "corpus", "hand")

LABEL2ID: dict[str, int] = {name: i for i, name in enumerate(INTENTS)}
ID2LABEL: dict[int, str] = {i: name for name, i in LABEL2ID.items()}

Intent = Literal["norms_question", "design_request", "load_calculation", "estimate_request",
                 "documentation_request", "out_of_scope"]


class IntentRecord(BaseModel):
    """Одна строка датасета. extra='forbid': лишнее поле — ошибка, а не тихий мусор."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=3, pattern=r"^[a-z]+-[a-z0-9-]+$")
    text: str = Field(min_length=2, max_length=500)
    intent: Intent
    split: Literal["train", "val", "test"]
    source: Literal["template", "corpus", "hand"]

    @field_validator("text")
    @classmethod
    def _no_edge_spaces(cls, v: str) -> str:
        if v != v.strip():
            raise ValueError("пробелы по краям текста")
        return v
