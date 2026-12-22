"""Описания инструментов MCP-сервера IHTC: имя, вид, описание, JSON Schema аргументов."""

from dataclasses import dataclass
from typing import Any


def _obj(properties: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": required or [],
            "additionalProperties": False}


_NO_ARGS = _obj({})
_CHANGE = _obj({
    "patient": {"type": "string", "description": "id пациента."},
    "day": {"type": "integer", "minimum": 0, "description": "День приёма и операции (с 0)."},
    "room": {"type": "string", "description": "id палаты."},
    "theater": {"type": "string", "description": "id операционной."},
    "skip": {"type": "boolean", "description": "true: не принимать пациента (без day, room, theater)."},
}, ["patient"])


@dataclass(frozen=True)
class ToolDef:
    name: str
    kind: str  # read | evaluate | finish
    description: str
    schema: dict[str, Any]


TOOLS: tuple[ToolDef, ...] = (
    ToolDef("get_problem", "read",
            "Вся задача таблицами: дни, смены, веса, палаты, операционные и хирурги по дням, жильцы, пациенты, "
            "правила, общий старт с его стоимостью, бюджет. Одного вызова достаточно.", _NO_ARGS),
    ToolDef("get_nurses", "read",
            "График и квалификация медсестёр (их расставляет программа; нужен редко).", _NO_ARGS),
    ToolDef("get_plan", "read",
            "Решение целиком: назначения пациентов, стоимость с разложением (или нарушения), загрузка палат, "
            "операционных и хирургов по дням.",
            _obj({"which": {"type": "string",
                            "description": "current (последнее оценённое) | best (по умолчанию) | start | id решения."}})),
    ToolDef("history", "read", "Оценённые решения: id, допустимо ли, стоимость.", _NO_ARGS),
    ToolDef("evaluate", "evaluate",
            "Оценить решение base с изменениями по пациентам. Пропущенные в изменении day, room, theater берутся "
            "из base. Медсестёр расставляет программа. Списывает 1 из бюджета, в том числе при неверных "
            "аргументах.",
            _obj({
                "base": {"type": "string",
                         "description": "От чего отсчитывать: best (по умолчанию) | current | start | id решения."},
                "changes": {"type": "array", "minItems": 1, "items": _CHANGE,
                            "description": "Изменения; чтобы задать весь план, перечисли всех пациентов."},
            }, ["changes"])),
    ToolDef("submit", "finish",
            "Сдать решение по id (start или уже оценённое допустимое). После сдачи эпизод закрыт.",
            _obj({"solution_id": {"type": "string"}}, ["solution_id"])),
)

MAX_BATCH = 10

# Показывается только при `--batch`.
BATCH_TOOL = ToolDef(
    "evaluate_batch", "evaluate",
    "Оценить сразу несколько вариантов изменений одной и той же base. Каждый кандидат это список changes, как у "
    "evaluate, и списывает 1 из бюджета (в том числе неверный); если кандидатов больше остатка, оцениваются "
    "первые. Ответ: по каждому стоимость или нарушения, для лучшего допустимого разложение и источники штрафа.",
    _obj({
        "base": {"type": "string",
                 "description": "От чего отсчитывать всех кандидатов: best (по умолчанию) | current | start | id решения."},
        "candidates": {"type": "array", "minItems": 1, "maxItems": MAX_BATCH,
                       "items": {"type": "array", "minItems": 1, "items": _CHANGE},
                       "description": "Список кандидатов; каждый это список изменений."},
    }, ["candidates"]),
)
