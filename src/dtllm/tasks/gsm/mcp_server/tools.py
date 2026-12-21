"""Описания инструментов MCP-сервера цепей: имя, вид, описание, JSON Schema аргументов."""

from dataclasses import dataclass, replace
from typing import Any

MAX_PAGE = 200
DEFAULT_PAGE = 100

_NO_ARGS: dict[str, Any] = {"type": "object", "properties": {}, "additionalProperties": False}
_PAGE_PROPS: dict[str, Any] = {
    "offset": {"type": "integer", "minimum": 0, "description": "Сколько элементов пропустить (по умолчанию 0)."},
    "limit": {"type": "integer", "minimum": 1, "maximum": MAX_PAGE,
              "description": f"Размер страницы, не более {MAX_PAGE} (по умолчанию {DEFAULT_PAGE})."},
}
_INT_MAP: dict[str, Any] = {"type": "object", "additionalProperties": {"type": "integer"}}


def _obj(properties: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": required or [],
            "additionalProperties": False}


@dataclass(frozen=True)
class ToolDef:
    name: str
    kind: str  # read | evaluate | finish
    description: str
    schema: dict[str, Any]
    graph_only: bool = False
    flat_only: bool = False


ALL_TOOLS: tuple[ToolDef, ...] = (
    ToolDef("get_summary", "read",
            "Сводка: число стадий и дуг, источники и стоки, описание модели и ограничений, бюджет.",
            _NO_ARGS),
    ToolDef("list_stages", "read",
            "Список стадий страницами с фильтрами (источники/стоки, глубина rel_depth, префикс id).",
            _obj({
                "only": {"type": "string", "enum": ["source", "sink"],
                         "description": "Только источники (нет предшественников) или только стоки (нет преемников)."},
                "min_depth": {"type": "integer", "description": "Нижняя граница rel_depth."},
                "max_depth": {"type": "integer", "description": "Верхняя граница rel_depth."},
                "id_prefix": {"type": "string", "description": "Префикс id стадии."},
                **_PAGE_PROPS,
            }), graph_only=True),
    ToolDef("get_stage", "read",
            "Стадия по id: сырые параметры, производные величины (max_time, coef), допустимые диапазоны S и SI.",
            _obj({"id": {"type": "string"}}, ["id"]), graph_only=True),
    ToolDef("get_neighbors", "read", "Предшественники и преемники стадии.",
            _obj({"id": {"type": "string"}}, ["id"]), graph_only=True),
    ToolDef("get_subgraph", "read",
            "Подграф вокруг стадии: узлы на расстоянии до depth (не более 3) по дугам в обе стороны и дуги между ними.",
            _obj({
                "id": {"type": "string"},
                "depth": {"type": "integer", "minimum": 1, "maximum": 3, "description": "Радиус, 1..3 (по умолчанию 1)."},
                "limit": {"type": "integer", "minimum": 1, "maximum": MAX_PAGE,
                          "description": f"Максимум узлов, не более {MAX_PAGE} (по умолчанию 50)."},
            }, ["id"]), graph_only=True),
    ToolDef("get_instance", "read",
            "Плоский JSON всего экземпляра страницами: сначала все стадии (type=stage), затем все дуги (type=arc).",
            _obj(dict(_PAGE_PROPS)), flat_only=True),
    ToolDef("get_current", "read",
            "Рабочее решение (S и SI всех стадий) страницами. Старт рабочего решения — общий старт.",
            _obj(dict(_PAGE_PROPS))),
    ToolDef("reset", "read", "Вернуть рабочее решение к общему старту (бюджет не списывается).", _NO_ARGS),
    ToolDef("best_so_far", "read",
            "Лучшее из оценённых допустимых решений (id; стоимость при включённой обратной связи).",
            _NO_ARGS),
    ToolDef("evaluate", "evaluate",
            "Оценить полное решение: S и SI для всех стадий (целые). Списывает 1 из бюджета, в том числе "
            "недопустимое решение и неверные аргументы. Оценённое решение становится рабочим.",
            _obj({"S": dict(_INT_MAP), "SI": dict(_INT_MAP)}, ["S", "SI"])),
    ToolDef("evaluate_patch", "evaluate",
            "Оценить рабочее решение с изменениями: changes = {id стадии: {\"S\": int, \"SI\": int}} "
            "(достаточно одного из ключей). Списывает 1 из бюджета; результат становится рабочим решением.",
            _obj({"changes": {"type": "object", "minProperties": 1, "additionalProperties": _obj({
                "S": {"type": "integer"}, "SI": {"type": "integer"},
            })}}, ["changes"])),
    ToolDef("submit", "finish",
            "Сдать итоговое решение по id: только уже оценённое допустимое. После сдачи эпизод закрыт.",
            _obj({"solution_id": {"type": "string"}}, ["solution_id"])),
)


COST_INFO_MODES = ("full", "form", "hidden")

# Описания инструментов при скрытой стоимости (A-v2): ничего не говорят о формуле и коэффициентах.
_HIDDEN_DESCRIPTIONS: dict[str, str] = {
    "get_summary": "Сводка: число стадий и дуг, источники и стоки, постановка и ограничения, бюджет.",
    "get_stage": "Стадия по id: время стадии T, срок max_service_time, max_time, допустимые диапазоны S и SI.",
}


def tool_defs(tools_mode: str, cost_info: str = "full") -> list[ToolDef]:
    if tools_mode not in ("graph", "flat"):
        raise ValueError(f"--tools: graph или flat, получено {tools_mode!r}.")
    if cost_info not in COST_INFO_MODES:
        raise ValueError(f"--cost-info: full, form или hidden, получено {cost_info!r}.")
    defs = [t for t in ALL_TOOLS if not (t.graph_only and tools_mode == "flat")
            and not (t.flat_only and tools_mode == "graph")]
    if cost_info == "full":
        return defs
    return [replace(t, description=_HIDDEN_DESCRIPTIONS.get(t.name, t.description)) for t in defs]
