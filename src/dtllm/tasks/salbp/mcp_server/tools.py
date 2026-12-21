"""Описания инструментов MCP-сервера SALBP-1: имя, вид, описание, JSON Schema аргументов."""

from dataclasses import dataclass
from typing import Any

MAX_PAGE = 200
DEFAULT_PAGE = 100

_NO_ARGS: dict[str, Any] = {"type": "object", "properties": {}, "additionalProperties": False}
_PAGE_PROPS: dict[str, Any] = {
    "offset": {"type": "integer", "minimum": 0, "description": "Сколько элементов пропустить (по умолчанию 0)."},
    "limit": {"type": "integer", "minimum": 1, "maximum": MAX_PAGE,
              "description": f"Размер страницы, не более {MAX_PAGE} (по умолчанию {DEFAULT_PAGE})."},
}
_INT_MAP: dict[str, Any] = {"type": "object", "additionalProperties": {"type": "integer", "minimum": 1}}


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
            "Сводка: число задач и рёбер, время такта, суммарное время задач, источники и стоки, "
            "постановка и ограничения, бюджет.", _NO_ARGS),
    ToolDef("list_tasks", "read",
            "Список задач страницами с фильтрами (источники/стоки, диапазон времени задачи).",
            _obj({
                "only": {"type": "string", "enum": ["source", "sink"],
                         "description": "Только источники (нет предшественников) или только стоки (нет преемников)."},
                "min_time": {"type": "integer", "description": "Нижняя граница времени задачи."},
                "max_time": {"type": "integer", "description": "Верхняя граница времени задачи."},
                **_PAGE_PROPS,
            }), graph_only=True),
    ToolDef("get_task", "read",
            "Задача по id: время, непосредственные предшественники и преемники, число всех предшественников и "
            "преемников, производные величины (earliest_station, positional_weight).",
            _obj({"id": {"type": "integer"}}, ["id"]), graph_only=True),
    ToolDef("get_neighbors", "read", "Непосредственные предшественники и преемники задачи.",
            _obj({"id": {"type": "integer"}}, ["id"]), graph_only=True),
    ToolDef("get_subgraph", "read",
            "Подграф вокруг задачи: узлы на расстоянии до depth (не более 3) по рёбрам в обе стороны, их времена "
            "и рёбра между ними.",
            _obj({
                "id": {"type": "integer"},
                "depth": {"type": "integer", "minimum": 1, "maximum": 3, "description": "Радиус, 1..3 (по умолчанию 1)."},
                "limit": {"type": "integer", "minimum": 1, "maximum": MAX_PAGE,
                          "description": f"Максимум узлов, не более {MAX_PAGE} (по умолчанию 50)."},
            }, ["id"]), graph_only=True),
    ToolDef("get_instance", "read",
            "Плоский JSON всего экземпляра страницами: сначала все задачи (type=task), затем все рёбра (type=edge).",
            _obj(dict(_PAGE_PROPS)), flat_only=True),
    ToolDef("get_current", "read",
            "Рабочее решение (станция каждой задачи) страницами. Старт рабочего решения: по одной задаче на "
            "станцию в порядке, согласованном с предшествованием.",
            _obj(dict(_PAGE_PROPS))),
    ToolDef("reset", "read", "Вернуть рабочее решение к общему старту (бюджет не списывается).", _NO_ARGS),
    ToolDef("best_so_far", "read",
            "Лучшее из оценённых допустимых решений (id; число станций при включённой обратной связи).", _NO_ARGS),
    ToolDef("evaluate", "evaluate",
            "Оценить полное назначение: assignment = {id задачи: номер станции (целое >= 1)} для ВСЕХ задач. "
            "Списывает 1 из бюджета, в том числе недопустимое решение и неверные аргументы. "
            "Оценённое решение становится рабочим.",
            _obj({"assignment": dict(_INT_MAP)}, ["assignment"])),
    ToolDef("evaluate_patch", "evaluate",
            "Оценить рабочее решение с изменениями: changes = {id задачи: новая станция}. Списывает 1 из "
            "бюджета; результат становится рабочим решением.",
            _obj({"changes": {"type": "object", "minProperties": 1, "additionalProperties": {"type": "integer"}}},
                 ["changes"])),
    ToolDef("submit", "finish",
            "Сдать итоговое решение по id: только уже оценённое допустимое. После сдачи эпизод закрыт.",
            _obj({"solution_id": {"type": "string"}}, ["solution_id"])),
)


def tool_defs(tools_mode: str) -> list[ToolDef]:
    if tools_mode not in ("graph", "flat"):
        raise ValueError(f"--tools: graph или flat, получено {tools_mode!r}.")
    return [t for t in ALL_TOOLS if not (t.graph_only and tools_mode == "flat")
            and not (t.flat_only and tools_mode == "graph")]
