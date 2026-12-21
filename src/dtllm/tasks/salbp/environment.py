"""Среда семейства B для каркаса: SALBP-1 в процессе (без MCP), протокол `dtllm.core.environment.Environment`.

Тонкая обёртка над `mcp_server.episode.Episode`: те же инструменты, бюджет, обратная связь и правила, что у
MCP-сервера (одна реализация). Серверный инструмент вида `finish` (`submit`) показывается каркасу под именем
`finish`. Брифинг не содержит имён наборов и графов, эталона и нижней границы. Эталон и разбиение среде
недоступны: она получает только экземпляр.

Решение в инструментах: `assignment: {id задачи: станция}` (целые).
"""

from collections.abc import Mapping
from importlib.resources import files
from typing import Any

from dtllm.core.environment import ToolError, ToolSpec

from .canon.load import Instance
from .mcp_server.episode import Episode
from .mcp_server.journal import Journal

PROMPT_VERSION = "salbp-system-v1"
FINISH_NAME = "finish"


def load_prompt() -> str:
    return files("dtllm.tasks.salbp").joinpath("prompts/system_v1.txt").read_text(encoding="utf-8")


class SalbpEnvironment:
    def __init__(self, inst: Instance, *, feedback: bool = True, tools: str = "graph", budget: int = 100,
                 journal: Journal | None = None) -> None:
        self._inst = inst
        self._feedback = feedback
        self._tools = tools
        self._episode = Episode(inst, feedback=feedback, tools=tools, budget=budget, journal=journal)

    @property
    def task_id(self) -> str:
        return f"salbp-{self._inst.instance_id}"

    @property
    def prompt_version(self) -> str:
        return PROMPT_VERSION

    def system_prompt(self) -> str:
        return load_prompt()

    def brief(self) -> dict[str, Any]:
        """Без имён наборов и графов, без эталона и нижней границы."""
        return {"family": "line_balancing", "tools": self._tools,
                "feedback": "on" if self._feedback else "off"}

    def tool_specs(self) -> list[ToolSpec]:
        return [ToolSpec(FINISH_NAME if t.kind == "finish" else t.name, t.description, dict(t.schema), t.kind)
                for t in self._episode.tool_defs]

    def call(self, name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        server_name = "submit" if name == FINISH_NAME else name
        payload, is_error = self._episode.call(server_name, dict(arguments))
        if is_error:
            raise ToolError(payload.get("error", "ошибка инструмента"))
        return payload

    def finalize(self, arguments: Mapping[str, Any]) -> None:
        """Каркас зовёт перед остановкой по `finish`: сдача решения (`ToolError`, если нельзя)."""
        self.call(FINISH_NAME, arguments)

    def best(self) -> tuple[float | None, dict[str, Any] | None]:
        m, assignment = self._episode.best_solution()
        if m is None:
            return None, None
        return float(m), {"assignment": {str(k): v for k, v in sorted(assignment.items())}}
