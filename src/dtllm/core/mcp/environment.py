"""`McpEnvironment`: протокол среды каркаса поверх MCP-сервера задачи (stdio).

Каркас (`core.harness`) и адаптеры моделей работают со средой, не зная, что за ней стоит
MCP-сервер. Список инструментов и их вид (`read` / `evaluate` / `finish`) берутся у сервера
(`_meta`, либо `kinds` из конфигурации задачи). Серверный инструмент вида `finish` показывается
агенту под именем `finish` (требование каркаса) с теми же аргументами; его вызов выполняет
`finalize`, который каркас вызывает перед остановкой. Ошибка сервера при завершении
возвращается агенту как ошибка инструмента, эпизод продолжается.
"""

from collections.abc import Mapping
from typing import Any

from dtllm.core.environment import ToolError, ToolSpec

from .client import ServerCommand, SyncMcpClient, ToolInfo, tool_kind

FINISH_NAME = "finish"


class McpEnvironment:
    def __init__(
        self,
        command: ServerCommand | list[str],
        *,
        task_id: str,
        prompt_version: str,
        system_prompt: str,
        brief: Mapping[str, Any] | None = None,
        kinds: Mapping[str, str] | None = None,
        best_tool: str | None = None,
        best_score_key: str = "cost",
    ) -> None:
        if not isinstance(command, ServerCommand):
            command = ServerCommand(tuple(command))
        self._client = SyncMcpClient(command)
        self._task_id = task_id
        self._prompt_version = prompt_version
        self._system_prompt = system_prompt
        self._brief = dict(brief or {})
        self._kinds = dict(kinds) if kinds is not None else None
        self._best_tool = best_tool
        self._best_score_key = best_score_key
        self._specs: list[ToolSpec] | None = None
        self._server_names: dict[str, str] = {}
        self._finish_server_name: str | None = None
        self._finished: dict[str, Any] | None = None
        self._best_snapshot: tuple[float | None, dict[str, Any] | None] | None = None

    # --- жизненный цикл ---
    def open(self) -> "McpEnvironment":
        self._client.start()
        return self

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "McpEnvironment":
        return self.open()

    def __exit__(self, *exc: object) -> None:
        self.close()

    # --- протокол среды ---
    @property
    def task_id(self) -> str:
        return self._task_id

    @property
    def prompt_version(self) -> str:
        return self._prompt_version

    def system_prompt(self) -> str:
        return self._system_prompt

    def brief(self) -> dict[str, Any]:
        return dict(self._brief)

    def _load_specs(self) -> list[ToolSpec]:
        self._client.start()
        specs: list[ToolSpec] = []
        for info in self._client.list_tools():
            kind = tool_kind(info, self._kinds)
            name = info.name
            if kind == "finish":
                if self._finish_server_name is not None:
                    raise ValueError("Сервер объявил более одного инструмента вида finish.")
                self._finish_server_name = info.name
                name = FINISH_NAME
            self._server_names[name] = info.name
            specs.append(ToolSpec(name, _describe(info), dict(info.input_schema), kind))
        if self._finish_server_name is None:
            raise ValueError("Сервер не объявил инструмент вида finish.")
        return specs

    def tool_specs(self) -> list[ToolSpec]:
        if self._specs is None:
            self._specs = self._load_specs()
        return list(self._specs)

    def call(self, name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        self.tool_specs()
        server_name = self._server_names.get(name)
        if server_name is None:
            raise ToolError(f"Неизвестный инструмент: {name}.")
        result = self._client.call(server_name, dict(arguments))
        if result.is_error:
            raise ToolError(result.text)
        return result.data if isinstance(result.data, dict) else {"result": result.data}

    def finalize(self, arguments: Mapping[str, Any]) -> None:
        """Вызвать серверный инструмент завершения (каркас зовёт его при `finish`)."""
        self.tool_specs()
        assert self._finish_server_name is not None
        self._best_snapshot = self._query_best()  # после завершения сервер может быть закрыт для чтения
        result = self._client.call(self._finish_server_name, dict(arguments))
        if result.is_error:
            self._best_snapshot = None
            raise ToolError(result.text)
        self._finished = result.data if isinstance(result.data, dict) else {"result": result.data}

    def _query_best(self) -> tuple[float | None, dict[str, Any] | None]:
        if self._best_tool is None:
            return None, None
        result = self._client.call(self._best_tool, {})
        if result.is_error or not isinstance(result.data, dict):
            return None, None
        score = result.data.get(self._best_score_key)
        return (float(score) if isinstance(score, (int, float)) else None), result.data

    def best(self) -> tuple[float | None, dict[str, Any] | None]:
        if self._best_snapshot is not None:
            return self._best_snapshot
        self.tool_specs()
        return self._query_best()


def _describe(info: ToolInfo) -> str:
    return info.description
