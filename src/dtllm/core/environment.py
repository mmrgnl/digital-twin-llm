"""Протокол среды задачи для каркаса агента.

Каркас (`dtllm.core.harness`) работает только с этим протоколом. Среда сама даёт системный
промпт, список инструментов и исполняет вызовы. Вид инструмента определяет, какой счётчик
бюджета он списывает:

- `evaluate`: вызов оценщика (бюджет `max_evaluations`). Списывается каждый вызов, в том
  числе недопустимое решение и неверные аргументы;
- `read`: чтение описания задачи (бюджет `max_reads`);
- `finish`: завершение эпизода; среде не передаётся.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, Protocol

type ToolKind = Literal["read", "evaluate", "finish"]
TOOL_KINDS: tuple[str, ...] = ("read", "evaluate", "finish")


class ToolError(ValueError):
    """Ошибка вызова инструмента (неверные аргументы и т. п.): агент получает текст ошибки."""


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: Mapping[str, Any]  # JSON Schema объекта аргументов
    kind: ToolKind

    def __post_init__(self) -> None:
        if self.kind not in TOOL_KINDS:
            raise ValueError(f"Неизвестный вид инструмента: {self.kind!r}.")

    def to_openai(self) -> dict[str, Any]:
        """Описание в формате function calling (OpenAI-совместимые API)."""
        return {"type": "function", "function": {
            "name": self.name, "description": self.description, "parameters": dict(self.parameters),
        }}


def openai_tools(specs: list[ToolSpec]) -> list[dict[str, Any]]:
    return [spec.to_openai() for spec in specs]


class Environment(Protocol):
    """Среда одной задачи: описание, инструменты, оценка решений, лучшее решение."""

    @property
    def task_id(self) -> str: ...

    @property
    def prompt_version(self) -> str: ...

    def system_prompt(self) -> str:
        """Системный промпт каркаса для этой задачи (без чисел и имён конкретных экземпляров)."""
        ...

    def brief(self) -> dict[str, Any]:
        """Короткая сводка для первого сообщения агенту (без эталона)."""
        ...

    def tool_specs(self) -> list[ToolSpec]:
        """Инструменты, доступные агенту; ровно один с видом `finish`."""
        ...

    def call(self, name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        """Исполнить инструмент. Неверные аргументы: `ToolError`."""
        ...

    def best(self) -> tuple[float | None, dict[str, Any] | None]:
        """Лучшее допустимое решение за эпизод и его оценка (`(None, None)`, если нет)."""
        ...
