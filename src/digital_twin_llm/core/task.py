"""Интерфейс среды задачи для каркаса агента и лимиты эпизода.

Каркас (harness) работает только с этим интерфейсом и не знает о конкретных
семействах задач. Реализация для семейства A — `tasks.gsm.environment`.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from typing import Any, Protocol


@dataclass(frozen=True)
class Budget:
    """Отдельные лимиты эпизода; повторные попытки учитываются наравне с удачными."""

    max_evaluations: int = 500
    max_graph_reads: int = 1000
    max_model_calls: int = 100
    max_seconds: float = 600.0
    max_tokens: int | None = None

    def __post_init__(self) -> None:
        for name in ("max_evaluations", "max_graph_reads", "max_model_calls"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} должен быть положительным целым.")
        if not isfinite(self.max_seconds) or self.max_seconds < 0:
            raise ValueError("Лимит времени должен быть конечным и неотрицательным.")
        if self.max_tokens is not None and (type(self.max_tokens) is not int or self.max_tokens <= 0):
            raise ValueError("Лимит токенов должен быть положительным целым или None.")


@dataclass
class Counters:
    evaluations: int = 0
    graph_reads: int = 0
    model_calls: int = 0
    tokens: int = 0


class Environment(Protocol):
    """Среда одной задачи: чтение графа, текущее решение и оценка кандидатов."""

    @property
    def case_id(self) -> str: ...

    def brief(self) -> dict[str, Any]:
        """Короткая сводка для первого сообщения агенту (без эталона)."""
        ...

    def summary(self) -> dict[str, Any]:
        """Плоское описание экземпляра: стадии, параметры, рёбра (без эталона)."""
        ...

    def neighborhood(self, stage_id: str) -> dict[str, Any]:
        """Предшественники (причины) и последователи (последствия) стадии."""
        ...

    def current_solution(self) -> dict[str, Any]:
        """Текущий допустимый план и его стоимость."""
        ...

    def propose(self, stages: Mapping[str, Mapping[str, int]]) -> dict[str, Any]:
        """Оценить кандидата независимым оценщиком; вернуть вердикт."""
        ...

    def best(self) -> tuple[float | None, dict[str, Any] | None]:
        """Лучший допустимый план за эпизод и его стоимость."""
        ...
