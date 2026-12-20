"""Интерфейс модели агента и подставная реализация для прогонов без API."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class AgentReply:
    """Один ответ модели: вызов инструмента (tool=None — нераспознанный ответ)."""

    tool: str | None
    arguments: Mapping[str, Any] = field(default_factory=dict)
    raw: str = ""
    tokens: int = 0


class AgentModel(Protocol):
    def respond(
        self, history: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None,
    ) -> AgentReply: ...


class ScriptedStub:
    """Подставная модель: отдаёт заранее заданные ответы по очереди.

    Когда сценарий исчерпан, завершает эпизод вызовом finish. Позволяет
    детерминированно покрыть цикл без API-ключа: ошибки инструментов,
    недопустимые решения, улучшения и остановку по бюджету.
    """

    def __init__(self, replies: Sequence[AgentReply]) -> None:
        self._replies = list(replies)

    def respond(
        self, history: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None,
    ) -> AgentReply:
        if not self._replies:
            return AgentReply("finish")
        return self._replies.pop(0)
