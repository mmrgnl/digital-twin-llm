"""Лимиты эпизода агента и счётчики расходов."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Budget:
    """Отдельные лимиты эпизода; повторные и неудачные попытки списываются наравне с удачными."""

    max_evaluations: int = 500
    max_reads: int = 1000
    max_model_calls: int = 100
    max_seconds: float = 600.0
    max_tokens: int | None = None

    def __post_init__(self) -> None:
        for name in ("max_evaluations", "max_reads", "max_model_calls"):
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
    reads: int = 0
    model_calls: int = 0
    tokens: int = 0
