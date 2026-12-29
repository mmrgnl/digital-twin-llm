"""Параметры простых методов B: по одному dataclass на метод, у каждого версия.

Версия меняется при любом изменении поведения метода при тех же значениях полей. Значения по умолчанию
задают метод «до настройки»; настроенные значения выбирает `baselines_tune` и записывает в
`selected.json` прогона настройки.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import ClassVar

METHOD_VERSION = "1"


@dataclass(frozen=True)
class MethodParams:
    version: ClassVar[str] = METHOD_VERSION

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict | None):
        data = dict(data or {})
        names = {f.name for f in fields(cls)}
        extra = set(data) - names
        if extra:
            raise ValueError(f"{cls.__name__}: неизвестные параметры {sorted(extra)}")
        return cls(**data)


@dataclass(frozen=True)
class PriorityRulesParams(MethodParams):
    """rules: правила приоритета по порядку очереди; orientations: декодеры (станционный и/или задачный).
    Каждая пара (правило, декодер) стоит 1 оценку; метод детерминирован."""
    rules: tuple[str, ...] = ("positional_weight", "longest_time", "most_successors",
                              "most_immediate_successors", "backward_positional_weight", "earliest_station")
    orientations: tuple[str, ...] = ("station", "task")


@dataclass(frozen=True)
class RandomPriorityParams(MethodParams):
    """Случайные приоритеты: ключ правила (нормированный) плюс шум; K сэмплов.
    rule: ключ; noise: масштаб шума в долях размаха ключа (0 даёт одно и то же решение; большое значение это
    чисто случайный порядок); orientation: декодер."""
    rule: str = "positional_weight"
    noise: float = 0.3
    orientation: str = "station"


@dataclass(frozen=True)
class LocalSearchParams(MethodParams):
    """Локальный спуск по переносам и обменам задач с боковыми шагами.
    start: common (общий старт) | rules (лучшее из первых `n_start_rules` правил приоритета);
    swap_prob: доля обменов среди ходов; focus: вероятность выбрать задачу последней станции;
    patience: число подряд не принятых кандидатов, после которого берётся встряска (перенос случайных
    задач); kick: сколько задач двигать при встряске."""
    start: str = "rules"
    n_start_rules: int = 3
    swap_prob: float = 0.3
    focus: float = 0.5
    patience: int = 40
    kick: int = 3


@dataclass(frozen=True)
class AnnealingParams(MethodParams):
    """Имитация отжига на тех же ходах. Энергия E = m - sum(load^2) / (c * sum(t)) (лексикографически m, затем
    концентрация загрузки). t0, t_final: температура в единицах E (геометрическое охлаждение по числу оценок)."""
    start: str = "rules"
    n_start_rules: int = 3
    swap_prob: float = 0.3
    focus: float = 0.5
    t0: float = 0.05
    t_final: float = 0.001


PARAMS: dict[str, type[MethodParams]] = {
    "priority_rules": PriorityRulesParams,
    "random_priority": RandomPriorityParams,
    "local_search": LocalSearchParams,
    "simulated_annealing": AnnealingParams,
}
METHOD_NAMES: tuple[str, ...] = tuple(PARAMS)
STOCHASTIC = frozenset({"random_priority", "local_search", "simulated_annealing"})
