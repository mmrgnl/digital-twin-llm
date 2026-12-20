"""Параметры простых методов: по одному dataclass на метод, у каждого версия.

Версия меняется при любом изменении поведения метода при тех же значениях полей. Значения по
умолчанию задают метод «до настройки»; настроенные значения выбирает `baselines_tune` и
записывает в `selected_params.json` прогона настройки.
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
class SingleParams(MethodParams):
    """Жадный спуск по одиночным сдвигам (без параметров)."""


@dataclass(frozen=True)
class BlockParams(MethodParams):
    """Жадный спуск по сдвигам вдоль дуги (без параметров)."""


@dataclass(frozen=True)
class RandomBlockParams(MethodParams):
    restart_patience: int = 50
    block_size: int = 2


@dataclass(frozen=True)
class RandomSearchParams(MethodParams):
    """patch_size: сколько стадий меняет случайный патч; full_prob: доля полностью случайных решений."""
    patch_size: int = 2
    full_prob: float = 0.1


@dataclass(frozen=True)
class CoordinateDescentParams(MethodParams):
    """n_starts: число стартов (бюджет делится поровну); step_frac: начальный шаг как доля диапазона;
    order: порядок координат (coef: по убыванию коэффициента, random: случайный на каждом проходе)."""
    n_starts: int = 1
    step_frac: float = 0.25
    order: str = "coef"


@dataclass(frozen=True)
class AnnealingParams(MethodParams):
    """t0, t_final: начальная и конечная относительная температура (геометрическое охлаждение по
    числу оценок); step_frac: максимальный шаг как доля диапазона."""
    t0: float = 0.01
    t_final: float = 0.0001
    step_frac: float = 0.1


@dataclass(frozen=True)
class SimpleRulesParams(MethodParams):
    """rules: какие правила оценить, в порядке очереди: zero (все S = 0 с ремонтом),
    sinks_only (запас только у стоков)."""
    rules: tuple[str, ...] = ("zero", "sinks_only")


@dataclass(frozen=True)
class PolishParams(MethodParams):
    """Покоординатный спуск из решения уровня Moncayo (поля как у CoordinateDescentParams, один старт)."""
    step_frac: float = 0.05
    order: str = "coef"


@dataclass(frozen=True)
class RelaxationParams(MethodParams):
    """n_starts: число стартов релаксации (первый из них общий старт); solver: slsqp | trust-constr | slp |
    auto; delta: сглаживание sqrt(tau + delta); rounding: варианты округления."""
    n_starts: int = 3
    solver: str = "auto"
    delta: float = 1e-3
    rounding: tuple[str, ...] = ("nearest", "tau_down")
    max_iter: int = 100


PARAMS: dict[str, type[MethodParams]] = {
    "single": SingleParams,
    "block": BlockParams,
    "random_block": RandomBlockParams,
    "random_search": RandomSearchParams,
    "coordinate_descent": CoordinateDescentParams,
    "simulated_annealing": AnnealingParams,
    "simple_rules": SimpleRulesParams,
    "moncayo_polish": PolishParams,
    "relaxation_round": RelaxationParams,
}
METHOD_NAMES: tuple[str, ...] = tuple(PARAMS)
# Методы, которым нужен посев (остальные детерминированы без seed).
STOCHASTIC = frozenset({"random_block", "random_search", "coordinate_descent", "simulated_annealing", "relaxation_round"})
# Метод получает информацию, недоступную агенту: не участвует в выборе «лучшего простого метода» для H3.
PRIVILEGED = frozenset({"moncayo_polish"})
