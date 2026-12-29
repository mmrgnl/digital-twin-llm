"""Единый интерфейс простых методов C и маленькие сетки параметров (не больше 6 настроек на метод)."""

from itertools import product
from random import Random
from time import perf_counter

from ..model.instance import Instance
from ..model.nursing import Patients
from ..model.start import start_plan
from . import methods
from .budgeted import BudgetedEvaluator, MethodResult

METHODS = {
    "random_greedy": methods.random_greedy,
    "local_search": methods.local_search,
    "simulated_annealing": methods.simulated_annealing,
    "random_search": methods.random_search,
}
METHOD_NAMES: tuple[str, ...] = tuple(METHODS)


def _grid(**axes) -> list[dict]:
    return [dict(zip(axes, values, strict=True)) for values in product(*axes.values())]


# урезано по времени настройки: около секунды на оценку задачи с 3 палатами
GRIDS: dict[str, list[dict]] = {
    "random_greedy": _grid(skip_prob=(0.0, 0.2)),
    "local_search": _grid(sample=(1, 4, 8)),
    "simulated_annealing": _grid(t0=(0.01, 0.05, 0.2)),
    "random_search": _grid(skip_prob=(0.0, 0.3)),
}


def run_method(instance: Instance, method: str, budget: int = 30, *, seed: int = 0, params: dict | None = None,
               key: str = "", start: Patients | None = None, cache: dict | None = None) -> MethodResult:
    """Запуск метода. Детерминирован по (экземпляр, key, метод, параметры, seed). key: id единицы."""
    if method not in METHODS:
        raise ValueError(f"неизвестный метод: {method!r}; допустимы {list(METHODS)}")
    params = dict(params or {})
    started = perf_counter()
    ev = BudgetedEvaluator(instance, budget, start_plan(instance) if start is None else start, cache)
    METHODS[method](ev, Random(f"{method}:{key}:{seed}"), **params)
    return MethodResult(method, params, seed, budget, ev.used, ev.start_cost, ev.best_cost, ev.best_plan,
                        ev.history, ev.unproven, perf_counter() - started)
