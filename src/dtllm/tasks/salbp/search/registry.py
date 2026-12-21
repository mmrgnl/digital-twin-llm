"""Единый интерфейс простых методов B: `run_method(inst, method, budget, ...)`.

Каждый метод получает бюджет K вызовов оценщика, ту же информацию об экземпляре, что агент с обратной
связью, и общий старт (`model.start.common_start`) там, где он нужен. Результат детерминирован по
(экземпляр, метод, параметры, seed). Оценка общего старта списывает бюджет. Метод может не предлагать заведомо
недопустимые ходы (знает постановку), агент же тратит оценки на пробы.
"""

from __future__ import annotations

from random import Random
from time import perf_counter

from dtllm.tasks.salbp.canon.load import Instance

from . import methods
from .budgeted import BudgetedEvaluator, BudgetExhausted, MethodResult
from .params import PARAMS, STOCHASTIC, MethodParams


def make_params(method: str, params: MethodParams | dict | None) -> MethodParams:
    cls = PARAMS.get(method)
    if cls is None:
        raise ValueError(f"неизвестный метод: {method!r}; допустимы {list(PARAMS)}")
    if isinstance(params, cls):
        return params
    if params is None or isinstance(params, dict):
        return cls.from_dict(params)
    raise ValueError(f"параметры метода {method}: ожидается {cls.__name__} или dict")


def run_method(inst: Instance, method: str, budget: int, *, seed: int = 0,
               params: MethodParams | dict | None = None) -> MethodResult:
    """Запуск простого метода с бюджетом K."""
    p = make_params(method, params)
    started = perf_counter()
    ev = BudgetedEvaluator(inst, budget)
    rng = Random(f"{method}:{inst.instance_id}:{seed}")
    try:
        if method == "priority_rules":
            methods.priority_rules(ev, p)
        elif method == "random_priority":
            methods.random_priority(ev, rng, p)
        elif method == "local_search":
            methods.local_search(ev, rng, p)
        elif method == "simulated_annealing":
            methods.simulated_annealing(ev, rng, p)
    except BudgetExhausted:
        pass
    return ev.result(method, p.to_dict(), p.version, seed if method in STOCHASTIC else None, started)
