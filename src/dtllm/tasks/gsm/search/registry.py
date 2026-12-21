"""Единый интерфейс простых методов: `run_method(chain, method, budget, ...)`.

Каждый метод получает бюджет K вызовов оценщика в заданной модели, тот же общий старт
(`baselines.common_start`) и ту же информацию о цепи, что агент с обратной связью (стоимость
допустимого решения; недопустимое решение метод просто отбрасывает). Результат детерминирован
по (цепь, модель, метод, параметры, seed). Оценка общего старта списывает бюджет.

`moncayo_polish` дополнительно получает `warm` (решение уровня Moncayo): информацию, которой у агента
нет; метод служит верхней планкой и не участвует в выборе «лучшего простого метода» для H3.
`relaxation_round` и `simple_rules` не используют случайность (seed влияет только на случайные
старты релаксации).
"""

from __future__ import annotations

from random import Random
from time import perf_counter

from dtllm.tasks.gsm.baselines import (
    _block_moves,
    _greedy,
    _random_block,
    _single_moves,
    common_start,
)
from dtllm.tasks.gsm.canon.load import Chain

from . import methods
from .budgeted import BudgetedEvaluator, BudgetExhausted, MethodResult
from .params import PARAMS, STOCHASTIC, MethodParams
from .relaxation import relaxation_round
from .structure import to_lists, to_solution


class _LegacyAdapter:
    """Даёт старым методам (`single`, `block`, `random_block`) бюджетируемый оценщик."""

    def __init__(self, ev: BudgetedEvaluator) -> None:
        self.ev = ev
        self.chain = ev.chain
        self.model = ev.model

    def cost(self, plan: dict) -> float | None:
        st = self.ev.st
        S = [plan[i][1] for i in st.ids]
        SI = [plan[i][0] for i in st.ids]
        return self.ev.evaluate(S, SI)


def make_params(method: str, params: MethodParams | dict | None) -> MethodParams:
    cls = PARAMS.get(method)
    if cls is None:
        raise ValueError(f"неизвестный метод: {method!r}; допустимы {list(PARAMS)}")
    if isinstance(params, cls):
        return params
    if params is None or isinstance(params, dict):
        return cls.from_dict(params)
    raise ValueError(f"параметры метода {method}: ожидается {cls.__name__} или dict")


def run_method(chain: Chain, method: str, budget: int, *, model: str = "moncayo", seed: int = 0,
               params: MethodParams | dict | None = None, warm: dict | None = None) -> MethodResult:
    """Запуск простого метода с бюджетом K (см. описание модуля)."""
    p = make_params(method, params)
    started = perf_counter()
    ev = BudgetedEvaluator(chain, model, budget)
    st = ev.st
    start_solution = common_start(chain, model)
    start = to_lists(st, start_solution)
    rng = Random(f"{method}:{chain.chain_id}:{model}:{seed}")
    notes: dict = {}
    if method == "moncayo_polish" and warm is None:
        raise ValueError("moncayo_polish: нужно решение уровня Moncayo (warm).")
    try:
        if method in ("single", "block", "random_block"):
            plan = {i: (start[1][k], start[0][k]) for k, i in enumerate(st.ids)}
            adapter = _LegacyAdapter(ev)
            if method == "single":
                _greedy(adapter, plan, budget - 1, _single_moves)
            elif method == "block":
                _greedy(adapter, plan, budget - 1, _block_moves)
            else:
                _random_block(adapter, plan, budget - 1, seed, p.restart_patience, p.block_size)
        elif method == "random_search":
            methods.random_search(ev, start, rng, p)
        elif method == "coordinate_descent":
            methods.coordinate_descent(ev, start, rng, p)
        elif method == "simulated_annealing":
            methods.simulated_annealing(ev, start, rng, p)
        elif method == "simple_rules":
            methods.simple_rules(ev, p)
        elif method == "moncayo_polish":
            methods.moncayo_polish(ev, to_lists(st, warm), rng, p)
            notes["privileged"] = True
        elif method == "relaxation_round":
            notes.update(relaxation_round(ev, start, seed, p))
    except BudgetExhausted:
        pass
    return ev.result(method, p.to_dict(), p.version, seed if method in STOCHASTIC else None, started, notes)


def solution_of(result: MethodResult) -> dict | None:
    return result.best_solution


__all__ = ["run_method", "make_params", "solution_of", "to_solution"]
