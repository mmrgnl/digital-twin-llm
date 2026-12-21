"""Оценщик с бюджетом K для простых методов и общий результат метода.

Бюджет K считает вызовы оценщика (`model.evaluate`), как сервер MCP считает `evaluate` и
`evaluate_patch`. Повторная оценка уже оценённого решения бюджет не списывает (агент помнит
историю своих вызовов), но считается в `cache_hits`; общий предохранитель `max_proposals`
не даёт методу крутиться вечно на кэше. Оценка общего старта списывает бюджет, как у агента.
Итог метода: лучшее допустимое решение среди оценённых (None, если допустимого нет).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter

from dtllm.tasks.gsm.canon.load import Chain
from dtllm.tasks.gsm.model.evaluate import evaluate

from .structure import Structure, structure

TOL = 1e-9


class BudgetExhausted(Exception):
    """Бюджет K исчерпан (или предохранитель числа предложений)."""


@dataclass
class MethodResult:
    method: str
    params: dict
    version: str
    chain_id: str
    model: str
    seed: int | None
    budget: int
    evaluations: int
    best_cost: float | None
    best_solution: dict | None
    history: list[float | None]   # лучшая стоимость после каждой списанной оценки
    seconds: float
    cache_hits: int = 0
    notes: dict = field(default_factory=dict)

    def summary(self) -> dict:
        return {"method": self.method, "model": self.model, "seed": self.seed, "budget": self.budget,
                "evaluations": self.evaluations, "best_cost": self.best_cost, "seconds": round(self.seconds, 4),
                "cache_hits": self.cache_hits, "params": self.params, "version": self.version, **self.notes}


class BudgetedEvaluator:
    def __init__(self, chain: Chain, model: str, budget: int, *, max_proposals_factor: int = 50) -> None:
        if type(budget) is not int or budget <= 0:
            raise ValueError("Бюджет оценок должен быть положительным целым.")
        self.chain = chain
        self.model = model
        self.st: Structure = structure(chain, model)
        self.budget = budget
        self.used = 0
        self.cache_hits = 0
        self.proposals = 0
        self._max_proposals = max_proposals_factor * budget + 100
        self._cache: dict[tuple[int, ...], float | None] = {}
        self.best_cost: float | None = None
        self.best_solution: dict | None = None
        self.history: list[float | None] = []

    @property
    def remaining(self) -> int:
        return self.budget - self.used

    def evaluate(self, S: list[int], SI: list[int]) -> float | None:
        """Стоимость допустимого решения или None. Списывает 1 из бюджета (кроме повторов)."""
        self.proposals += 1
        key = tuple(S) + tuple(SI)
        if key in self._cache:
            self.cache_hits += 1
            if self.proposals > self._max_proposals:
                raise BudgetExhausted
            return self._cache[key]
        if self.used >= self.budget or self.proposals > self._max_proposals:
            raise BudgetExhausted
        st = self.st
        solution = {"S": {i: S[k] for k, i in enumerate(st.ids)}, "SI": {i: SI[k] for k, i in enumerate(st.ids)}}
        result = evaluate(self.chain, solution, self.model, st.derived)
        cost = result.cost if result.feasible else None
        self.used += 1
        self._cache[key] = cost
        if cost is not None and (self.best_cost is None or cost < self.best_cost - TOL * max(1.0, abs(self.best_cost))):
            self.best_cost, self.best_solution = cost, solution
        self.history.append(self.best_cost)
        return cost

    def evaluate_solution(self, solution: dict) -> float | None:
        from .structure import to_lists

        return self.evaluate(*to_lists(self.st, solution))

    def result(self, method: str, params: dict, version: str, seed: int | None, started: float,
               notes: dict | None = None) -> MethodResult:
        return MethodResult(
            method=method, params=params, version=version, chain_id=self.chain.chain_id, model=self.model,
            seed=seed, budget=self.budget, evaluations=self.used, best_cost=self.best_cost,
            best_solution=self.best_solution, history=list(self.history), seconds=perf_counter() - started,
            cache_hits=self.cache_hits, notes=notes or {},
        )
