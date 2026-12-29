"""Оценщик с бюджетом K для простых методов B и общий результат метода.

Бюджет K считает вызовы оценщика (`model.evaluate`), как сервер MCP считает `evaluate` и `evaluate_patch`.
Повторная оценка уже оценённого решения бюджет не списывает (агент помнит историю вызовов), но считается в
`cache_hits`; предохранитель `max_proposals` не даёт методу крутиться на кэше. Оценка общего старта списывает
бюджет, как у агента. Итог метода: лучшее допустимое решение среди оценённых (None, если допустимого нет).

Метод видит то же, что агент с обратной связью: допустимость, число станций и загрузки станций допустимого
решения. Метод знает постановку и граф, поэтому может не предлагать заведомо недопустимые ходы (это
отличие от агента, которое записано в `docs/family_B.md`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter

from dtllm.tasks.salbp.canon.load import Instance
from dtllm.tasks.salbp.model.evaluate import Evaluation, evaluate


class BudgetExhausted(Exception):
    """Бюджет K исчерпан (или предохранитель числа предложений)."""


def compact(assignment: dict[int, int]) -> dict[int, int]:
    """Убрать пустые станции (монотонная перенумерация): допустимость сохраняется, m не растёт."""
    used = sorted(set(assignment.values()))
    rank = {s: k for k, s in enumerate(used, start=1)}
    return {v: rank[s] for v, s in assignment.items()}


@dataclass
class MethodResult:
    method: str
    params: dict
    version: str
    instance_id: str
    seed: int | None
    budget: int
    evaluations: int
    best_stations: int | None
    best_assignment: dict[int, int] | None
    history: list[int | None]   # лучшее число станций после каждой списанной оценки
    seconds: float
    cache_hits: int = 0
    notes: dict = field(default_factory=dict)

    def summary(self) -> dict:
        return {"method": self.method, "seed": self.seed, "budget": self.budget, "evaluations": self.evaluations,
                "best_stations": self.best_stations, "seconds": round(self.seconds, 4),
                "cache_hits": self.cache_hits, "params": self.params, "version": self.version, **self.notes}


class BudgetedEvaluator:
    def __init__(self, inst: Instance, budget: int, *, max_proposals_factor: int = 50) -> None:
        if type(budget) is not int or budget <= 0:
            raise ValueError("Бюджет оценок должен быть положительным целым.")
        self.inst = inst
        self.budget = budget
        self.used = 0
        self.cache_hits = 0
        self.proposals = 0
        self._max_proposals = max_proposals_factor * budget + 100
        self._cache: dict[tuple[int, ...], Evaluation] = {}
        self.best_stations: int | None = None
        self.best_assignment: dict[int, int] | None = None
        self.history: list[int | None] = []

    @property
    def remaining(self) -> int:
        return self.budget - self.used

    def evaluate(self, assignment: dict[int, int]) -> Evaluation:
        """Оценка назначения (списывает 1 из бюджета, кроме повторов). Решение сжимается (без пустых станций)."""
        self.proposals += 1
        sol = compact(assignment)
        key = tuple(sol[v] for v in range(1, self.inst.n + 1))
        if key in self._cache:
            self.cache_hits += 1
            if self.proposals > self._max_proposals:
                raise BudgetExhausted
            return self._cache[key]
        if self.used >= self.budget or self.proposals > self._max_proposals:
            raise BudgetExhausted
        ev = evaluate(self.inst, sol)
        self.used += 1
        self._cache[key] = ev
        if ev.feasible and (self.best_stations is None or ev.n_stations < self.best_stations):
            self.best_stations, self.best_assignment = ev.n_stations, dict(sol)
        self.history.append(self.best_stations)
        return ev

    def result(self, method: str, params: dict, version: str, seed: int | None, started: float,
               notes: dict | None = None) -> MethodResult:
        return MethodResult(
            method=method, params=params, version=version, instance_id=self.inst.instance_id, seed=seed,
            budget=self.budget, evaluations=self.used, best_stations=self.best_stations,
            best_assignment=self.best_assignment, history=list(self.history), seconds=perf_counter() - started,
            cache_hits=self.cache_hits, notes=notes or {},
        )
