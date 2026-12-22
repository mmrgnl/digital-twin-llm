"""Оценка с бюджетом K для простых методов C и общий результат метода.

Бюджет считает вызовы evaluate_plan, сделанные методом. Общий старт оценивается бесплатно и сразу
становится лучшим решением. Повтор плана, уже оценённого в этом запуске, не списывается (агент
помнит свои вызовы), как в B. Внешний кэш (общий на единицу при настройке) только ускоряет расчёт:
evaluate_plan детерминирован, списание бюджета от кэша не зависит.
"""

from collections.abc import Callable
from dataclasses import dataclass, field

from ..model.instance import Instance
from ..model.nursing import Patients, evaluate_plan
from .plans import plan_key


class BudgetExhausted(Exception):
    """Бюджет K исчерпан."""


@dataclass(frozen=True)
class Score:
    cost: int
    feasible: bool
    proven: bool


@dataclass
class MethodResult:
    method: str
    params: dict
    seed: int
    budget: int
    evaluations: int
    start_cost: int
    best_cost: int
    best_plan: Patients
    history: list[int] = field(default_factory=list)  # лучшая стоимость после каждой списанной оценки
    unproven: int = 0  # списанных оценок без доказанной расстановки медсестёр
    seconds: float = 0.0


class BudgetedEvaluator:
    def __init__(self, instance: Instance, budget: int, start: Patients, cache: dict | None = None,
                 evaluator: Callable = evaluate_plan) -> None:
        if type(budget) is not int or budget <= 0:
            raise ValueError("Бюджет оценок должен быть положительным целым.")
        self.instance, self.budget = instance, budget
        self._evaluator = evaluator
        self._cache = {} if cache is None else cache
        self._seen: dict[tuple, Score] = {}
        self.used = 0
        self.unproven = 0
        self.history: list[int] = []
        score = self._score(start)
        if not score.feasible:
            raise ValueError("общий старт недопустим")
        self._seen[plan_key(start)] = score
        self.start_plan = dict(start)
        self.start_cost = self.best_cost = score.cost
        self.best_plan = dict(start)

    def _score(self, plan: Patients) -> Score:
        key = plan_key(plan)
        if key not in self._cache:
            r = self._evaluator(self.instance, plan)
            self._cache[key] = Score(r.evaluation.total_cost, r.evaluation.feasible, r.proven)
        return self._cache[key]

    @property
    def remaining(self) -> int:
        return self.budget - self.used

    def seen(self, plan: Patients) -> bool:
        return plan_key(plan) in self._seen

    def evaluate(self, plan: Patients) -> Score:
        key = plan_key(plan)
        if key in self._seen:
            return self._seen[key]
        if self.used >= self.budget:
            raise BudgetExhausted
        score = self._score(plan)
        self.used += 1
        self.unproven += score.feasible and not score.proven
        self._seen[key] = score
        if score.feasible and score.cost < self.best_cost:
            self.best_cost, self.best_plan = score.cost, dict(plan)
        self.history.append(self.best_cost)
        return score
