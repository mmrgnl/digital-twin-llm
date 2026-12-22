"""Четыре простых метода C. Каждый тратит бюджет через BudgetedEvaluator и останавливается сам,
если MAX_IDLE подряд предложений не дают нового допустимого плана."""

import math
from random import Random

from .budgeted import BudgetedEvaluator, BudgetExhausted
from .plans import greedy_plan, neighbor, random_plan, violates

MAX_IDLE = 500


def _independent(ev: BudgetedEvaluator, propose) -> None:
    idle = 0
    while ev.remaining and idle < MAX_IDLE:
        plan = propose()
        if plan is None or ev.seen(plan) or violates(ev.instance, plan):
            idle += 1
            continue
        idle = 0
        ev.evaluate(plan)


def random_greedy(ev: BudgetedEvaluator, rng: Random, skip_prob: float = 0.0, mandatory_first: bool = True) -> None:
    _independent(ev, lambda: greedy_plan(ev.instance, rng, skip_prob, mandatory_first))


def random_search(ev: BudgetedEvaluator, rng: Random, skip_prob: float = 0.2) -> None:
    _independent(ev, lambda: random_plan(ev.instance, rng, skip_prob))


def local_search(ev: BudgetedEvaluator, rng: Random, sample: int = 5, sideways: bool = True) -> None:
    """Из sample случайных новых соседей берётся лучший; переход, если он лучше текущего
    (при sideways и если не хуже)."""
    current, cost, idle = ev.start_plan, ev.start_cost, 0
    while ev.remaining and idle < MAX_IDLE:
        batch, keys = [], []
        while len(batch) < min(sample, ev.remaining) and idle < MAX_IDLE:
            plan = neighbor(ev.instance, current, rng)
            if plan is None or ev.seen(plan) or plan in keys:
                idle += 1
                continue
            keys.append(plan)
            batch.append(plan)
        if not batch:
            break
        idle = 0
        scored = [(ev.evaluate(plan), plan) for plan in batch]
        scored = [(s.cost, i, plan) for i, (s, plan) in enumerate(scored) if s.feasible]
        if scored:
            best, _, plan = min(scored)
            if best < cost or (sideways and best == cost):
                current, cost = plan, best


def simulated_annealing(ev: BudgetedEvaluator, rng: Random, t0: float = 0.05, t_ratio: float = 0.1) -> None:
    """Те же ходы; температура в долях стоимости старта, геометрически падает от t0 до t0 * t_ratio."""
    current, cost, idle = ev.start_plan, ev.start_cost, 0
    scale = max(ev.start_cost, 1)
    while ev.remaining and idle < MAX_IDLE:
        plan = neighbor(ev.instance, current, rng)
        if plan is None:
            idle += 1
            continue
        fresh = not ev.seen(plan)
        temperature = scale * t0 * t_ratio ** (ev.used / ev.budget)
        try:
            score = ev.evaluate(plan)
        except BudgetExhausted:
            break
        idle = 0 if fresh else idle + 1
        if score.feasible and (score.cost <= cost or rng.random() < math.exp((cost - score.cost) / temperature)):
            current, cost = plan, score.cost
