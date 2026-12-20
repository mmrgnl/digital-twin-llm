"""Общий старт и три локальных поиска при равном бюджете K вызовов оценщика (A-06).

Общий старт строится без эталона: нулевые сроки обещания, при необходимости детерминированный
ремонт нижней границы S по топологическому порядку. Бюджет K считает вызовы оценщика; оценка
самого старта в бюджет не входит и замеряется отдельно. Методы: `single` (жадный, одиночные
сдвиги SI/S), `block` (жадный, сдвиг вдоль дуги: S источника и SI цели вместе),
`random_block` (случайные блоки с рестартами). Перенесено из прототипа коллег на `Chain` и
`evaluate` пакета; возмущения (perturb) не переносились.
"""

import math
from collections.abc import Iterator
from dataclasses import dataclass
from random import Random
from time import perf_counter
from typing import Literal

from .canon.load import Chain
from .model.derived import Derived, compute_derived, topological_order
from .model.evaluate import MODELS, evaluate

type SearchMethod = Literal["single", "block", "random_block"]
type Plan = dict[str, tuple[int, int]]  # стадия -> (SI, S)

METHODS: tuple[str, ...] = ("single", "block", "random_block")
_IMPROVEMENT_TOLERANCE = 1e-9


@dataclass(frozen=True)
class SearchResult:
    chain_id: str
    model: str
    method: SearchMethod
    seed: int | None
    budget: int
    evaluations: int
    restarts: int
    seconds: float
    start_cost: float
    best_cost: float
    best_solution: dict[str, dict[str, int]]


class _Evaluator:
    """Оценщик с кэшем производных; считает вызовы."""

    def __init__(self, chain: Chain, model: str) -> None:
        if model not in MODELS:
            raise ValueError(f"неизвестная модель оценки: {model!r}")
        self.chain = chain
        self.model = model
        self.derived: Derived = compute_derived(chain, MODELS[model])

    def cost(self, plan: Plan) -> float | None:
        result = evaluate(self.chain, plan_to_solution(plan), self.model, self.derived)
        return result.cost if result.feasible else None


def plan_to_solution(plan: Plan) -> dict[str, dict[str, int]]:
    return {"S": {i: s for i, (_, s) in plan.items()}, "SI": {i: si for i, (si, _) in plan.items()}}


def solution_to_plan(solution: dict) -> Plan:
    return {i: (int(solution["SI"].get(i, 0)), int(s)) for i, s in solution["S"].items()}


def common_start(chain: Chain, model: str = "moncayo") -> dict[str, dict[str, int]]:
    """Нулевые сроки; при нарушении границ (скрытая граница модели moncayo) ремонт без эталона."""
    ev = _Evaluator(chain, model)
    zero: Plan = {s.id: (0, 0) for s in chain.stages}
    if ev.cost(zero) is not None:
        return plan_to_solution(zero)

    chosen: Plan = {}
    for stage_id in topological_order(chain):
        stage = chain.stage(stage_id)
        preds = chain.predecessors(stage_id)
        si = max((chosen[p][1] for p in preds), default=0)
        s = 0
        if model == "moncayo" and preds:
            cap = ev.derived.max_time[stage_id] - stage.stage_time
            s = max(0, math.ceil(si + stage.stage_time - cap))
        if not chain.successors(stage_id) and s > stage.max_service_time:
            raise ValueError(f"цепь {chain.chain_id}: общий старт не удалось отремонтировать на {stage_id}.")
        chosen[stage_id] = (si, s)
    if ev.cost(chosen) is None:
        raise ValueError(f"цепь {chain.chain_id}: общий старт не прошёл оценщик.")
    return plan_to_solution(chosen)


def _improved(new: float, old: float) -> bool:
    return new < old - _IMPROVEMENT_TOLERANCE * max(1.0, abs(old))


def _single_moves(chain: Chain, plan: Plan) -> Iterator[Plan]:
    for stage in chain.stages:
        si, s = plan[stage.id]
        variants = [(si + 1, s), (si, s + 1)]
        if si:
            variants.append((si - 1, s))
        if s:
            variants.append((si, s - 1))
        for variant in variants:
            yield {**plan, stage.id: variant}


def _block_moves(chain: Chain, plan: Plan) -> Iterator[Plan]:
    """Групповой ход: сдвиг границы обслуживания вдоль дуги (S источника и SI цели)."""
    for source, target in chain.arcs:
        (src_si, src_s), (tgt_si, tgt_s) = plan[source], plan[target]
        for delta in (1, -1):
            if src_s + delta < 0 or tgt_si + delta < 0:
                continue
            yield {**plan, source: (src_si, src_s + delta), target: (tgt_si + delta, tgt_s)}


def _greedy(ev: _Evaluator, start: Plan, budget: int, moves) -> tuple[Plan, float, int]:
    current_cost = ev.cost(start)
    if current_cost is None:
        raise ValueError(f"цепь {ev.chain.chain_id}: стартовое решение не прошло оценщик.")
    plan = dict(start)
    evaluations = 0
    improving = True
    while improving:
        improving = False
        next_best: Plan | None = None
        next_cost = current_cost
        for candidate in moves(ev.chain, plan):
            if evaluations >= budget:
                break
            evaluations += 1
            cost = ev.cost(candidate)
            if cost is not None and _improved(cost, next_cost):
                next_best, next_cost = candidate, cost
        if next_best is not None:
            plan = next_best
            current_cost = next_cost
            improving = evaluations < budget
    return plan, current_cost, evaluations


def _random_block(
    ev: _Evaluator, start: Plan, budget: int, seed: int, restart_patience: int, block_size: int,
) -> tuple[Plan, float, int, int]:
    start_cost = ev.cost(start)
    if start_cost is None:
        raise ValueError(f"цепь {ev.chain.chain_id}: стартовое решение не прошло оценщик.")
    if block_size < 1 or restart_patience < 1:
        raise ValueError("Размер блока и терпение рестарта должны быть положительными.")
    rng = Random(f"random-block:{ev.chain.chain_id}:{ev.model}:{seed}")
    ids = tuple(s.id for s in ev.chain.stages)
    size = min(block_size, len(ids))
    plan = dict(start)
    current_cost = start_cost
    best, best_cost = start, start_cost
    evaluations = restarts = failures = 0
    while evaluations < budget:
        changes: Plan = {}
        for stage_id in rng.sample(ids, size):
            si, s = changes.get(stage_id, plan[stage_id])
            if rng.random() < 0.5:
                si += rng.choice((-1, 1))
                if si < 0:
                    break
            else:
                s += rng.choice((-1, 1))
                if s < 0:
                    break
            changes[stage_id] = (si, s)
        else:
            candidate = {**plan, **changes}
            evaluations += 1
            cost = ev.cost(candidate)
            if cost is not None and _improved(cost, current_cost):
                plan, current_cost, failures = candidate, cost, 0
                if _improved(cost, best_cost):
                    best, best_cost = candidate, cost
            else:
                failures += 1
                if failures >= restart_patience:
                    plan, current_cost, failures = dict(start), start_cost, 0
                    restarts += 1
    return best, best_cost, evaluations, restarts


def local_search(
    chain: Chain, start: dict, method: SearchMethod, budget: int, *, model: str = "moncayo",
    seed: int = 0, restart_patience: int = 50, block_size: int = 2,
) -> SearchResult:
    """Локальный поиск от общего старта; бюджет считает вызовы оценщика."""
    if type(budget) is not int or budget <= 0:
        raise ValueError("Бюджет оценок должен быть положительным целым.")
    started = perf_counter()
    ev = _Evaluator(chain, model)
    plan = solution_to_plan(start)
    start_cost = ev.cost(plan)
    if start_cost is None:
        raise ValueError(f"цепь {chain.chain_id}: стартовое решение не прошло оценщик.")
    restarts = 0
    if method == "single":
        best, best_cost, evaluations = _greedy(ev, plan, budget, _single_moves)
    elif method == "block":
        best, best_cost, evaluations = _greedy(ev, plan, budget, _block_moves)
    elif method == "random_block":
        best, best_cost, evaluations, restarts = _random_block(
            ev, plan, budget, seed, restart_patience, block_size,
        )
    else:
        raise ValueError(f"Неизвестный метод поиска: {method}.")
    return SearchResult(
        chain.chain_id, model, method, seed if method == "random_block" else None, budget,
        evaluations, restarts, perf_counter() - started, start_cost, best_cost,
        {i: {"si": si, "s": s} for i, (si, s) in best.items()},
    )
