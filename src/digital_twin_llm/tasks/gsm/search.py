"""Возмущения канона и локальный поиск при равном бюджете оценок (A-06).

Возмущённая копия меняет только коэффициенты стоимости и длительности стадий;
границы модели (max_outbound_service_time, max_net_lead_time) и структура графа
сохраняются. Общий старт строится без эталона: нулевые сроки обещания, при
необходимости — детерминированный ремонт нижней границы S по топологическому
порядку. Бюджет K считает вызовы оценщика; оценка самого старта в бюджет не
входит и замеряется отдельно.
"""

from dataclasses import dataclass
from fractions import Fraction
from math import ceil
from random import Random
from time import perf_counter
from typing import Literal

from .gsm import Candidate, Case, Duration, ServiceTimes, Stage, build_graph, evaluate

type SearchMethod = Literal["single", "block", "random_block"]

_IMPROVEMENT_TOLERANCE = 1e-9


@dataclass(frozen=True)
class SearchResult:
    case_id: str
    method: SearchMethod
    seed: int | None
    budget: int
    evaluations: int
    restarts: int
    seconds: float
    start_cost: float
    best_cost: float
    best_candidate: Candidate


def _duration(value: float) -> Duration:
    fraction = Fraction(str(round(value, 6)))
    return fraction.numerator if fraction.denominator == 1 else fraction


def perturb_case(case: Case, seed: int, cost_scale: float = 0.3, time_scale: float = 0.2) -> Case:
    """Детерминированная копия с шумом в c_i и T_i; структура и границы не меняются."""
    if not 0 <= cost_scale < 1 or not 0 <= time_scale < 1:
        raise ValueError("Масштабы возмущения должны быть в [0, 1).")
    rng = Random(f"perturb:{case.id}:{seed}")
    durations: dict[str, Duration] = {}
    stages: list[Stage] = []
    for stage in case.stages:
        time = float(stage.processing_time) * rng.uniform(1 - time_scale, 1 + time_scale)
        if stage.max_net_lead_time is not None:
            time = min(time, float(stage.max_net_lead_time))
        duration = _duration(max(time, 0.001))
        durations[stage.id] = duration
        cost = stage.inventory_cost_coefficient * rng.uniform(1 - cost_scale, 1 + cost_scale)
        stages.append(Stage(
            stage.id, duration, cost,
            stage.max_outbound_service_time, stage.max_net_lead_time,
        ))
    return Case(
        f"{case.id}-p{seed}", case.time_unit, tuple(stages), case.edges,
        build_graph(durations, case.edges),
    )


def common_start(case: Case) -> Candidate:
    """Нулевые сроки; при нарушении верхней границы N — ремонт без эталона."""
    zero = Candidate(case.id, {stage.id: ServiceTimes(0, 0) for stage in case.stages})
    if evaluate(case, zero).feasible:
        return zero

    stages_by_id = {stage.id: stage for stage in case.stages}
    chosen: dict[str, ServiceTimes] = {}
    for stage_id in case.graph.order:
        stage = stages_by_id[stage_id]
        si = max((chosen[p].s for p in case.graph.predecessors[stage_id]), default=0)
        s = 0
        if stage.max_net_lead_time is not None:
            s = max(0, ceil(si + stage.processing_time - stage.max_net_lead_time))
        if stage.max_outbound_service_time is not None and s > stage.max_outbound_service_time:
            raise ValueError(f"{case.id}: общий старт не удалось отремонтировать на {stage_id}.")
        chosen[stage_id] = ServiceTimes(si, s)
    candidate = Candidate(case.id, chosen)
    if not evaluate(case, candidate).feasible:
        raise ValueError(f"{case.id}: общий старт не прошёл оценщик.")
    return candidate


def _cost(case: Case, candidate: Candidate) -> float | None:
    result = evaluate(case, candidate)
    return result.cost if result.feasible else None


def _improved(new: float, old: float) -> bool:
    return new < old - _IMPROVEMENT_TOLERANCE * max(1.0, abs(old))


def _single_moves(case: Case, times: dict[str, ServiceTimes]):
    for stage in case.stages:
        current = times[stage.id]
        variants = [ServiceTimes(current.si + 1, current.s), ServiceTimes(current.si, current.s + 1)]
        if current.si:
            variants.append(ServiceTimes(current.si - 1, current.s))
        if current.s:
            variants.append(ServiceTimes(current.si, current.s - 1))
        for variant in variants:
            yield Candidate(case.id, {**times, stage.id: variant})


def _block_moves(case: Case, times: dict[str, ServiceTimes]):
    """Групповой ход: сдвиг границы обслуживания вдоль ребра (S источника и SI цели)."""
    for source, target in case.edges:
        src, tgt = times[source], times[target]
        for delta in (1, -1):
            if src.s + delta < 0 or tgt.si + delta < 0:
                continue
            yield Candidate(case.id, {
                **times,
                source: ServiceTimes(src.si, src.s + delta),
                target: ServiceTimes(tgt.si + delta, tgt.s),
            })


def _greedy(case: Case, start: Candidate, budget: int, moves) -> tuple[Candidate, float, int]:
    start_cost = _cost(case, start)
    if start_cost is None:
        raise ValueError(f"{case.id}: стартовый кандидат не прошёл оценщик.")
    times = dict(start.stages)
    current_cost = start_cost
    evaluations = 0
    improving = True
    while improving:
        improving = False
        next_best: Candidate | None = None
        next_cost = current_cost
        for candidate in moves(case, times):
            if evaluations >= budget:
                break
            evaluations += 1
            cost = _cost(case, candidate)
            if cost is not None and _improved(cost, next_cost):
                next_best, next_cost = candidate, cost
        if next_best is not None:
            times = dict(next_best.stages)
            current_cost = next_cost
            improving = evaluations < budget
    return Candidate(case.id, times), current_cost, evaluations


def _random_block(
    case: Case, start: Candidate, budget: int, seed: int,
    restart_patience: int, block_size: int,
) -> tuple[Candidate, float, int, int]:
    start_cost = _cost(case, start)
    if start_cost is None:
        raise ValueError(f"{case.id}: стартовый кандидат не прошёл оценщик.")
    if block_size < 1 or restart_patience < 1:
        raise ValueError("Размер блока и терпение рестарта должны быть положительными.")
    rng = Random(f"random-block:{case.id}:{seed}")
    ids = tuple(stage.id for stage in case.stages)
    size = min(block_size, len(ids))
    times = dict(start.stages)
    current_cost = start_cost
    best, best_cost = start, start_cost
    evaluations = 0
    restarts = 0
    failures = 0
    while evaluations < budget:
        changes: dict[str, ServiceTimes] = {}
        for stage_id in rng.sample(ids, size):
            current = changes.get(stage_id, times[stage_id])
            if rng.random() < 0.5:
                si = current.si + rng.choice((-1, 1))
                if si < 0:
                    break
                changes[stage_id] = ServiceTimes(si, current.s)
            else:
                s = current.s + rng.choice((-1, 1))
                if s < 0:
                    break
                changes[stage_id] = ServiceTimes(current.si, s)
        else:
            candidate = Candidate(case.id, {**times, **changes})
            evaluations += 1
            cost = _cost(case, candidate)
            if cost is not None and _improved(cost, current_cost):
                times = dict(candidate.stages)
                current_cost = cost
                failures = 0
                if _improved(cost, best_cost):
                    best, best_cost = candidate, cost
            else:
                failures += 1
                if failures >= restart_patience:
                    times = dict(start.stages)
                    current_cost = start_cost
                    failures = 0
                    restarts += 1
    return best, best_cost, evaluations, restarts


def local_search(
    case: Case, start: Candidate, method: SearchMethod, budget: int, *,
    seed: int = 0, restart_patience: int = 50, block_size: int = 2,
) -> SearchResult:
    """Локальный поиск от общего старта; бюджет считает вызовы оценщика."""
    if type(budget) is not int or budget <= 0:
        raise ValueError("Бюджет оценок должен быть положительным целым.")
    started = perf_counter()
    start_cost = _cost(case, start)
    if start_cost is None:
        raise ValueError(f"{case.id}: стартовый кандидат не прошёл оценщик.")
    restarts = 0
    if method == "single":
        best, best_cost, evaluations = _greedy(case, start, budget, _single_moves)
    elif method == "block":
        best, best_cost, evaluations = _greedy(case, start, budget, _block_moves)
    elif method == "random_block":
        best, best_cost, evaluations, restarts = _random_block(
            case, start, budget, seed, restart_patience, block_size,
        )
    else:
        raise ValueError(f"Неизвестный метод поиска: {method}.")
    return SearchResult(
        case.id, method, seed if method == "random_block" else None, budget,
        evaluations, restarts, perf_counter() - started, start_cost, best_cost, best,
    )
