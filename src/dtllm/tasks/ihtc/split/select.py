"""Правила отбора задачи в разбиение (одинаковые для всех частей).

Порядок проверок (первая невыполненная даёт причину отказа):
generator        генератор не дал задачу;
duplicate        данные совпадают с уже принятой задачей;
start_nurses     старт недопустим или расстановка медсестёр для него не доказана;
random_plans     не набралось 4 допустимых случайных жадных планов;
random_nurses    для одного из них расстановка не доказана;
optimum          полный оптимум не доказан за лимит (или равен 0);
validator        официальный валидатор не подтвердил решение CP-SAT;
optimal_nurses   evaluate_plan на оптимальных пациентах не доказан или не равен оптимуму;
start_gap        относительный разрыв старта не больше 5%.
"""

import datetime
from random import Random

from ..canon.convert import from_canon
from ..exact.cpsat import SOLVER, solve
from ..generate.generator import GENERATOR_VERSION, GenParams, generate
from ..model.instance import Instance
from ..model.nursing import Patients, evaluate_plan
from ..model.solution import Solution
from ..model.start import start_plan
from ..search.plans import greedy_plan, violates
from ..validator.run import run_validator
from .layout import data_sha256

REASONS = ("generator", "duplicate", "start_nurses", "random_plans", "random_nurses", "optimum", "validator",
           "optimal_nurses", "start_gap")
TIME_LIMIT = 120.0
WORKERS = 4
GAP_MIN = 0.05
RANDOM_PLANS = 4
HARD_SAMPLES = 30
MAX_DRAWS = 200


def _proven_plan(instance: Instance, plan: Patients):
    r = evaluate_plan(instance, plan)
    return r if r.evaluation.feasible and r.proven else None


def random_feasible_plans(instance: Instance, seed: str, count: int = RANDOM_PLANS) -> list[Patients]:
    rng, out = Random(seed), []
    for _ in range(MAX_DRAWS):
        plan = greedy_plan(instance, rng)
        if not violates(instance, plan):
            out.append(plan)
            if len(out) == count:
                break
    return out


def best_random_greedy(instance: Instance, seed: str, samples: int = HARD_SAMPLES) -> int | None:
    """Лучшая стоимость из samples случайных жадных построений (None: допустимых не было)."""
    rng, best, done = Random(seed), None, {}
    for _ in range(samples):
        plan = greedy_plan(instance, rng)
        if violates(instance, plan):
            continue
        key = tuple(plan.items())
        if key not in done:
            done[key] = evaluate_plan(instance, plan).evaluation.total_cost
        best = done[key] if best is None else min(best, done[key])
    return best


def is_hard(best: int | None, optimum: int) -> bool:
    return best is None or (best - optimum) / optimum > GAP_MIN


def generate_data(seed: int, cell: tuple[int, int, int]) -> dict:
    patients, days, rooms = cell
    return generate(seed, GenParams(patients, days, rooms)).data


def screen(data: dict, *, time_limit: float = TIME_LIMIT, workers: int = WORKERS) -> dict:
    """Проверки 3-9 и эталон. Возвращает {"reason": ...} или {"reason": None, "reference": {...}}."""
    instance = Instance(from_canon(data))
    digest = data_sha256(from_canon(data))
    start = start_plan(instance)
    started = _proven_plan(instance, start)
    if started is None:
        return {"reason": "start_nurses"}
    plans = random_feasible_plans(instance, f"proof:{digest}")
    if len(plans) < RANDOM_PLANS:
        return {"reason": "random_plans"}
    if any(_proven_plan(instance, plan) is None for plan in plans):
        return {"reason": "random_nurses"}
    exact = solve(instance, time_limit=time_limit, workers=workers)
    if exact.status != "OPTIMAL" or not exact.value:
        return {"reason": "optimum"}
    solution = exact.solution.to_json(instance)
    checked = run_validator(instance.data, solution)
    if checked["total_violations"] or checked["total_cost"] != exact.value:
        return {"reason": "validator"}
    optimal = _proven_plan(instance, exact.solution.patients)
    if optimal is None or optimal.evaluation.total_cost != exact.value:
        return {"reason": "optimal_nurses"}
    start_cost = started.evaluation.total_cost
    if (start_cost - exact.value) / exact.value <= GAP_MIN:
        return {"reason": "start_gap"}
    best = best_random_greedy(instance, f"hard:{digest}")
    return {"reason": None, "reference": {
        "status": exact.status, "value": exact.value, "bound": exact.bound, "solution": solution,
        "optimal_patients": Solution(exact.solution.patients).to_json(instance)["patients"],
        "start_patients": Solution(start).to_json(instance)["patients"], "start_value": start_cost,
        "best_random30": best, "hard": is_hard(best, exact.value), "solver": SOLVER,
        "generator_version": GENERATOR_VERSION, "time_limit": time_limit, "workers": workers,
        "wall_time": round(exact.wall_time, 2), "date": datetime.date.today().isoformat(),
        "data_sha256": digest}}
