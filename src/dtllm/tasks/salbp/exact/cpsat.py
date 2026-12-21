"""Точный солвер SALBP-1 на CP-SAT (ortools): минимизация числа станций.

Модель: булевы x[i, k] только в окне станций [E_i, L_i] (E_i — по времени предшественников, L_i — по времени
преемников при числе станций M = верхняя граница эвристики); ровно одна станция на задачу; загрузка станции
<= такта; для ребра (i, j): станция i <= станции j; цель m >= станция каждой задачи без преемников,
m в [LB, UB]. Подсказка — решение эвристики. Результат проверяется оценщиком.
"""

from __future__ import annotations

import datetime
import math
import time
from dataclasses import dataclass, field

import ortools
from ortools.sat.python import cp_model

from dtllm.tasks.salbp.canon.load import Instance
from dtllm.tasks.salbp.exact.heuristic import best_heuristic
from dtllm.tasks.salbp.model.bounds import lower_bounds
from dtllm.tasks.salbp.model.evaluate import evaluate
from dtllm.tasks.salbp.model.graph import earliest_stations, latest_stations

SOLVER_NAME = "CP-SAT (ortools)"


@dataclass
class ExactResult:
    status: str  # OPTIMAL | FEASIBLE | INFEASIBLE | UNKNOWN
    n_stations: int | None
    lower_bound: int
    upper_bound: int | None
    assignment: dict[int, int] | None
    runtime: float
    method: str  # bound | cpsat
    heuristic_rule: str
    heuristic_stations: int
    lb: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "status": self.status, "n_stations": self.n_stations, "lower_bound": self.lower_bound,
            "upper_bound": self.upper_bound,
            "assignment": None if self.assignment is None else [self.assignment[i] for i in sorted(self.assignment)],
            "runtime": round(self.runtime, 3), "method": self.method,
            "heuristic_rule": self.heuristic_rule, "heuristic_stations": self.heuristic_stations,
            "lb": self.lb, "solver": SOLVER_NAME, "solver_version": ortools.__version__,
            "snapshot_date": datetime.date.today().isoformat(),
        }


def solve(inst: Instance, time_limit: float = 60.0, num_workers: int = 1, seed: int = 0) -> ExactResult:
    t0 = time.time()
    lbs = lower_bounds(inst)
    lb = lbs["best"]
    heur, rule = best_heuristic(inst)
    ub = max(heur.values())
    if lb >= ub:  # граница совпала с эвристикой
        ev = evaluate(inst, heur)
        assert ev.feasible
        return ExactResult("OPTIMAL", ub, lb, ub, heur, time.time() - t0, "bound", rule, ub, lbs)

    M = ub
    E = earliest_stations(inst)
    L = latest_stations(inst, M)
    n, c = inst.n, inst.cycle_time
    model = cp_model.CpModel()
    x: dict[tuple[int, int], cp_model.IntVar] = {}
    for i in range(1, n + 1):
        lo, hi = E[i - 1], min(L[i - 1], M)
        if lo > hi:  # окно пусто: при M = UB это невозможно для допустимого решения эвристики
            raise ValueError(f"пустое окно станций у задачи {i}")
        for k in range(lo, hi + 1):
            x[i, k] = model.NewBoolVar(f"x_{i}_{k}")
        model.AddExactlyOne(x[i, k] for k in range(lo, hi + 1))
    station = {}
    for i in range(1, n + 1):
        lo, hi = E[i - 1], min(L[i - 1], M)
        station[i] = sum(k * x[i, k] for k in range(lo, hi + 1))
    for k in range(1, M + 1):
        terms = [inst.times[i - 1] * x[i, k] for i in range(1, n + 1) if (i, k) in x]
        if terms:
            model.Add(sum(terms) <= c)
    for i, j in inst.edges:
        model.Add(station[i] <= station[j])
    m = model.NewIntVar(lb, ub, "m")
    for i in range(1, n + 1):
        if not inst.succs[i - 1]:
            model.Add(m >= station[i])
    model.Minimize(m)
    for (i, k), var in x.items():
        model.AddHint(var, 1 if heur[i] == k else 0)
    model.AddHint(m, ub)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit)
    solver.parameters.num_workers = int(num_workers)
    solver.parameters.random_seed = int(seed)
    st = solver.Solve(model)
    name = solver.StatusName(st)
    if name in ("OPTIMAL", "FEASIBLE"):
        assign = {i: next(k for k in range(1, M + 1) if (i, k) in x and solver.Value(x[i, k])) for i in range(1, n + 1)}
        ev = evaluate(inst, assign)
        if not ev.feasible:
            raise RuntimeError(f"решение солвера недопустимо: {ev.violations[:3]}")
        val = ev.n_stations
        bound = max(lb, math.ceil(solver.BestObjectiveBound() - 1e-6) if name == "FEASIBLE" else val)
        status = "OPTIMAL" if (name == "OPTIMAL" or bound >= val) else "FEASIBLE"
        return ExactResult(status, val, min(bound, val), val, assign, time.time() - t0, "cpsat", rule, ub, lbs)
    if name == "INFEASIBLE":  # не должно случаться: эвристика даёт допустимое решение
        return ExactResult("INFEASIBLE", None, lb, ub, None, time.time() - t0, "cpsat", rule, ub, lbs)
    # лимит без решения: остаётся решение эвристики и граница
    bound = max(lb, math.ceil(solver.BestObjectiveBound() - 1e-6))
    return ExactResult("FEASIBLE", ub, min(bound, ub), ub, heur, time.time() - t0, "heuristic", rule, ub, lbs)
