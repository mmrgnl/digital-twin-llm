"""Расстановка медсестёр программой при фиксированных пациентах (решение от 2026-12-22).

Агент и простые методы решают только по пациентам: day, room, theater. Медсестёр подбирает
CP-SAT: минимум квалификации, непрерывности и перегрузки. Подзадача точная, поэтому оптимум
полной задачи достижим через решения по пациентам.

Расчёт детерминирован: один поток, фиксированный seed, предел в детерминированном времени
CP-SAT (не в секундах). Если предел исчерпан, возвращается лучшее найденное с proven = False.
"""

import itertools
from dataclasses import dataclass

from ortools.sat.python import cp_model

from .evaluate import Evaluation, evaluate
from .greedy import assign_nurses
from .instance import Instance
from .solution import Solution

DET_LIMIT = 10.0  # детерминированное время CP-SAT
MAX_COVER = 4  # перебор наборов медсестёр для нижней границы непрерывности

Patients = dict[int, tuple[int, int, int]]


@dataclass(frozen=True)
class PlanResult:
    solution: Solution
    evaluation: Evaluation
    proven: bool  # расстановка медсестёр доказанно лучшая для этих пациентов


def evaluate_plan(instance: Instance, patients: Patients, det_limit: float = DET_LIMIT) -> PlanResult:
    """Оценка решения по пациентам. При нарушениях медсёстры ставятся жадно: стоимость такого плана
    смысла не имеет, а нарушения от расстановки не зависят."""
    plan = dict(sorted(patients.items()))
    start = Solution(plan, assign_nurses(instance, plan))
    first = evaluate(instance, start)
    if not first.feasible:
        return PlanResult(start, first, False)
    nurses, proven = _solve(instance, plan, start.nurses, det_limit)
    if nurses is None:
        return PlanResult(start, first, False)
    solution = Solution(plan, nurses)
    result = evaluate(instance, solution)
    if not result.feasible:
        raise RuntimeError(f"расстановка медсестёр дала нарушения: {result.violations}")
    if result.total_cost > first.total_cost:
        if proven:
            raise RuntimeError("точная расстановка медсестёр хуже жадной")
        return PlanResult(start, first, False)
    return PlanResult(solution, result, proven)


def _min_cover(instance: Instance, shifts: range) -> int:
    """Сколько разных медсестёр нужно, чтобы закрыть все смены (нижняя граница, не больше MAX_COVER + 1)."""
    full = frozenset(shifts)
    sets = {frozenset(s for s in shifts if n in instance.available[s]) for n in range(len(instance.nurses))}
    sets = sorted((s for s in sets if s and not any(s < other for other in sets)), key=sorted)
    for k in range(1, MAX_COVER + 1):
        if any(frozenset().union(*chosen) == full for chosen in itertools.combinations(sets, k)):
            return k
    return MAX_COVER + 1


def _solve(instance: Instance, plan: Patients, start: list, det_limit: float) -> tuple[list | None, bool]:
    _, w_skill, w_cont, w_load, *_ = instance.weights
    per_day = instance.per_day
    people = [(occ, 0, occ.room) for occ in instance.occupants]
    people += [(instance.patients[p], day, room) for p, (day, room, _) in plan.items()]
    stay: dict[tuple[int, int], list] = {}  # (палата, день) -> [(номер, человек, первая смена)]
    spans = []
    for i, (person, day, room) in enumerate(people):
        end = min(instance.days, day + person.los)
        spans.append(range(day * per_day, end * per_day))
        for d in range(day, end):
            stay.setdefault((room, d), []).append((i, person, day * per_day))

    m = cp_model.CpModel()
    chosen = set(start)
    z, seen, objective = {}, {}, []
    load: dict[tuple[int, int], list] = {}
    for (room, d), present in sorted(stay.items(), key=lambda item: item[0]):
        for s in range(d * per_day, (d + 1) * per_day):
            options = []
            for n in sorted(instance.available[s]):
                var = z[n, s, room] = m.new_bool_var(f"z{n}_{s}_{room}")
                options.append(var)
                m.add_hint(var, (n, s, room) in chosen)
                lack = sum(max(0, person.skill[s - first] - instance.nurses[n].skill) for _, person, first in present)
                if lack:
                    objective.append(w_skill * lack * var)
                load.setdefault((n, s), []).append((sum(person.workload[s - first] for _, person, first in present),
                                                    var))
                for i, _, _ in present:
                    if (i, n) not in seen:
                        seen[i, n] = m.new_bool_var(f"m{i}_{n}")
                    m.add_implication(var, seen[i, n])
            m.add_exactly_one(options)
    by_person: dict[int, list] = {}
    for (i, _), var in seen.items():
        by_person.setdefault(i, []).append(var)
    for i, items in by_person.items():
        m.add(sum(items) >= _min_cover(instance, spans[i]))
    objective += [w_cont * var for var in seen.values()]
    for (n, s), terms in load.items():
        limit, total = instance.nurses[n].max_load[s], sum(c for c, _ in terms)
        if total <= limit:
            continue
        excess = m.new_int_var(0, total, f"e{n}_{s}")
        m.add(excess >= sum(c * var for c, var in terms) - limit)
        for c, var in terms:
            if c > limit:
                m.add(excess >= (c - limit) * var)
        objective.append(w_load * instance.nurses[n].shifts.count(s) * excess)
    m.minimize(sum(objective))

    solver = cp_model.CpSolver()
    solver.parameters.num_workers = 1
    solver.parameters.random_seed = 0
    solver.parameters.max_deterministic_time = det_limit
    status = solver.status_name(solver.solve(m))
    if status not in ("OPTIMAL", "FEASIBLE"):
        if status != "UNKNOWN":
            raise RuntimeError(f"подзадача медсестёр: {status}")
        return None, False
    return sorted(key for key, var in z.items() if solver.value(var)), status == "OPTIMAL"
