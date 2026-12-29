"""CP-SAT модель полной задачи IHTP: те же 9 жёстких ограничений и 8 стоимостей, что в оценщике.

Переменные: x[p,a] пациент p поступает в день a; y[p,r] палата; w[p,a,t] операционная;
q[p,r,d] пациент лежит в палате r в день d; z[n,r,s] медсестра в палате в смену;
v[p,n,s] пациента в смену s ведёт медсестра n (ровно одна, пока он лежит).
Квалификация и нагрузка считаются по пациенту и смене: требования зависят от дня
поступления и выражаются линейно через x.
"""

from dataclasses import dataclass

import ortools
from ortools.sat.python import cp_model

from ..model import Evaluation, Instance, Solution, evaluate
from ..model.greedy import greedy

SOLVER = f"ortools {ortools.__version__} CP-SAT"


@dataclass
class ExactResult:
    status: str  # OPTIMAL | FEASIBLE | INFEASIBLE | UNKNOWN
    value: int | None
    bound: float | None
    wall_time: float
    solution: Solution | None = None
    evaluation: Evaluation | None = None

    @property
    def gap(self) -> float | None:
        if self.value is None or self.bound is None:
            return None
        return 0.0 if self.value == self.bound else (self.value - self.bound) / max(self.value, 1)


def solve(instance: Instance, time_limit: float = 60.0, workers: int = 4, seed: int = 0,
          hint: bool = True) -> ExactResult:
    m = cp_model.CpModel()
    days, per_day = instance.days, instance.per_day
    patients, occupants, nurses = instance.patients, instance.occupants, instance.nurses
    rooms = range(len(instance.room_ids))
    theaters = range(len(instance.theater_ids))
    w_age, w_skill, w_cont, w_load, w_open, w_transfer, w_delay, w_skip = instance.weights
    objective = []

    # пациенты: день, палата, операционная
    x, y, w, sched, pres, q = {}, {}, {}, [], {}, {}
    for p, patient in enumerate(patients):
        admit = [a for a in range(patient.release, min(days, instance.last_day(p) + 1))
                 if patient.duration <= instance.surgeon_time[patient.surgeon][a]
                 and any(patient.duration <= instance.theater_time[t][a] for t in theaters)]
        for a in admit:
            x[p, a] = m.new_bool_var(f"x{p}_{a}")
            for t in theaters:
                if patient.duration <= instance.theater_time[t][a]:
                    w[p, a, t] = m.new_bool_var(f"w{p}_{a}_{t}")
            m.add(sum(w[p, a, t] for t in theaters if (p, a, t) in w) == x[p, a])
        total = sum(x[p, a] for a in admit)
        sched.append(total)
        if patient.mandatory:
            m.add(total == 1)
        else:
            m.add(total <= 1)
            objective.append(w_skip * (1 - total))
        objective.extend(w_delay * (a - patient.release) * x[p, a] for a in admit)
        compatible = [r for r in rooms if r not in patient.incompatible]
        for r in compatible:
            y[p, r] = m.new_bool_var(f"y{p}_{r}")
        m.add(sum(y[p, r] for r in compatible) == total)
        for d in range(days):
            covering = [x[p, a] for a in admit if a <= d < a + patient.los]
            if not covering:
                continue
            pres[p, d] = sum(covering)
            for r in compatible:
                q[p, r, d] = m.new_bool_var(f"q{p}_{r}_{d}")
                m.add(q[p, r, d] <= y[p, r])
            m.add(sum(q[p, r, d] for r in compatible) == pres[p, d])

    # операционные и хирурги
    for d in range(days):
        loads = []
        for t in theaters:
            terms = [(patients[p].duration, w[p, d, t]) for p in range(len(patients)) if (p, d, t) in w]
            load = sum(c * var for c, var in terms)
            loads.append(load)
            if terms:
                m.add(load <= instance.theater_time[t][d])
                opened = m.new_bool_var(f"open{t}_{d}")
                for _, var in terms:
                    m.add(var <= opened)
                objective.append(w_open * opened)
        # симметрия: операционные с одинаковым временем в этот день взаимозаменяемы
        last: dict[int, object] = {}
        for t in theaters:
            available = instance.theater_time[t][d]
            if available in last:
                m.add(last[available] >= loads[t])
            last[available] = loads[t]
        for u in range(len(instance.surgeon_ids)):
            mine = [p for p, patient in enumerate(patients) if patient.surgeon == u and (p, d) in x]
            if not mine:
                continue
            m.add(sum(patients[p].duration * x[p, d] for p in mine) <= instance.surgeon_time[u][d])
            used = []
            for t in theaters:
                here = [w[p, d, t] for p in mine if (p, d, t) in w]
                if here:
                    var = m.new_bool_var(f"u{u}_{d}_{t}")
                    for item in here:
                        m.add(item <= var)
                    used.append(var)
            if len(used) > 1:
                extra = m.new_int_var(0, len(used) - 1, f"tr{u}_{d}")
                m.add(extra >= sum(used) - 1)
                objective.append(w_transfer * extra)

    # палаты: вместимость, пол, возраст
    fixed: dict[tuple[int, int], list[int]] = {}
    for o, occ in enumerate(occupants):
        for d in range(occ.los):
            fixed.setdefault((occ.room, d), []).append(o)
    occupied_by = {(r, d): [p for p in range(len(patients)) if (p, r, d) in q] for r in rooms for d in range(days)}
    for r in rooms:
        for d in range(days):
            present = occupied_by[r, d]
            stay = [occupants[o] for o in fixed.get((r, d), [])]
            m.add(sum(q[p, r, d] for p in present) + len(stay) <= instance.capacity[r])
            female = m.new_bool_var(f"g{r}_{d}")
            for occ in stay:
                m.add(female == (1 if occ.gender == "A" else 0))
            for p in present:
                m.add(q[p, r, d] <= (female if patients[p].gender == "A" else 1 - female))
            for k in range(instance.n_ages - 1):
                up, down = m.new_bool_var(f"up{r}_{d}_{k}"), m.new_bool_var(f"dn{r}_{d}_{k}")
                for occ in stay:
                    m.add((up if occ.age > k else down) == 1)
                for p in present:
                    m.add(q[p, r, d] <= (up if patients[p].age > k else down))
                diff = m.new_bool_var(f"age{r}_{d}_{k}")
                m.add(diff >= up + down - 1)
                objective.append(w_age * diff)

    # медсёстры
    z, v = {}, {}
    workload: dict[tuple[int, int], list] = {}  # (медсестра, смена) -> слагаемые
    levels_o = max((max(occ.skill, default=0) for occ in occupants), default=0)
    seen_o: dict[tuple[int, int], object] = {}
    for s in range(instance.shifts):
        d = s // per_day
        for r in rooms:
            for n in instance.available[s]:
                z[n, r, s] = m.new_bool_var(f"z{n}_{r}_{s}")
            cover = sum(z[n, r, s] for n in instance.available[s])
            m.add(cover <= 1)
            if (r, d) in fixed:
                m.add(cover == 1)
            for p in occupied_by[r, d]:
                m.add(cover >= q[p, r, d])
            for o in fixed.get((r, d), []):
                occ = occupants[o]
                for level in range(1, min(levels_o, occ.skill[s]) + 1):
                    objective.append(w_skill * (1 - sum(z[n, r, s] for n in instance.available[s]
                                                        if nurses[n].skill >= level)))
                for n in instance.available[s]:
                    workload.setdefault((n, s), []).append(occ.workload[s] * z[n, r, s])
                    if (o, n) not in seen_o:
                        seen_o[o, n] = m.new_bool_var(f"mo{o}_{n}")
                    m.add(z[n, r, s] <= seen_o[o, n])
    for o, occ in enumerate(occupants):
        mine = [var for (i, _), var in seen_o.items() if i == o]
        m.add(sum(mine) >= 1)
    objective.extend(w_cont * var for var in seen_o.values())

    for p, patient in enumerate(patients):
        seen: dict[int, object] = {}
        for s in range(instance.shifts):
            d = s // per_day
            if (p, d) not in pres:
                continue
            avail = instance.available[s]
            for n in avail:
                v[p, n, s] = m.new_bool_var(f"v{p}_{n}_{s}")
                if n not in seen:
                    seen[n] = m.new_bool_var(f"mp{p}_{n}")
                m.add(v[p, n, s] <= seen[n])
                for r in rooms:
                    if (p, r, d) in q:
                        m.add(v[p, n, s] >= z[n, r, s] + q[p, r, d] - 1)
            m.add(sum(v[p, n, s] for n in avail) == pres[p, d])
            # (индекс смены от начала пребывания, переменная поступления)
            rel = [(s - a * per_day, x[p, a]) for a in range(days) if (p, a) in x and a <= d < a + patient.los]
            for level in range(1, max(patient.skill) + 1):
                need = [var for k, var in rel if patient.skill[k] >= level]
                if not need:
                    continue
                short = m.new_bool_var(f"e{p}_{s}_{level}")
                m.add(short >= sum(need) - sum(v[p, n, s] for n in avail if nurses[n].skill >= level))
                objective.append(w_skill * short)
            top = max(patient.workload[k] for k, _ in rel)
            parts = []
            for n in avail:
                part = m.new_int_var(0, top, f"l{p}_{n}_{s}")
                m.add(part <= top * v[p, n, s])
                parts.append(part)
                workload.setdefault((n, s), []).append(part)
            m.add(sum(parts) == sum(patient.workload[k] * var for k, var in rel))
        if seen:
            m.add(sum(seen.values()) >= sched[p])
            objective.extend(w_cont * var for var in seen.values())

    # больше этого одна медсестра за смену получить не может: каждый человек учитывается один раз
    load_cap = sum(max(person.workload, default=0) for person in (*instance.patients, *instance.occupants))
    for (n, s), terms in workload.items():
        limit = nurses[n].max_load[s]
        excess = m.new_int_var(0, load_cap, f"ex{n}_{s}")
        m.add(excess >= sum(terms) - limit)
        objective.append(w_load * nurses[n].shifts.count(s) * excess)

    m.minimize(sum(objective))
    if hint:
        _add_hint(m, instance, x, y, w, z)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_workers = workers
    solver.parameters.random_seed = seed
    code = solver.solve(m)
    status = solver.status_name(code)
    if status == "MODEL_INVALID":
        raise RuntimeError(m.validate())
    bound = solver.best_objective_bound if status in ("OPTIMAL", "FEASIBLE", "UNKNOWN") else None
    if status not in ("OPTIMAL", "FEASIBLE"):
        return ExactResult(status, None, bound, solver.wall_time)

    solution = Solution()
    for (p, a, t), var in w.items():
        if solver.value(var):
            room = next(r for r in rooms if (p, r) in y and solver.value(y[p, r]))
            solution.patients[p] = (a, room, t)
    occupied = set(fixed)
    for p, (a, room, _) in solution.patients.items():
        occupied |= {(room, d) for d in range(a, min(days, a + patients[p].los))}
    solution.nurses = sorted((n, s, r) for (n, r, s), var in z.items()
                             if (r, s // per_day) in occupied and solver.value(var))
    result = evaluate(instance, solution)
    value = result.total_cost
    if not result.feasible or value > round(solver.objective_value) or (
            status == "OPTIMAL" and value != round(solver.objective_value)):
        raise RuntimeError(f"модель расходится с оценщиком: статус {status}, цель {solver.objective_value}, "
                           f"оценщик {value}, нарушения {result.violations}")
    return ExactResult(status, value, bound, solver.wall_time, solution, result)


def _add_hint(m, instance: Instance, x, y, w, z) -> None:
    """Подсказка решателю: жадное решение, если оно допустимо."""
    start = greedy(instance, restarts=20)
    if not evaluate(instance, start).feasible:
        return
    for (p, a), var in x.items():
        m.add_hint(var, p in start.patients and start.patients[p][0] == a)
    for (p, r), var in y.items():
        m.add_hint(var, p in start.patients and start.patients[p][1] == r)
    for (p, a, t), var in w.items():
        m.add_hint(var, start.patients.get(p, (None, None, None))[::2] == (a, t))
    chosen = {(n, r, s) for n, s, r in start.nurses}
    for key, var in z.items():
        m.add_hint(var, key in chosen)
