"""Оценщик SALBP-1: допустимость, число станций, простой, нарушения.

Решение — отображение задача -> номер станции (1..). Допустимо, если каждой задаче назначена ровно одна
станция (ключи словаря — ровно 1..n), станции — целые >= 1, для каждого ребра (i, j) станция i <= станции j,
загрузка каждой станции <= времени такта. Цель — число станций m = максимальный номер станции (пустые
промежуточные станции считаются: они увеличивают m). Вторичные метрики: суммарный простой m*c - sum t,
доля простоя, индекс сглаженности SI = sqrt(sum_k (max load - load_k)^2).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping

from dtllm.tasks.salbp.canon.load import Instance


@dataclass(frozen=True)
class Violation:
    kind: str  # unknown_task | missing_task | bad_station | precedence | capacity
    detail: dict

    def to_dict(self) -> dict:
        return {"kind": self.kind, **self.detail}


@dataclass(frozen=True)
class Evaluation:
    feasible: bool
    n_stations: int | None  # None, если назначения неполны или станции некорректны
    idle_time: int | None
    idle_share: float | None
    smoothness: float | None
    loads: tuple[int, ...]
    violations: tuple[Violation, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict:
        return {
            "feasible": self.feasible, "n_stations": self.n_stations, "idle_time": self.idle_time,
            "idle_share": self.idle_share, "smoothness": self.smoothness, "loads": list(self.loads),
            "violations": [v.to_dict() for v in self.violations],
        }


def evaluate(inst: Instance, assignment: Mapping[int, int], max_violations: int | None = None) -> Evaluation:
    """Оценить назначение. Не бросает исключений на неверных данных: всё попадает в нарушения."""
    viol: list[Violation] = []
    n = inst.n
    valid: dict[int, int] = {}
    for task, st in assignment.items():
        if isinstance(task, bool) or not isinstance(task, int) or not 1 <= task <= n:
            viol.append(Violation("unknown_task", {"task": task}))
        elif isinstance(st, bool) or not isinstance(st, int) or st < 1:
            viol.append(Violation("bad_station", {"task": task, "station": st}))
        else:
            valid[task] = st
    for task in range(1, n + 1):
        if task not in assignment:
            viol.append(Violation("missing_task", {"task": task}))
    complete = len(valid) == n and not viol
    m = max(valid.values()) if valid else 0
    loads = [0] * m
    for task, st in valid.items():
        loads[st - 1] += inst.times[task - 1]
    for k, load in enumerate(loads, start=1):
        if load > inst.cycle_time:
            viol.append(Violation("capacity", {"station": k, "load": load, "cycle_time": inst.cycle_time}))
    for i, j in inst.edges:
        if i in valid and j in valid and valid[i] > valid[j]:
            viol.append(Violation("precedence", {"pred": i, "succ": j, "pred_station": valid[i], "succ_station": valid[j]}))
    if max_violations is not None:
        viol = viol[:max_violations]
    feasible = not viol
    if complete:
        idle = m * inst.cycle_time - inst.total_time
        top = max(loads)
        si = math.sqrt(sum((top - x) ** 2 for x in loads))
        return Evaluation(feasible, m, idle, idle / (m * inst.cycle_time), si, tuple(loads), tuple(viol))
    return Evaluation(False, None, None, None, None, tuple(loads), tuple(viol))


def assignment_from_list(stations: list[int]) -> dict[int, int]:
    """stations[i] — станция задачи i+1 (формат письма Scholl: «Bowman 20 5 1 2 3 4 3 4 5 4»)."""
    return {i + 1: s for i, s in enumerate(stations)}
