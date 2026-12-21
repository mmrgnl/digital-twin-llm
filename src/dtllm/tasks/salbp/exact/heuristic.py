"""Простая эвристика SALBP-1: станционно-ориентированное заполнение по правилам приоритета.

Нужна точному солверу для верхней границы и подсказки (hint). Правила: максимальный позиционный вес
(время задачи + время всех преемников), наибольшее время, наибольшее число преемников. Берётся лучшее.
"""

from __future__ import annotations

from dtllm.tasks.salbp.canon.load import Instance
from dtllm.tasks.salbp.model.graph import descendant_masks, mask_time

RULES = ("positional_weight", "longest_time", "most_successors")


def station_oriented(inst: Instance, rule: str = "positional_weight") -> dict[int, int]:
    n, c = inst.n, inst.cycle_time
    desc = descendant_masks(inst)
    if rule == "positional_weight":
        key = [inst.times[j] + mask_time(inst.times, desc[j]) for j in range(n)]
    elif rule == "longest_time":
        key = list(inst.times)
    elif rule == "most_successors":
        key = [bin(d).count("1") for d in desc]
    else:
        raise ValueError(rule)
    remaining_preds = [len(p) for p in inst.preds]
    assigned: dict[int, int] = {}
    station = 1
    load = 0
    while len(assigned) < n:
        cand = [v for v in range(1, n + 1)
                if v not in assigned and remaining_preds[v - 1] == 0 and load + inst.times[v - 1] <= c]
        if not cand:
            if load == 0:
                raise ValueError("задача длиннее такта: экземпляр не имеет решения")
            station += 1
            load = 0
            continue
        v = max(cand, key=lambda x: (key[x - 1], -x))
        assigned[v] = station
        load += inst.times[v - 1]
        for s in inst.succs[v - 1]:
            remaining_preds[s - 1] -= 1
    return assigned


def best_heuristic(inst: Instance) -> tuple[dict[int, int], str]:
    best = None
    for rule in RULES:
        a = station_oriented(inst, rule)
        m = max(a.values())
        if best is None or m < best[0]:
            best = (m, a, rule)
    return best[1], best[2]
