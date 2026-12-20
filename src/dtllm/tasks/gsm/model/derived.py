"""Производные величины цепи: cum_cost, cum_std, max_time, z, coef.

Режим aggregation="moncayo" строго воспроизводит main.py (строки 51-131): обход по
устойчивой сортировке стадий по rel_depth (при равенстве порядок строк листа), без учёта
реальной топологии, поэтому при rel_depth[i] <= rel_depth[j] на дуге (i, j) значение
может быть неполным. Режим "topological": та же семантика с кратностью путей, но в
топологическом порядке (cum_cost) и обратном топологическом (cum_std).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from scipy.stats import norm

from dtllm.tasks.gsm.canon.load import Chain

HOLDING_RATE = 0.2


@dataclass(frozen=True)
class Derived:
    aggregation: str
    cum_cost: dict[str, float]
    cum_std: dict[str, float]
    max_time: dict[str, float]
    coef: dict[str, float]
    z: float
    sinks: tuple[str, ...]  # стадии без преемников (с предшественниками), как stage_no_successor


def topological_order(chain: Chain) -> list[str]:
    """Детерминированный порядок Кана: среди готовых стадий выбирается первая по строкам листа."""
    import heapq

    indeg = {s.id: 0 for s in chain.stages}
    succ: dict[str, list[str]] = {s.id: [] for s in chain.stages}
    for a, b in chain.arcs:
        succ[a].append(b)
        indeg[b] += 1
    heap = [chain.index[i] for i, d in indeg.items() if d == 0]
    heapq.heapify(heap)
    order = []
    while heap:
        v = chain.stages[heapq.heappop(heap)].id
        order.append(v)
        for w in succ[v]:
            indeg[w] -= 1
            if indeg[w] == 0:
                heapq.heappush(heap, chain.index[w])
    return order


def _aggregate_moncayo(chain, preds, succs, cum_cost, cum_std):
    ids = [s.id for s in chain.stages]
    asc = sorted(ids, key=lambda i: chain.stage(i).rel_depth)  # устойчивая
    for a in asc:
        for p in preds[a]:
            cum_std[p] = math.sqrt(cum_std[p] ** 2 + cum_std[a] ** 2)
    desc = sorted(ids, key=lambda i: chain.stage(i).rel_depth, reverse=True)  # reverse сохраняет порядок равных
    for a in desc:
        for s in succs[a]:
            cum_cost[s] += cum_cost[a]


def _aggregate_topological(chain, preds, succs, cum_cost, cum_std):
    topo = topological_order(chain)
    for a in reversed(topo):
        for p in preds[a]:
            cum_std[p] = math.sqrt(cum_std[p] ** 2 + cum_std[a] ** 2)
    for a in topo:
        for s in succs[a]:
            cum_cost[s] += cum_cost[a]


def compute_derived(chain: Chain, aggregation: str = "moncayo") -> Derived:
    if aggregation not in ("moncayo", "topological"):
        raise ValueError(f"неизвестная агрегация: {aggregation!r}")
    preds: dict[str, list[str]] = {s.id: [] for s in chain.stages}
    succs: dict[str, list[str]] = {s.id: [] for s in chain.stages}
    for a, b in chain.arcs:  # порядок дуг = порядок строк листа LL
        succs[a].append(b)
        preds[b].append(a)
    cum_cost = {s.id: s.stage_cost for s in chain.stages}
    cum_std = {s.id: s.std_dev_demand for s in chain.stages}
    if aggregation == "moncayo":
        _aggregate_moncayo(chain, preds, succs, cum_cost, cum_std)
    else:
        _aggregate_topological(chain, preds, succs, cum_cost, cum_std)

    max_time: dict[str, float] = {}
    for v in topological_order(chain):
        t = chain.stage(v).stage_time
        max_time[v] = t + (max(max_time[p] for p in preds[v]) if preds[v] else 0.0)

    sinks = tuple(s.id for s in chain.stages if preds[s.id] and not succs[s.id])
    z = float(norm.ppf(max(chain.stage(i).service_level for i in sinks)))
    coef = {i: HOLDING_RATE * z * cum_cost[i] * cum_std[i] for i in cum_cost}
    return Derived(aggregation, cum_cost, cum_std, max_time, coef, z, sinks)
