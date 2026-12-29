"""Декодеры приоритетов SALBP-1: по вектору приоритетов строят допустимое назначение.

- `station`: станционно-ориентированный (станции заполняются по очереди, из готовых задач, помещающихся в
  остаток такта, берётся с наибольшим приоритетом);
- `task`: задачно-ориентированный (задачи берутся из готовых по приоритету и ставятся на самую раннюю
  станцию не раньше станции предшественников, где хватает места).
Направление `backward`: тот же декодер на обращённом графе, станции затем переворачиваются. Решение всегда
допустимо (время каждой задачи не больше такта).
"""

from __future__ import annotations

from dtllm.tasks.salbp.canon.load import Instance
from dtllm.tasks.salbp.model.graph import descendant_masks, earliest_stations, mask_time

KEYS = ("positional_weight", "longest_time", "most_successors", "most_immediate_successors",
        "shortest_time", "earliest_station", "backward_positional_weight")


def reversed_instance(inst: Instance) -> Instance:
    return Instance(inst.instance_id, inst.set, inst.name, inst.cycle_time, inst.times,
                    tuple((j, i) for i, j in inst.edges))


def key_vector(inst: Instance, key: str) -> list[float]:
    """Приоритеты задач (больше = раньше) и направление: ключ `backward_*` считается на обращённом графе."""
    n = inst.n
    if key == "positional_weight":
        desc = descendant_masks(inst)
        return [inst.times[j] + mask_time(inst.times, desc[j]) for j in range(n)]
    if key == "backward_positional_weight":
        return key_vector(reversed_instance(inst), "positional_weight")
    if key == "longest_time":
        return [float(t) for t in inst.times]
    if key == "shortest_time":
        return [-float(t) for t in inst.times]
    if key == "most_successors":
        return [float(bin(d).count("1")) for d in descendant_masks(inst)]
    if key == "most_immediate_successors":
        return [float(len(s)) for s in inst.succs]
    if key == "earliest_station":
        return [-float(e) for e in earliest_stations(inst)]
    raise ValueError(f"неизвестный ключ приоритета: {key!r}; допустимы {KEYS}")


def decode_station(inst: Instance, prio: list[float]) -> dict[int, int]:
    n, c = inst.n, inst.cycle_time
    remaining = [len(p) for p in inst.preds]
    assigned: dict[int, int] = {}
    station, load = 1, 0
    ready = {v for v in range(1, n + 1) if remaining[v - 1] == 0}
    while len(assigned) < n:
        cand = [v for v in ready if load + inst.times[v - 1] <= c]
        if not cand:
            if load == 0:
                raise ValueError("задача длиннее такта")
            station, load = station + 1, 0
            continue
        v = max(cand, key=lambda x: (prio[x - 1], -x))
        assigned[v] = station
        load += inst.times[v - 1]
        ready.discard(v)
        for s in inst.succs[v - 1]:
            remaining[s - 1] -= 1
            if remaining[s - 1] == 0:
                ready.add(s)
    return assigned


def decode_task(inst: Instance, prio: list[float]) -> dict[int, int]:
    n, c = inst.n, inst.cycle_time
    remaining = [len(p) for p in inst.preds]
    assigned: dict[int, int] = {}
    loads: list[int] = []
    ready = {v for v in range(1, n + 1) if remaining[v - 1] == 0}
    while ready:
        v = max(ready, key=lambda x: (prio[x - 1], -x))
        ready.discard(v)
        k = max((assigned[p] for p in inst.preds[v - 1]), default=1)
        while k <= len(loads) and loads[k - 1] + inst.times[v - 1] > c:
            k += 1
        if k > len(loads):
            loads.extend([0] * (k - len(loads)))
        loads[k - 1] += inst.times[v - 1]
        assigned[v] = k
        for s in inst.succs[v - 1]:
            remaining[s - 1] -= 1
            if remaining[s - 1] == 0:
                ready.add(s)
    return assigned


def decode(inst: Instance, prio: list[float], orientation: str = "station", backward: bool = False) -> dict[int, int]:
    """Назначение по приоритетам; при `backward` приоритеты относятся к обращённому графу."""
    if orientation not in ("station", "task"):
        raise ValueError("orientation: station или task")
    work = reversed_instance(inst) if backward else inst
    fn = decode_station if orientation == "station" else decode_task
    a = fn(work, prio)
    if backward:
        m = max(a.values())
        a = {v: m + 1 - s for v, s in a.items()}
    return a


def rule_solution(inst: Instance, rule: str, orientation: str = "station") -> dict[int, int]:
    """Решение по именованному правилу приоритета."""
    return decode(inst, key_vector(inst, rule), orientation, backward=rule.startswith("backward_"))
