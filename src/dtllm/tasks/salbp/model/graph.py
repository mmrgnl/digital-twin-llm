"""Производные графа предшествования: транзитивное замыкание, окна станций.

Замыкание на целочисленных битовых масках (быстро для n до 1000).
"""

from __future__ import annotations

from dtllm.tasks.salbp.canon.load import Instance, topological_order


def topo(inst: Instance) -> list[int]:
    return topological_order(inst.n, inst.edges)


def ancestor_masks(inst: Instance) -> list[int]:
    """Маска всех (транзитивных) предшественников задачи i+1: бит k-1 = задача k."""
    anc = [0] * inst.n
    for v in topo(inst):
        m = 0
        for p in inst.preds[v - 1]:
            m |= anc[p - 1] | (1 << (p - 1))
        anc[v - 1] = m
    return anc


def descendant_masks(inst: Instance) -> list[int]:
    desc = [0] * inst.n
    for v in reversed(topo(inst)):
        m = 0
        for s in inst.succs[v - 1]:
            m |= desc[s - 1] | (1 << (s - 1))
        desc[v - 1] = m
    return desc


def mask_time(times, mask: int) -> int:
    total = 0
    k = 0
    while mask:
        low = mask & -mask
        k = low.bit_length() - 1
        total += times[k]
        mask ^= low
    return total


def earliest_stations(inst: Instance) -> list[int]:
    """E_j = ceil((t_j + сумма времён всех предшественников) / c): раньше этой станции j поставить нельзя."""
    c = inst.cycle_time
    return [-(-(inst.times[j] + mask_time(inst.times, a)) // c) for j, a in enumerate(ancestor_masks(inst))]


def tails(inst: Instance) -> list[int]:
    """t_j + сумма времён всех преемников."""
    return [inst.times[j] + mask_time(inst.times, d) for j, d in enumerate(descendant_masks(inst))]


def latest_stations(inst: Instance, m: int) -> list[int]:
    """L_j при числе станций m: m + 1 - ceil((t_j + сумма времён преемников) / c)."""
    c = inst.cycle_time
    return [m + 1 - (-(-t // c)) for t in tails(inst)]


def order_strength(inst: Instance) -> float:
    """Доля пар (i, j) в транзитивном замыкании: |замыкание| / (n (n - 1) / 2)."""
    if inst.n < 2:
        return 0.0
    pairs = sum(bin(a).count("1") for a in ancestor_masks(inst))
    return pairs / (inst.n * (inst.n - 1) / 2)
