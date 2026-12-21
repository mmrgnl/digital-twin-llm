"""Нижние границы числа станций SALBP-1 (стандартные, Scholl 1999 гл. 2.2.3).

LB1 = ceil(sum t / c); LB2 = |t > c/2| + ceil(|t = c/2| / 2); LB3 (Johnson 1988): веса 1, 2/3, 1/2, 1/3, 0;
LB_prec = max_j E_j, где E_j = ceil((t_j + сумма времён всех предшественников) / c).
Все вычисления целочисленные (веса LB3 умножены на 6).
"""

from __future__ import annotations

from dtllm.tasks.salbp.canon.load import Instance
from dtllm.tasks.salbp.model.graph import earliest_stations


def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def lb1(inst: Instance) -> int:
    return max(1, _ceil_div(inst.total_time, inst.cycle_time))


def lb2(inst: Instance) -> int:
    c = inst.cycle_time
    big = sum(1 for t in inst.times if 2 * t > c)
    half = sum(1 for t in inst.times if 2 * t == c)
    return max(1, big + _ceil_div(half, 2))


def lb3(inst: Instance) -> int:
    c = inst.cycle_time
    w6 = 0
    for t in inst.times:
        if 3 * t > 2 * c:
            w6 += 6
        elif 3 * t == 2 * c:
            w6 += 4
        elif 3 * t > c:
            w6 += 3
        elif 3 * t == c:
            w6 += 2
    return max(1, _ceil_div(w6, 6))


def lb_precedence(inst: Instance) -> int:
    return max(1, max(earliest_stations(inst)))


def lower_bounds(inst: Instance) -> dict[str, int]:
    out = {"lb1": lb1(inst), "lb2": lb2(inst), "lb3": lb3(inst), "lb_prec": lb_precedence(inst)}
    out["best"] = max(out.values())
    return out
