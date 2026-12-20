"""Структура цепи для простых методов и общий ремонт допустимости `repair`.

`Structure` держит индексы цепи в одном месте (предшественники, топологический порядок, границы
S и SI по модели оценки). `repair(chain, solution, model)` превращает любое целочисленное
решение в допустимое по тем же правилам, что и `model.evaluate`, меняя его как можно меньше:

1. значения округляются и обрезаются в границы; у источников SI = 0;
2. проход по топологическому порядку: SI стадии не меньше максимума S предшественников
   (дуговое ограничение), затем S обрезается в диапазон [lo, hi]: hi = min(floor(max_time),
   floor(SI + T), клиентский предел у стока), lo = 0 (в модели moncayo не ниже нижней границы,
   которую даёт скрытое ограничение tau <= max_time - T);
3. если у какой-то стадии lo > hi (клиентский предел у стока не достижим при большом S
   предшественников), у этой стадии и всех её предков S берётся минимальным (как в общем
   старте) и проход повторяется. Минимальное решение допустимо у всех цепей набора.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from dtllm.tasks.gsm.canon.load import Chain
from dtllm.tasks.gsm.model.derived import Derived, compute_derived, topological_order
from dtllm.tasks.gsm.model.evaluate import MODELS

TOL = 1e-9


@dataclass
class Structure:
    chain: Chain
    model: str
    derived: Derived
    ids: list[str]
    pos: dict[str, int]
    preds: list[list[int]]
    succs: list[list[int]]
    topo: list[int]
    T: list[float]
    mt: list[float]
    coef: list[float]
    ub_s: list[int]           # floor(max_time)
    ub_si: list[int]          # floor(max_time - T)
    sink_cap: list[int | None]  # floor(max_service_time) у стоков, иначе None
    is_source: list[bool]
    hidden: list[bool]        # действует скрытая граница tau <= max_time - T (moncayo, есть предшественники)

    @property
    def n(self) -> int:
        return len(self.ids)

    def s_cap(self, j: int) -> int:
        """Верхняя граница S (без связи с SI): границы стадии и клиентский предел."""
        cap = self.sink_cap[j]
        return self.ub_s[j] if cap is None else min(self.ub_s[j], cap)

    def range_s(self, j: int) -> int:
        return max(1, self.s_cap(j))

    def range_si(self, j: int) -> int:
        return max(1, self.ub_si[j])


_CACHE: dict[tuple[int, str], Structure] = {}


def structure(chain: Chain, model: str) -> Structure:
    """Структура цепи для модели (кэшируется по объекту цепи)."""
    if model not in MODELS:
        raise ValueError(f"неизвестная модель оценки: {model!r}")
    key = (id(chain), model)
    cached = _CACHE.get(key)
    if cached is not None and cached.chain is chain:
        return cached
    if len(_CACHE) > 256:
        _CACHE.clear()
    derived = compute_derived(chain, MODELS[model])
    ids = [s.id for s in chain.stages]
    pos = {i: k for k, i in enumerate(ids)}
    preds: list[list[int]] = [[] for _ in ids]
    succs: list[list[int]] = [[] for _ in ids]
    for a, b in chain.arcs:
        preds[pos[b]].append(pos[a])
        succs[pos[a]].append(pos[b])
    topo = [pos[i] for i in topological_order(chain)]
    st = Structure(
        chain=chain, model=model, derived=derived, ids=ids, pos=pos, preds=preds, succs=succs, topo=topo,
        T=[chain.stage(i).stage_time for i in ids],
        mt=[derived.max_time[i] for i in ids],
        coef=[derived.coef[i] for i in ids],
        ub_s=[math.floor(derived.max_time[i] + TOL) for i in ids],
        ub_si=[math.floor(derived.max_time[i] - chain.stage(i).stage_time + TOL) for i in ids],
        sink_cap=[math.floor(chain.stage(i).max_service_time + TOL) if not succs[pos[i]] else None for i in ids],
        is_source=[not preds[k] for k in range(len(ids))],
        hidden=[model == "moncayo" and bool(preds[k]) for k in range(len(ids))],
    )
    _CACHE[key] = st
    return st


def _as_int(value: object) -> int:
    try:
        v = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0
    if v != v or v in (math.inf, -math.inf):
        return 0
    return int(round(v))


def ancestors(st: Structure, j: int) -> set[int]:
    seen: set[int] = set()
    stack = list(st.preds[j])
    while stack:
        v = stack.pop()
        if v not in seen:
            seen.add(v)
            stack.extend(st.preds[v])
    return seen


def bounds_s(st: Structure, j: int, si: int) -> tuple[int, int]:
    """[lo, hi] допустимых S стадии j при данном SI (lo > hi: неразрешимо при этом SI)."""
    hi = min(st.s_cap(j), math.floor(si + st.T[j] + TOL))
    lo = 0
    if st.hidden[j]:
        lo = max(0, math.ceil(si + st.T[j] - (st.mt[j] - st.T[j]) - TOL))
    return lo, hi


def forward(st: Structure, s_in: list[int], si_in: list[int], minimal: set[int]
            ) -> tuple[list[int], list[int], list[int]]:
    """Один проход ремонта. Возвращает (S, SI, список стадий с lo > hi)."""
    S = [0] * st.n
    SI = [0] * st.n
    failed: list[int] = []
    for j in st.topo:
        if st.is_source[j]:
            si = 0
        else:
            floor_si = max(S[p] for p in st.preds[j])
            si = floor_si if j in minimal else max(floor_si, min(max(si_in[j], 0), st.ub_si[j]))
        lo, hi = bounds_s(st, j, si)
        if lo > hi:
            failed.append(j)
            s = lo
        else:
            s = lo if j in minimal else min(max(s_in[j], lo), hi)
        S[j], SI[j] = s, si
    return S, SI, failed


def repair_lists(st: Structure, s_in: list[int], si_in: list[int]) -> tuple[list[int], list[int]]:
    minimal: set[int] = set()
    for _ in range(st.n + 2):
        S, SI, failed = forward(st, s_in, si_in, minimal)
        if not failed:
            return S, SI
        before = len(minimal)
        for j in failed:
            minimal |= ancestors(st, j) | {j}
        if len(minimal) == before:
            raise ValueError(f"цепь {st.chain.chain_id}: ремонт невозможен у стадии {st.ids[failed[0]]}.")
    raise ValueError(f"цепь {st.chain.chain_id}: ремонт не сошёлся.")


def to_lists(st: Structure, solution: dict) -> tuple[list[int], list[int]]:
    S_map, SI_map = solution.get("S", {}), solution.get("SI", {})
    return ([_as_int(S_map.get(i, 0)) for i in st.ids], [_as_int(SI_map.get(i, 0)) for i in st.ids])


def to_solution(st: Structure, S: list[int], SI: list[int]) -> dict[str, dict[str, int]]:
    return {"S": {i: S[k] for k, i in enumerate(st.ids)}, "SI": {i: SI[k] for k, i in enumerate(st.ids)}}


def repair(chain: Chain, solution: dict, model: str = "moncayo") -> dict[str, dict[str, int]]:
    """Ближайшее допустимое целое решение (см. описание модуля); входное решение не меняется."""
    st = structure(chain, model)
    s_in, si_in = to_lists(st, solution)
    return to_solution(st, *repair_lists(st, s_in, si_in))
