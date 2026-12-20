"""Простые методы без LLM: случайный поиск, покоординатный спуск, отжиг, правила, шлифовка.

Все методы работают поверх `BudgetedEvaluator` (бюджет K вызовов оценщика), стартуют из общего
старта (`baselines.common_start`, оценка старта списывает бюджет), делают ходы над решением и
чинят допустимость общей функцией `repair`. Недетерминизм только через `random.Random(seed)`.
"""

from __future__ import annotations

import math
from random import Random

from .budgeted import BudgetedEvaluator, BudgetExhausted
from .params import AnnealingParams, CoordinateDescentParams, PolishParams, RandomSearchParams, SimpleRulesParams
from .structure import Structure, bounds_s, repair_lists

Lists = tuple[list[int], list[int]]
_REL = 1e-12


def _better(new: float, old: float) -> bool:
    return new < old - _REL * max(1.0, abs(old))


def random_full(st: Structure, rng: Random) -> Lists:
    """Полностью случайное допустимое решение: S равномерно в границах, SI и допустимость чинит repair."""
    S = [rng.randint(0, st.s_cap(j)) if st.s_cap(j) > 0 else 0 for j in range(st.n)]
    return repair_lists(st, S, [0] * st.n)


def _apply(st: Structure, S: list[int], SI: list[int], changes: list[tuple[int, str, int]]) -> Lists:
    S2, SI2 = S[:], SI[:]
    for j, var, value in changes:
        if var == "s":
            S2[j] = value
        else:
            SI2[j] = value
    return repair_lists(st, S2, SI2)


def _tick(ev: BudgetedEvaluator, counter: list[int], limit: int) -> None:
    """Предохранитель циклов без оценок (когда ход после ремонта не меняет решение)."""
    counter[0] += 1
    if counter[0] > limit:
        raise BudgetExhausted


# ---------- случайный поиск ----------

def random_search(ev: BudgetedEvaluator, start: Lists, rng: Random, p: RandomSearchParams) -> None:
    st = ev.st
    S, SI = start
    cost = ev.evaluate(S, SI)
    cur_cost = math.inf if cost is None else cost
    idle = [0]
    while True:
        _tick(ev, idle, 50 * ev.budget + 100)
        if rng.random() < p.full_prob:
            cand = random_full(st, rng)
        else:
            changes = []
            for j in rng.sample(range(st.n), min(p.patch_size, st.n)):
                if st.is_source[j] or rng.random() < 0.5:
                    changes.append((j, "s", rng.randint(0, max(0, st.s_cap(j)))))
                else:
                    changes.append((j, "si", rng.randint(0, max(0, st.ub_si[j]))))
            cand = _apply(st, S, SI, changes)
        if cand == (S, SI):
            continue
        c = ev.evaluate(*cand)
        if c is not None and _better(c, cur_cost):
            (S, SI), cur_cost = cand, c


# ---------- покоординатный спуск ----------

def _coords(st: Structure) -> list[tuple[int, str]]:
    return [(j, "s") for j in range(st.n)] + [(j, "si") for j in range(st.n) if not st.is_source[j]]


def pattern_search(ev: BudgetedEvaluator, S: list[int], SI: list[int], cost: float, rng: Random,
                   step_frac: float, order: str, stop_used: int) -> tuple[Lists, float]:
    """Покоординатный спуск с уменьшением шага; до `stop_used` списанных оценок или локального минимума."""
    st = ev.st
    coords = _coords(st)
    max_range = max([st.range_s(j) for j in range(st.n)] + [st.range_si(j) for j in range(st.n) if not st.is_source[j]])
    frac_min = 1.0 / max_range
    frac = max(step_frac, frac_min)
    idle = [0]
    while ev.used < stop_used:
        if order == "coef":
            ordered = sorted(coords, key=lambda c: (-st.coef[c[0]], rng.random()))
        else:
            ordered = coords[:]
            rng.shuffle(ordered)
        improved = False
        for j, var in ordered:
            if ev.used >= stop_used:
                break
            rng_j = st.range_s(j) if var == "s" else st.range_si(j)
            d = max(1, math.ceil(frac * rng_j))
            current = S[j] if var == "s" else SI[j]
            for sign in (1, -1):
                _tick(ev, idle, 200 * ev.budget + 1000)
                cand = _apply(st, S, SI, [(j, var, current + sign * d)])
                if cand == (S, SI):
                    continue
                c = ev.evaluate(*cand)
                if c is not None and _better(c, cost):
                    (S, SI), cost = cand, c
                    improved = True
                    break
        if not improved:
            if frac <= frac_min:
                break
            frac = max(frac_min, frac / 2)
    return (S, SI), cost


def coordinate_descent(ev: BudgetedEvaluator, start: Lists, rng: Random, p: CoordinateDescentParams) -> None:
    st = ev.st
    if p.n_starts < 1 or p.order not in ("coef", "random"):
        raise ValueError("coordinate_descent: n_starts >= 1, order: coef | random.")
    for k in range(p.n_starts):
        left = p.n_starts - k
        share = math.ceil(ev.remaining / left)
        stop_used = ev.used + share
        S, SI = start if k == 0 else random_full(st, rng)
        cost = ev.evaluate(S, SI)
        if cost is None:
            continue
        pattern_search(ev, S, SI, cost, rng, p.step_frac, p.order, stop_used)
        if ev.remaining <= 0:
            return


def moncayo_polish(ev: BudgetedEvaluator, warm: Lists, rng: Random, p: PolishParams) -> None:
    S, SI = repair_lists(ev.st, *warm)
    cost = ev.evaluate(S, SI)
    if cost is None:
        return
    pattern_search(ev, S, SI, cost, rng, p.step_frac, p.order, ev.budget)


# ---------- имитация отжига ----------

def simulated_annealing(ev: BudgetedEvaluator, start: Lists, rng: Random, p: AnnealingParams) -> None:
    st = ev.st
    if not (p.t0 > 0 and p.t_final > 0):
        raise ValueError("simulated_annealing: температуры положительные.")
    S, SI = start
    cost = ev.evaluate(S, SI)
    if cost is None:
        return
    horizon = max(1, ev.budget - 1)
    idle = [0]
    while True:
        _tick(ev, idle, 50 * ev.budget + 100)
        temp = p.t0 * (p.t_final / p.t0) ** (min(ev.used, horizon) / horizon)
        j = rng.randrange(st.n)
        var = "s" if st.is_source[j] or rng.random() < 0.5 else "si"
        span = st.range_s(j) if var == "s" else st.range_si(j)
        step = rng.randint(1, max(1, math.ceil(p.step_frac * span)))
        current = S[j] if var == "s" else SI[j]
        cand = _apply(st, S, SI, [(j, var, current + rng.choice((-1, 1)) * step)])
        if cand == (S, SI):
            continue
        c = ev.evaluate(*cand)
        if c is None:
            continue
        delta = (c - cost) / max(abs(cost), 1e-12)
        if delta <= 0 or rng.random() < math.exp(-delta / temp):
            (S, SI), cost = cand, c


# ---------- простые правила ----------

def rule_zero(st: Structure) -> Lists:
    """Все S = 0 (SI = 0); в модели moncayo ремонт поднимает S там, где этого требует скрытая граница."""
    return repair_lists(st, [0] * st.n, [0] * st.n)


def rule_sinks_only(st: Structure) -> Lists:
    """Запас только у стоков: у всех стадий с преемниками tau = 0 (S = SI + T, срезанное целой частью),
    у стока S = наибольшее допустимое (клиентский предел), SI = максимум S предшественников."""
    S = [0] * st.n
    SI = [0] * st.n
    for j in st.topo:
        si = 0 if st.is_source[j] else max(S[p] for p in st.preds[j])
        lo, hi = bounds_s(st, j, si)
        S[j], SI[j] = hi, si  # у стока hi = min(границы, клиентский предел), у остальных hi даёт tau < 1
        if lo > hi:
            S[j] = lo
    return repair_lists(st, S, SI)


RULES = {"zero": rule_zero, "sinks_only": rule_sinks_only}


def simple_rules(ev: BudgetedEvaluator, p: SimpleRulesParams) -> None:
    for name in p.rules:
        if name not in RULES:
            raise ValueError(f"simple_rules: неизвестное правило {name!r}.")
        ev.evaluate(*RULES[name](ev.st))
