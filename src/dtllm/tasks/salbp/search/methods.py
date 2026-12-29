"""Простые методы B с бюджетом K оценок: правила приоритета, случайные приоритеты, локальный спуск, отжиг."""

from __future__ import annotations

import math
from random import Random

from dtllm.tasks.salbp.canon.load import Instance
from dtllm.tasks.salbp.model.evaluate import Evaluation
from dtllm.tasks.salbp.model.start import common_start

from .budgeted import BudgetedEvaluator, BudgetExhausted
from .decode import decode, key_vector, rule_solution
from .params import AnnealingParams, LocalSearchParams, PriorityRulesParams, RandomPriorityParams


def priority_rules(ev: BudgetedEvaluator, p: PriorityRulesParams) -> None:
    for rule in p.rules:
        for orientation in p.orientations:
            ev.evaluate(rule_solution(ev.inst, rule, orientation))


def random_priority(ev: BudgetedEvaluator, rng: Random, p: RandomPriorityParams) -> None:
    inst = ev.inst
    base = key_vector(inst, p.rule)
    lo, hi = min(base), max(base)
    span = (hi - lo) or 1.0
    norm = [(x - lo) / span for x in base]
    backward = p.rule.startswith("backward_")
    ev.evaluate(decode(inst, norm, p.orientation, backward))  # первый сэмпл: без шума
    while True:
        prio = [x + p.noise * rng.random() for x in norm]
        ev.evaluate(decode(inst, prio, p.orientation, backward))


def energy(inst: Instance, e: Evaluation) -> float:
    """m - sum(load^2) / (c * sum t): меньше лучше; лексикографически (m, концентрация загрузки)."""
    sq = sum(x * x for x in e.loads)
    return e.n_stations - sq / (inst.cycle_time * inst.total_time) if inst.total_time else float(e.n_stations)


class _State:
    """Допустимое назначение с загрузками станций и быстрым выбором допустимых ходов."""

    def __init__(self, inst: Instance, assignment: dict[int, int]) -> None:
        self.inst = inst
        self.st = dict(assignment)
        self.loads = [0] * (max(assignment.values()) + 1)
        for v, s in assignment.items():
            self.loads[s] += inst.times[v - 1]

    def window(self, v: int) -> tuple[int, int]:
        inst = self.inst
        lo = max((self.st[p] for p in inst.preds[v - 1]), default=1)
        hi = min((self.st[s] for s in inst.succs[v - 1]), default=len(self.loads) - 1)
        return lo, hi

    def last(self) -> int:
        return max(self.st.values())

    def random_shift(self, rng: Random, focus: float) -> dict[int, int] | None:
        inst = self.inst
        last = self.last()
        for _ in range(30):
            if rng.random() < focus:
                pool = [v for v, s in self.st.items() if s == last]
            else:
                pool = None
            v = rng.choice(pool) if pool else rng.randint(1, inst.n)
            lo, hi = self.window(v)
            cur, t = self.st[v], inst.times[v - 1]
            targets = [k for k in range(lo, hi + 1) if k != cur and self.loads[k] + t <= inst.cycle_time]
            if targets:
                cand = dict(self.st)
                cand[v] = rng.choice(targets)
                return cand
        return None

    def random_swap(self, rng: Random) -> dict[int, int] | None:
        inst = self.inst
        c = inst.cycle_time
        for _ in range(40):
            u, v = rng.sample(range(1, inst.n + 1), 2)
            su, sv = self.st[u], self.st[v]
            if su == sv:
                continue
            tu, tv = inst.times[u - 1], inst.times[v - 1]
            if self.loads[sv] - tv + tu > c or self.loads[su] - tu + tv > c:
                continue
            cand = dict(self.st)
            cand[u], cand[v] = sv, su
            if _precedence_ok(inst, cand, (u, v)):
                return cand
        return None

    def random_move(self, rng: Random, swap_prob: float, focus: float) -> dict[int, int] | None:
        first = self.random_swap(rng) if rng.random() < swap_prob else self.random_shift(rng, focus)
        if first is not None:
            return first
        return self.random_shift(rng, focus) or self.random_swap(rng)

    def kick(self, rng: Random, count: int, focus: float) -> dict[int, int]:
        """Встряска: несколько случайных допустимых переносов подряд (без оценки)."""
        cand = dict(self.st)
        state = _State(self.inst, cand)
        for _ in range(count):
            nxt = state.random_shift(rng, focus)
            if nxt is None:
                break
            state = _State(self.inst, nxt)
        return state.st


def _precedence_ok(inst: Instance, st: dict[int, int], tasks: tuple[int, ...]) -> bool:
    for v in tasks:
        s = st[v]
        if any(st[p] > s for p in inst.preds[v - 1]) or any(st[q] < s for q in inst.succs[v - 1]):
            return False
    return True


def _start_solution(ev: BudgetedEvaluator, start: str, n_rules: int) -> tuple[dict[int, int], Evaluation]:
    inst = ev.inst
    if start == "common":
        a = common_start(inst)
        return a, ev.evaluate(a)
    if start != "rules":
        raise ValueError("start: common или rules")
    best_a, best_e = None, None
    defaults = PriorityRulesParams().rules[:max(1, n_rules)]
    for rule in defaults:
        a = rule_solution(inst, rule, "station")
        e = ev.evaluate(a)
        if best_e is None or energy(inst, e) < energy(inst, best_e):
            best_a, best_e = a, e
    return best_a, best_e


def _compacted(a: dict[int, int]) -> dict[int, int]:
    from .budgeted import compact
    return compact(a)


def local_search(ev: BudgetedEvaluator, rng: Random, p: LocalSearchParams) -> None:
    inst = ev.inst
    a, e = _start_solution(ev, p.start, p.n_start_rules)
    cur, cur_e = _compacted(a), energy(inst, e)
    stale = 0
    while True:
        state = _State(inst, cur)
        cand = state.random_move(rng, p.swap_prob, p.focus)
        if cand is None or stale >= p.patience:
            cand = state.kick(rng, p.kick, p.focus)
            stale = 0
            accept_always = True
        else:
            accept_always = False
        res = ev.evaluate(cand)
        if not res.feasible:
            stale += 1
            continue
        en = energy(inst, res)
        if accept_always or en <= cur_e + 1e-12:
            stale = 0 if en < cur_e - 1e-12 else stale + 1
            cur, cur_e = _compacted(cand), en
        else:
            stale += 1


def simulated_annealing(ev: BudgetedEvaluator, rng: Random, p: AnnealingParams) -> None:
    inst = ev.inst
    a, e = _start_solution(ev, p.start, p.n_start_rules)
    cur, cur_e = _compacted(a), energy(inst, e)
    total = max(ev.remaining, 1)
    while True:
        frac = 1.0 - ev.remaining / total
        temp = p.t0 * (p.t_final / p.t0) ** frac
        state = _State(inst, cur)
        cand = state.random_move(rng, p.swap_prob, p.focus)
        if cand is None:
            cand = state.kick(rng, 2, p.focus)
        res = ev.evaluate(cand)
        if not res.feasible:
            continue
        en = energy(inst, res)
        if en <= cur_e or rng.random() < math.exp(-(en - cur_e) / max(temp, 1e-12)):
            cur, cur_e = _compacted(cand), en


__all__ = ["priority_rules", "random_priority", "local_search", "simulated_annealing", "energy", "BudgetExhausted"]
