"""relaxation_round: непрерывная релаксация, округление и ремонт («второй солвер, как у Moncayo»).

Непрерывная задача: S_j и SI_j вещественные, стоимость sum_j coef_j * sqrt(tau_j + delta), где
tau_j = SI_j + T_j - S_j; ограничения линейные: границы, дуги S_i <= SI_j, tau_j >= 0, скрытая
граница tau_j <= max_time_j - T_j (модель moncayo), клиентский предел S_j у стоков. Целевая функция
вогнута, поэтому локальные решения лежат в вершинах многогранника; берём несколько стартов
(общий старт и случайные вершины, найденные ЛП со случайной целью).

Локальный решатель: `slsqp` (scipy.optimize.minimize, плотные ограничения, подходит до ~100 переменных; на 227 переменных
уже около 7 с и хуже по качеству), `trust-constr` (разреженные линейные ограничения) или `slp` (последовательность
ЛП: линеаризация вогнутой цели и scipy.optimize.linprog с HiGHS; монотонно убывает, сходится в
вершину, работает на цепях в тысячи стадий). `auto`: slsqp при числе переменных до 100, иначе slp.

«Белый ящик» вне бюджета: итерации непрерывного решателя и ЛП бюджет K не списывают (как работа
точного солвера). Бюджет списывают только оценки округлённых решений после ремонта: для каждого
старта (в порядке возрастания непрерывной цели) варианты округления `nearest` (ближайшее целое) и
`tau_down` (S вверх, SI вниз: меньше tau).
"""

from __future__ import annotations

import math
from time import perf_counter

import numpy as np
import scipy.sparse as sp
from scipy.optimize import BFGS, LinearConstraint, linprog, minimize

from .budgeted import BudgetedEvaluator
from .params import RelaxationParams
from .structure import Structure, repair_lists

_CACHE: dict[tuple, tuple[object, list[tuple[float, np.ndarray]]]] = {}


class _Problem:
    """Линейная часть и цель непрерывной задачи. Переменные: S (n штук), затем SI у стадий с предшественниками."""

    def __init__(self, st: Structure, delta: float) -> None:
        self.st = st
        self.delta = delta
        n = st.n
        self.si_vars = [j for j in range(n) if not st.is_source[j]]
        self.si_col = {j: n + k for k, j in enumerate(self.si_vars)}
        self.nv = n + len(self.si_vars)
        lb = np.zeros(self.nv)
        ub = np.zeros(self.nv)
        for j in range(n):
            ub[j] = st.s_cap(j)
        for j in self.si_vars:
            ub[self.si_col[j]] = max(0, st.ub_si[j])
        self.lb, self.ub = lb, ub
        rows, cols, vals, rhs = [], [], [], []  # A x <= b

        def add(entries: list[tuple[int, float]], b: float) -> None:
            r = len(rhs)
            for c, v in entries:
                rows.append(r)
                cols.append(c)
                vals.append(v)
            rhs.append(b)

        for j in range(n):
            for p in st.preds[j]:
                add([(p, 1.0), (self.si_col[j], -1.0)], 0.0)      # S_p <= SI_j
            if st.is_source[j]:
                add([(j, 1.0)], st.T[j])                           # tau >= 0: S <= T
            else:
                add([(j, 1.0), (self.si_col[j], -1.0)], st.T[j])   # S - SI <= T
                if st.hidden[j]:
                    add([(self.si_col[j], 1.0), (j, -1.0)], st.mt[j] - 2 * st.T[j])  # SI - S <= mt - 2T
        self.A = sp.csr_matrix((vals, (rows, cols)), shape=(len(rhs), self.nv))
        self.b = np.array(rhs)
        self.T = np.array(st.T)
        self.coef = np.array(st.coef)

    def tau(self, x: np.ndarray) -> np.ndarray:
        t = self.T - x[: self.st.n]
        if self.si_vars:
            t = t.copy()
            t[self.si_vars] += x[self.st.n:]
        return t

    def f(self, x: np.ndarray) -> float:
        return float(np.sum(self.coef * np.sqrt(np.maximum(self.tau(x), 0.0) + self.delta)))

    def grad(self, x: np.ndarray) -> np.ndarray:
        w = 0.5 * self.coef / np.sqrt(np.maximum(self.tau(x), 0.0) + self.delta)
        g = np.zeros(self.nv)
        g[: self.st.n] = -w
        if self.si_vars:
            g[self.st.n:] = w[self.si_vars]
        return g

    def feasible(self, x: np.ndarray, tol: float = 1e-6) -> bool:
        return bool(np.all(x >= self.lb - tol) and np.all(x <= self.ub + tol) and np.all(self.A @ x <= self.b + tol))

    def lp(self, c: np.ndarray) -> np.ndarray | None:
        res = linprog(c, A_ub=self.A, b_ub=self.b, bounds=list(zip(self.lb, self.ub, strict=True)), method="highs")
        return res.x if res.status == 0 else None


def _solve_slp(pb: _Problem, x0: np.ndarray, max_iter: int) -> np.ndarray:
    x, fx = x0, pb.f(x0)
    for _ in range(max_iter):
        x1 = pb.lp(pb.grad(x))
        if x1 is None:
            break
        f1 = pb.f(x1)
        if f1 >= fx - 1e-10 * max(1.0, abs(fx)):
            break
        x, fx = x1, f1
    return x


def _solve_slsqp(pb: _Problem, x0: np.ndarray, max_iter: int) -> np.ndarray:
    dense = pb.A.toarray()
    cons = [{"type": "ineq", "fun": lambda x: pb.b - dense @ x, "jac": lambda x: -dense}]
    sc = max(pb.f(x0), 1e-12)  # масштаб цели: без него SLSQP на крупных коэффициентах останавливается на старте
    res = minimize(lambda x: pb.f(x) / sc, x0, jac=lambda x: pb.grad(x) / sc,
                   bounds=list(zip(pb.lb, pb.ub, strict=True)), constraints=cons,
                   method="SLSQP", options={"maxiter": max_iter, "ftol": 1e-12})
    x = np.clip(res.x, pb.lb, pb.ub)
    return x if pb.feasible(x, 1e-5) and pb.f(x) <= pb.f(x0) + 1e-9 else x0


def _solve_trust(pb: _Problem, x0: np.ndarray, max_iter: int) -> np.ndarray:
    lc = LinearConstraint(pb.A, -np.inf, pb.b)
    sc = max(pb.f(x0), 1e-12)
    res = minimize(lambda x: pb.f(x) / sc, x0, jac=lambda x: pb.grad(x) / sc, hess=BFGS(),
                   bounds=list(zip(pb.lb, pb.ub, strict=True)), constraints=[lc], method="trust-constr",
                   options={"maxiter": max_iter})
    x = np.clip(res.x, pb.lb, pb.ub)
    return x if pb.feasible(x, 1e-5) and pb.f(x) <= pb.f(x0) + 1e-9 else x0


def _starts(pb: _Problem, st: Structure, common: tuple[list[int], list[int]], seed: int, n_starts: int) -> list[np.ndarray]:
    x_common = np.zeros(pb.nv)
    S, SI = common
    x_common[: st.n] = S
    for j in pb.si_vars:
        x_common[pb.si_col[j]] = SI[j]
    starts = [x_common]
    rng = np.random.default_rng(seed)
    for _ in range(n_starts - 1):
        x = pb.lp(rng.uniform(-1.0, 1.0, pb.nv))
        if x is not None:
            starts.append(x)
    return starts


def continuous_solutions(st: Structure, common: tuple[list[int], list[int]], seed: int, p: RelaxationParams
                         ) -> list[tuple[float, np.ndarray]]:
    """[(цель, x)] по возрастанию цели; кэш по (цепь, модель, seed, параметры): не зависит от K."""
    key = (id(st.chain), st.model, seed, p.n_starts, p.solver, p.delta, p.max_iter)
    cached = _CACHE.get(key)
    if cached is not None and cached[0] is st.chain:
        return cached[1]
    pb = _Problem(st, p.delta)
    solver = p.solver
    if solver == "auto":
        solver = "slsqp" if pb.nv <= 100 else "slp"
    run = {"slsqp": _solve_slsqp, "trust-constr": _solve_trust, "slp": _solve_slp}[solver]
    out = []
    for x0 in _starts(pb, st, common, seed, p.n_starts):
        x = run(pb, x0, p.max_iter)
        out.append((pb.f(x), x))
    out.sort(key=lambda t: t[0])
    if len(_CACHE) > 64:
        _CACHE.clear()
    _CACHE[key] = (st.chain, out)
    return out


def _round(pb: _Problem, x: np.ndarray, how: str) -> tuple[list[int], list[int]]:
    st = pb.st
    S = x[: st.n]
    SI = np.zeros(st.n)
    for j in pb.si_vars:
        SI[j] = x[pb.si_col[j]]
    if how == "nearest":
        Si, SIi = np.rint(S), np.rint(SI)
    elif how == "tau_down":
        Si, SIi = np.ceil(S - 1e-6), np.floor(SI + 1e-6)
    else:
        raise ValueError(f"relaxation_round: неизвестное округление {how!r}.")
    return [int(v) for v in Si], [int(v) for v in SIi]


def relaxation_round(ev: BudgetedEvaluator, common: tuple[list[int], list[int]], seed: int,
                     p: RelaxationParams) -> dict:
    if p.n_starts < 1:
        raise ValueError("relaxation_round: n_starts >= 1.")
    st = ev.st
    t0 = perf_counter()
    sols = continuous_solutions(st, common, seed, p)
    whitebox = perf_counter() - t0
    pb = _Problem(st, p.delta)
    for _, x in sols:
        for how in p.rounding:
            S, SI = _round(pb, x, how)
            ev.evaluate(*repair_lists(st, S, SI))
    return {"whitebox_seconds": round(whitebox, 4), "continuous_best": sols[0][0] if sols else None,
            "starts_solved": len(sols)}
