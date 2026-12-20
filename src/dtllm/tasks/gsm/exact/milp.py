"""Точный MILP (HiGHS) для семейства A в двух моделях.

Формулировка без кусочно-линейного приближения: для каждой стадии j бинарные y[j,k]
выбирают одно допустимое значение tau_j = T_j + k (k целое, T_j бывает дробным);
стоимость sum coef_j * sqrt(tau) * y. Связь: SI_j + T_j - S_j = sum tau * y.
Дуги: S_i <= SI_j. У источников SI = 0, tau <= T. Модель moncayo: у стадий с
предшественниками tau <= max_time - T (скрытая граница main.py); corrected: tau <= max_time.
Коэффициенты и max_time берутся из dtllm.tasks.gsm.model.derived с агрегацией модели.

Каждое найденное решение проверяется оценщиком dtllm.tasks.gsm.model.evaluate (допустимость и
совпадение стоимости); расхождение это ошибка (ExactError), а не результат.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import highspy
import numpy as np
from scipy.sparse import csc_matrix

from dtllm.tasks.gsm.canon.load import Chain
from dtllm.tasks.gsm.model.derived import compute_derived
from dtllm.tasks.gsm.model.evaluate import MODELS, evaluate

EPS = 1e-9
DEFAULT_MAX_VARS = 3_000_000
COST_RTOL = 1e-6


class ExactError(RuntimeError):
    """Решение солвера не прошло проверку оценщиком."""


@dataclass
class ExactResult:
    status: str  # OPTIMAL | TIME_LIMIT | INFEASIBLE | NOT_ATTEMPTED
    model: str
    cost: float | None = None
    best_bound: float | None = None
    gap: float | None = None  # относительный: (cost - bound) / cost
    S: dict[str, int] | None = None
    SI: dict[str, int] | None = None
    runtime: float = 0.0
    n_vars: int = 0
    highs_version: str = field(default_factory=lambda: highspy.Highs().version())
    reason: str | None = None
    warm_start_used: bool = False

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def _count_vars(chain, derived, model, preds):
    n = 0
    for s in chain.stages:
        T = s.stage_time
        mt = derived.max_time[s.id]
        tau_max = T if not preds[s.id] else (mt - T if model == "moncayo" else mt)
        kmin = math.ceil(-T - EPS)
        kmax = math.floor(tau_max - T + EPS)
        n += max(kmax - kmin + 1, 0)
    return n + len(chain.stages) + sum(1 for s in chain.stages if preds[s.id])


def solve(chain: Chain, model: str = "moncayo", time_limit: float = 600.0, mip_rel_gap: float = 1e-9,
          warm_start: dict | None = None, max_vars: int = DEFAULT_MAX_VARS, threads: int = 1) -> ExactResult:
    if model not in MODELS:
        raise ValueError(f"неизвестная модель: {model!r}")
    derived = compute_derived(chain, MODELS[model])
    ids = [s.id for s in chain.stages]
    preds: dict[str, list[str]] = {i: [] for i in ids}
    has_succ: set[str] = set()
    for a, b in chain.arcs:
        preds[b].append(a)
        has_succ.add(a)

    nv_est = _count_vars(chain, derived, model, preds)
    if nv_est > max_vars:
        return ExactResult("NOT_ATTEMPTED", model, n_vars=nv_est,
                           reason=f"число переменных {nv_est} превышает порог {max_vars}")

    nv = 0
    S = {}
    for i in ids:
        S[i] = nv
        nv += 1
    SI = {}
    for i in ids:
        if preds[i]:
            SI[i] = nv
            nv += 1
    col_lb: list[float] = [0.0] * nv
    col_ub: list[float] = [0.0] * nv
    cost: list[float] = [0.0] * nv
    for i in ids:
        mt = derived.max_time[i]
        col_ub[S[i]] = math.floor(mt + EPS)
        if i in SI:
            col_ub[SI[i]] = math.floor(mt - chain.stage(i).stage_time + EPS)
    Y: dict[str, list[tuple[int, float]]] = {}
    infeasible_stage = None
    for i in ids:
        T = chain.stage(i).stage_time
        mt = derived.max_time[i]
        tau_max = T if not preds[i] else (mt - T if model == "moncayo" else mt)
        kmin = math.ceil(-T - EPS)
        kmax = math.floor(tau_max - T + EPS)
        Y[i] = []
        if kmax < kmin:
            infeasible_stage = i
        for k in range(kmin, kmax + 1):
            tau = max(T + k, 0.0)
            Y[i].append((nv, tau))
            nv += 1
            col_lb.append(0.0)
            col_ub.append(1.0)
            cost.append(derived.coef[i] * math.sqrt(tau))
    if infeasible_stage is not None:
        return ExactResult("INFEASIBLE", model, n_vars=nv, reason=f"пустая область tau у стадии {infeasible_stage}")

    rows, cols, vals = [], [], []
    rlo: list[float] = []
    rhi: list[float] = []
    nr = 0

    def add_row(entries: dict[int, float], lo: float, hi: float):
        nonlocal nr
        for c, v in entries.items():
            rows.append(nr)
            cols.append(c)
            vals.append(v)
        rlo.append(lo)
        rhi.append(hi)
        nr += 1

    inf = highspy.kHighsInf
    for i in ids:
        T = chain.stage(i).stage_time
        add_row({y: 1.0 for y, _ in Y[i]}, 1.0, 1.0)
        d = {S[i]: -1.0}
        if i in SI:
            d[SI[i]] = 1.0
        for y, tau in Y[i]:
            d[y] = d.get(y, 0.0) - tau
        add_row(d, -T, -T)
        for u in preds[i]:
            add_row({S[u]: 1.0, SI[i]: -1.0}, -inf, 0.0)
        if i not in has_succ:
            add_row({S[i]: 1.0}, -inf, chain.stage(i).max_service_time)

    A = csc_matrix((vals, (rows, cols)), shape=(nr, nv))
    lp = highspy.HighsLp()
    lp.num_col_ = nv
    lp.num_row_ = nr
    lp.col_cost_ = np.array(cost)
    lp.col_lower_ = np.array(col_lb)
    lp.col_upper_ = np.array(col_ub)
    lp.row_lower_ = np.array(rlo)
    lp.row_upper_ = np.array(rhi)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = A.indptr
    lp.a_matrix_.index_ = A.indices
    lp.a_matrix_.value_ = A.data
    lp.integrality_ = [highspy.HighsVarType.kInteger] * nv

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("time_limit", float(time_limit))
    h.setOptionValue("mip_rel_gap", float(mip_rel_gap))
    h.setOptionValue("mip_abs_gap", 1e-9)
    h.setOptionValue("mip_feasibility_tolerance", 1e-9)
    h.setOptionValue("threads", int(threads))
    h.passModel(lp)

    ws_used = False
    if warm_start is not None:
        try:
            x = np.zeros(nv)
            ok = True
            for i in ids:
                x[S[i]] = warm_start["S"][i]
                if i in SI:
                    x[SI[i]] = warm_start["SI"][i]
                tau = (warm_start["SI"][i] if i in SI else 0) + chain.stage(i).stage_time - warm_start["S"][i]
                best = min(Y[i], key=lambda yt: abs(yt[1] - tau))
                if abs(best[1] - tau) > 1e-7:
                    ok = False
                    break
                x[best[0]] = 1.0
            if ok:
                sol = highspy.HighsSolution()
                sol.col_value = list(x)
                h.setSolution(sol)
                ws_used = True
        except (KeyError, TypeError):
            ws_used = False

    t0 = time.time()
    h.run()
    runtime = time.time() - t0
    ms = h.getModelStatus()
    info = h.getInfo()
    res = ExactResult("TIME_LIMIT", model, runtime=runtime, n_vars=nv, warm_start_used=ws_used)
    if ms == highspy.HighsModelStatus.kInfeasible:
        res.status = "INFEASIBLE"
        return res
    if ms == highspy.HighsModelStatus.kOptimal:
        res.status = "OPTIMAL"
    elif ms != highspy.HighsModelStatus.kTimeLimit:
        res.reason = f"статус HiGHS: {h.modelStatusToString(ms)}"

    bound = info.mip_dual_bound
    if info.primal_solution_status == 2:  # есть допустимое решение
        x = h.getSolution().col_value
        Ssol = {i: int(round(x[S[i]])) for i in ids}
        SIsol = {i: (int(round(x[SI[i]])) if i in SI else 0) for i in ids}
        ev = evaluate(chain, {"S": Ssol, "SI": SIsol}, model, derived)
        obj = info.objective_function_value
        if not ev.feasible or ev.cost is None:
            raise ExactError(f"решение HiGHS недопустимо по оценщику: {ev.violations[:3]}")
        if abs(ev.cost - obj) > COST_RTOL * max(abs(ev.cost), 1e-12):
            raise ExactError(f"стоимость солвера {obj!r} не совпала с оценщиком {ev.cost!r}")
        res.cost = ev.cost
        res.S, res.SI = Ssol, SIsol
        res.best_bound = float(min(bound, ev.cost)) if math.isfinite(bound) else None
        if res.status == "OPTIMAL":
            res.best_bound = min(res.best_bound, ev.cost) if res.best_bound is not None else ev.cost
        res.gap = (res.cost - res.best_bound) / res.cost if res.best_bound is not None and res.cost > 0 else None
    else:
        res.best_bound = float(bound) if math.isfinite(bound) else None
        if res.status == "OPTIMAL":
            raise ExactError("статус OPTIMAL без допустимого решения")
    return res
