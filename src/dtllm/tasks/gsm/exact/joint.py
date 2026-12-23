"""Точное решение семейства A без ветвления: LP по совместным распределениям и динамика по дереву.

`solve_joint_lp`: переменная x[j, a, b] это вес пары (SI_j = a, S_j = b); стоимость пары посчитана заранее,
поэтому корень не приближается. Дуга i -> j (S_i <= SI_j) записана как P(S_i >= t) <= P(SI_j >= t) для
всех t. Это релаксация: любое целое решение ей удовлетворяет, значит оптимум LP есть нижняя граница. Если
решение LP целое и его стоимость у оценщика равна границе, оптимум доказан; ветвление не нужно.

`solve_tree_dp`: для связных цепей, где неориентированный граф это дерево или дерево с одной лишней дугой
(лишняя дуга u -> v разрывается перебором S_u). Нужна там, где LP слишком велика, и как независимая проверка.

Родственный подход (иерархия LP для GSM на графах с малой древесной шириной): Blaettchen, Calmon, Hall,
Tawarmalani, Management Science, 2026, doi 10.1287/mnsc.2025.03155 (нам доступна только аннотация).
"""

from __future__ import annotations

import math
import time

import highspy
import numpy as np
from scipy.sparse import coo_matrix

from dtllm.tasks.gsm.canon.load import Chain
from dtllm.tasks.gsm.exact.milp import COST_RTOL, EPS, ExactError, ExactResult
from dtllm.tasks.gsm.model.derived import compute_derived
from dtllm.tasks.gsm.model.evaluate import MODELS, evaluate

DEFAULT_MAX_JOINT = 5_000_000
INTEGRAL_TOL = 1e-6


def _tables(chain: Chain, model: str):
    """Для каждой стадии матрица стоимости [SI, S] (inf там, где пара недопустима)."""
    if model not in MODELS:
        raise ValueError(f"неизвестная модель: {model!r}")
    derived = compute_derived(chain, MODELS[model])
    has_pred = {b for _, b in chain.arcs}
    has_succ = {a for a, _ in chain.arcs}
    shape, table = {}, {}
    for s in chain.stages:
        mt = derived.max_time[s.id]
        hi_si = math.floor(mt - s.stage_time + EPS) if s.id in has_pred else 0
        hi_s = math.floor(mt + EPS)
        if s.id not in has_succ:
            hi_s = min(hi_s, math.floor(s.max_service_time + EPS))
        shape[s.id] = (hi_si + 1, hi_s + 1)

    def build(i: str) -> np.ndarray:
        if i not in table:
            T, (na, nb) = chain.stage(i).stage_time, shape[i]
            tau = np.arange(na)[:, None] + T - np.arange(nb)[None, :]
            ok = tau >= -EPS
            if model == "moncayo" and i in has_pred:
                ok &= tau <= derived.max_time[i] - T + EPS
            table[i] = np.where(ok, derived.coef[i] * np.sqrt(np.maximum(tau, 0.0)), np.inf)
        return table[i]

    return derived, shape, build


def _checked(chain, model, derived, S, SI, bound, runtime, n_vars) -> ExactResult:
    ev = evaluate(chain, {"S": S, "SI": SI}, model, derived)
    if not ev.feasible or ev.cost is None:
        raise ExactError(f"решение недопустимо по оценщику: {ev.violations[:3]}")
    if ev.cost < bound - COST_RTOL * max(abs(ev.cost), 1e-12):
        raise ExactError(f"стоимость {ev.cost!r} ниже нижней границы {bound!r}")
    gap = max(ev.cost - bound, 0.0) / ev.cost if ev.cost > 0 else 0.0
    res = ExactResult("OPTIMAL" if gap <= COST_RTOL else "TIME_LIMIT", model, cost=ev.cost,
                      best_bound=min(bound, ev.cost), gap=gap, S=S, SI=SI, runtime=runtime, n_vars=n_vars)
    if res.status != "OPTIMAL":
        res.reason = "решение LP дробное, оптимум не доказан"
    return res


def solve_joint_lp(chain: Chain, model: str = "corrected", time_limit: float = 600.0,
                   max_joint: int = DEFAULT_MAX_JOINT, threads: int = 1) -> ExactResult:
    derived, shape, build = _tables(chain, model)
    est = sum(a * b for a, b in shape.values())
    if est > max_joint:
        return ExactResult("NOT_ATTEMPTED", model, n_vars=est,
                           reason=f"число пар {est} превышает порог {max_joint}")
    rows, cols, vals, rlo, rhi, cost, cub = [], [], [], [], [], [], []
    nr = nv = 0

    def add_rows(k, lo, hi):
        nonlocal nr
        rlo.append(np.full(k, lo))
        rhi.append(np.full(k, hi))
        nr += k
        return nr - k

    def add_cols(c):
        nonlocal nv
        cost.append(np.asarray(c, dtype=float))
        cub.append(np.ones(len(c)))
        nv += len(c)
        return nv - len(c)

    def put(r, c, v):
        rows.append(np.asarray(r))
        cols.append(np.asarray(c))
        vals.append(np.full(len(r), v))

    def tail(col0, value, top):
        """Переменные P(значение >= t), t = 1..top, связанные с парами."""
        w, r, k = add_cols(np.zeros(top)), add_rows(top, 0.0, 0.0), np.arange(top)
        m = value >= 1
        put(r + value[m] - 1, col0 + np.flatnonzero(m), -1.0)
        put(r + k, w + k, 1.0)
        put(r + k[:-1], w + k[1:], -1.0)
        return w

    has_pred = {b for _, b in chain.arcs}
    has_succ = {a for a, _ in chain.arcs}
    pairs, u_si, u_s = {}, {}, {}
    for s in chain.stages:
        t = build(s.id)
        a, b = np.nonzero(np.isfinite(t))
        if not len(a):
            return ExactResult("INFEASIBLE", model, reason=f"пустая область у стадии {s.id}")
        x = add_cols(t[a, b])
        pairs[s.id] = (x, a, b)
        put(np.full(len(a), add_rows(1, 1.0, 1.0)), np.arange(x, x + len(a)), 1.0)
        na, nb = shape[s.id]
        if s.id in has_pred and na > 1:
            u_si[s.id] = tail(x, a, na - 1)
        if s.id in has_succ and nb > 1:
            u_s[s.id] = tail(x, b, nb - 1)
    for i, j in chain.arcs:
        if i not in u_s:
            continue
        k = np.arange(shape[i][1] - 1)
        r = add_rows(len(k), -highspy.kHighsInf, 0.0)
        put(r + k, u_s[i] + k, 1.0)
        if j in u_si:
            m = k < shape[j][0] - 1
            put(r + k[m], u_si[j] + k[m], -1.0)

    A = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(nr, nv)).tocsc()
    c = np.concatenate(cost)
    scale = 1e3 / max(float(c.max()), 1e-12)
    lp = highspy.HighsLp()
    lp.num_col_, lp.num_row_ = nv, nr
    lp.col_cost_, lp.col_lower_, lp.col_upper_ = c * scale, np.zeros(nv), np.concatenate(cub)
    lp.row_lower_, lp.row_upper_ = np.concatenate(rlo), np.concatenate(rhi)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_, lp.a_matrix_.index_, lp.a_matrix_.value_ = A.indptr, A.indices, A.data
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("solver", "ipm")
    h.setOptionValue("time_limit", float(time_limit))
    h.setOptionValue("threads", int(threads))
    h.passModel(lp)
    t0 = time.time()
    h.run()
    runtime = time.time() - t0
    status = h.getModelStatus()
    if status != highspy.HighsModelStatus.kOptimal:
        return ExactResult("TIME_LIMIT", model, runtime=runtime, n_vars=nv,
                           reason=f"статус HiGHS: {h.modelStatusToString(status)}")
    x = np.array(h.getSolution().col_value)
    bound = h.getInfo().objective_function_value / scale
    S, SI, fractional = {}, {}, 0
    for i, (x0, a, b) in pairs.items():
        w = x[x0:x0 + len(a)]
        k = int(np.argmax(w))
        fractional += bool(w[k] < 1 - INTEGRAL_TOL)
        SI[i], S[i] = int(a[k]), int(b[k])
    if fractional and not evaluate(chain, {"S": S, "SI": SI}, model, derived).feasible:
        return ExactResult("TIME_LIMIT", model, best_bound=bound, runtime=runtime, n_vars=nv,
                           reason=f"решение LP дробное на {fractional} стадиях, есть только граница")
    return _checked(chain, model, derived, S, SI, bound, runtime, nv)


def _spanning(chain: Chain):
    """Остовное дерево (соседи) и список лишних дуг; None, если цепь несвязна."""
    root = {s.id: s.id for s in chain.stages}

    def find(v):
        while root[v] != v:
            root[v] = root[root[v]]
            v = root[v]
        return v

    adj = {s.id: [] for s in chain.stages}
    extra = []
    for i, j in chain.arcs:
        a, b = find(i), find(j)
        if a == b:
            extra.append((i, j))
        else:
            root[a] = b
            adj[i].append((j, "S"))    # сосед j связан с i через S_i
            adj[j].append((i, "SI"))   # сосед i связан с j через SI_j
    return adj, extra, len({find(v) for v in root}) == 1


def solve_tree_dp(chain: Chain, model: str = "corrected") -> ExactResult:
    adj, extra, connected = _spanning(chain)
    if not connected or len(extra) > 1:
        return ExactResult("NOT_ATTEMPTED", model, reason=f"не дерево: лишних дуг {len(extra)}, связна: {connected}")
    t0 = time.time()
    derived, shape, build = _tables(chain, model)
    top = extra[0][0] if extra else chain.stages[0].id
    parent, order = {top: None}, [top]
    for v in order:
        for w, _ in adj[v]:
            if w not in parent:
                parent[w] = v
                order.append(w)
    side = {(v, w): how for v in adj for w, how in adj[v]}
    special = set()     # стадии, чьи сообщения зависят от S_u
    if extra:
        v = extra[0][1]
        while v is not None:
            special.add(v)
            v = parent[v]

    def pad(m, n):
        """Сообщение на сетке другой стадии: вне сетки по S_i <= SI_j действует крайнее значение."""
        return m[:n] if len(m) >= n else np.concatenate([m, np.full(n - len(m), m[-1])])

    def local(v, msgs, cut):
        t = build(v)
        for w, how in adj[v]:
            if w == parent[v]:
                continue
            t = t + (msgs[w][:, None] if how == "SI" else msgs[w][None, :])
        if cut is not None and v == extra[0][1]:
            t = np.where(np.arange(t.shape[0])[:, None] >= cut, t, np.inf)
        return t

    def message(v, t):
        p = parent[v]
        if side[(v, p)] == "S":                                # v поставщик p: S_v <= SI_p
            best = np.minimum.accumulate(t.min(axis=0))
            return pad(best, shape[p][0])
        best = np.minimum.accumulate(t.min(axis=1)[::-1])[::-1]  # v потребитель p: SI_v >= S_p
        n = shape[p][1]
        return best[:n] if len(best) >= n else np.concatenate([best, np.full(n - len(best), np.inf)])

    msgs = {}
    for v in reversed(order):
        if v not in special and parent[v] is not None:
            msgs[v] = message(v, local(v, msgs, None))
    chain_up = [v for v in reversed(order) if v in special and v != top]

    def root_table(cut):
        m = dict(msgs)
        for v in chain_up:
            m[v] = message(v, local(v, m, cut))
        return local(top, m, cut), m

    best = (math.inf, None)
    if extra:
        for cut in range(shape[top][1]):
            val = float(root_table(cut)[0][:, cut].min())
            if val < best[0]:
                best = (val, cut)
        if best[1] is None:
            return ExactResult("INFEASIBLE", model)
    table, m = root_table(best[1])
    if extra:
        table = np.where(np.arange(table.shape[1])[None, :] == best[1], table, np.inf)
    bound = float(table.min())
    S, SI = {}, {}
    for v in order:                                            # обратный ход
        t = table if v == top else local(v, m, best[1])
        p = parent[v]
        if p is not None:
            if side[(v, p)] == "S":
                t = np.where(np.arange(t.shape[1])[None, :] <= SI[p], t, np.inf)
            else:
                t = np.where(np.arange(t.shape[0])[:, None] >= S[p], t, np.inf)
        a, b = np.unravel_index(int(np.argmin(t)), t.shape)
        SI[v], S[v] = int(a), int(b)
    return _checked(chain, model, derived, S, SI, bound, time.time() - t0, sum(a * b for a, b in shape.values()))
