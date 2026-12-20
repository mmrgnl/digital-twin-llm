"""Оценщик решений семейства A: стоимость, допустимость, нарушения.

Спецификация: docs/architecture.md, раздел «Модель». Две модели:
- model="moncayo": скрытая граница tau_j <= max_time_j - T_j у стадий с предшественниками
  и aggregation="moncayo" (воспроизведение main.py);
- model="corrected": без скрытой границы, aggregation="topological".

Решение: {"S": {stage_id: int}, "SI": {stage_id: int}}. У источников SI равен 0 или
отсутствует. Нецелые значения не округляются, а даёт нарушение integrality.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from dtllm.tasks.gsm.canon.load import Chain
from dtllm.tasks.gsm.model.derived import Derived, compute_derived

TOL = 1e-9
MODELS = {"moncayo": "moncayo", "corrected": "topological"}  # модель -> агрегация


@dataclass
class EvalResult:
    cost: float | None
    feasible: bool
    violations: list[dict] = field(default_factory=list)
    tau: dict[str, float] = field(default_factory=dict)
    model: str = "moncayo"

    def to_dict(self) -> dict:
        return {"cost": self.cost, "feasible": self.feasible, "violations": self.violations,
                "tau": self.tau, "model": self.model}


def _viol(constraint: str, amount: float, *, stage: str | None = None,
          arc: tuple[str, str] | None = None, var: str | None = None) -> dict:
    v: dict = {"constraint": constraint}
    if arc is not None:
        v["arc"] = [arc[0], arc[1]]
    else:
        v["stage"] = stage
    if var is not None:
        v["var"] = var  # S или SI (дополнение к спецификации, для integrality и missing_stage)
    v["amount"] = float(amount)
    return v


def evaluate(chain: Chain, solution: dict, model: str = "moncayo",
             derived: Derived | None = None) -> EvalResult:
    """Считает стоимость и проверяет ограничения. Стоимость выдаётся и для недопустимого решения,
    если известны все tau и tau >= 0 везде (с допуском 1e-9), иначе cost=None."""
    if model not in MODELS:
        raise ValueError(f"неизвестная модель: {model!r}")
    if derived is None:
        derived = compute_derived(chain, MODELS[model])
    elif derived.aggregation != MODELS[model]:
        raise ValueError("derived посчитан в другой агрегации, чем требует модель")

    S = solution.get("S", {})
    SI = solution.get("SI", {})
    ids = [s.id for s in chain.stages]
    known = set(ids)
    preds: dict[str, list[str]] = {i: [] for i in ids}
    has_succ: set[str] = set()
    for a, b in chain.arcs:
        preds[b].append(a)
        has_succ.add(a)

    viol: list[dict] = []
    for var, d in (("S", S), ("SI", SI)):
        for k in d:
            if k not in known:
                viol.append(_viol("unknown_stage", 1.0, stage=k, var=var))
    for i in ids:
        if i not in S:
            viol.append(_viol("missing_stage", 1.0, stage=i, var="S"))
        if preds[i] and i not in SI:
            viol.append(_viol("missing_stage", 1.0, stage=i, var="SI"))

    for var, d in (("S", S), ("SI", SI)):
        for i in ids:
            if i in d:
                dev = abs(d[i] - round(d[i]))
                if dev > TOL:
                    viol.append(_viol("integrality", dev, stage=i, var=var))

    tau: dict[str, float] = {}
    complete = True
    for i in ids:
        st = chain.stage(i)
        if i not in S or (preds[i] and i not in SI):
            complete = False
            continue
        s = S[i]
        si = SI.get(i, 0)  # у источника отсутствующий SI считается нулём
        mt = derived.max_time[i]
        ub_s = math.floor(mt + TOL)
        ub_si = math.floor(mt - st.stage_time + TOL)
        if s < -TOL:
            viol.append(_viol("bounds_S", -s, stage=i))
        elif s > ub_s + TOL:
            viol.append(_viol("bounds_S", s - ub_s, stage=i))
        if si < -TOL:
            viol.append(_viol("bounds_SI", -si, stage=i))
        elif si > ub_si + TOL:
            viol.append(_viol("bounds_SI", si - ub_si, stage=i))
        t = si + st.stage_time - s
        tau[i] = t
        if t < -TOL:
            viol.append(_viol("tau_nonneg", -t, stage=i))
        if model == "moncayo" and preds[i]:
            cap = mt - st.stage_time
            if t > cap + TOL:
                viol.append(_viol("hidden_bound", t - cap, stage=i))
        if i not in has_succ and s > st.max_service_time + TOL:
            viol.append(_viol("service_time", s - st.max_service_time, stage=i))

    for a, b in chain.arcs:
        if a in S and b in SI and S[a] > SI[b] + TOL:
            viol.append(_viol("arc", S[a] - SI[b], arc=(a, b)))

    cost: float | None = None
    if complete and all(t >= -TOL for t in tau.values()):
        cost = float(sum(derived.coef[i] * math.sqrt(max(t, 0.0)) for i, t in tau.items()))
    return EvalResult(cost=cost, feasible=not viol, violations=viol, tau=tau, model=model)


def trivial_solution(chain: Chain) -> dict:
    """Тривиальное решение S = SI = 0 для всех стадий."""
    return {"S": {s.id: 0 for s in chain.stages}, "SI": {s.id: 0 for s in chain.stages}}
