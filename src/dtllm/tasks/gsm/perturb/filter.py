"""Фильтр копий: копия годится как проверка, только если выполнены три условия.

(а) оптимум копии в модели moncayo отличается от оптимума оригинала по решению (после обратного
    переименования), причём решение оригинала в копии либо недопустимо, либо дороже лучшего решения
    копии больше чем на `solution_rel_tol`; иначе копия ничего нового не проверяет;
(б) тривиальное решение S = SI = 0 (в moncayo с ремонтом, как общий старт `baselines.common_start`)
    хуже лучшего известного решения копии не меньше чем на `min_trivial_excess` (5%);
(в) в moncayo у копии есть допустимое решение.

Функции чистые: решение копии приходит снаружи (`copy_best`), MILP здесь не запускается.
Для контрольных цепей (тривиальный оптимум по построению) допускается уровень `feasible_only`:
проверяется только (в); условия (а) и (б) считаются и записываются.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from dtllm.tasks.gsm.baselines import common_start
from dtllm.tasks.gsm.canon.load import Chain
from dtllm.tasks.gsm.model.evaluate import evaluate


@dataclass(frozen=True)
class FilterParams:
    min_trivial_excess: float = 0.05
    solution_rel_tol: float = 1e-6


@dataclass
class FilterResult:
    passed: bool
    feasible: bool                      # (в)
    differs: bool | None = None         # (а): решения различаются после обратного переименования
    original_worse: bool | None = None  # (а): решение оригинала в копии не оптимально
    trivial_excess: float | None = None  # (б): (trivial - best) / best
    reason: str = ""
    details: dict = field(default_factory=dict)

    @property
    def criterion_a(self) -> bool:
        return bool(self.differs and self.original_worse)

    @property
    def criterion_b(self) -> bool:
        return self.trivial_excess is not None and self.details.get("trivial_ok", False)

    def to_dict(self) -> dict:
        return {"passed": self.passed, "a_differs": self.differs, "a_original_worse": self.original_worse,
                "b_trivial_excess": self.trivial_excess, "c_feasible": self.feasible, "reason": self.reason}


def map_solution(solution: dict, mapping: dict[str, str]) -> dict:
    """Переименование ключей решения {"S": {...}, "SI": {...}} по отображению id -> id."""
    return {var: {mapping[k]: v for k, v in solution.get(var, {}).items()} for var in ("S", "SI")}


def _same_solution(a: dict, b: dict, ids: list[str]) -> bool:
    return all(a["S"].get(i) == b["S"].get(i) and a["SI"].get(i, 0) == b["SI"].get(i, 0) for i in ids)


def check_copy(original_chain: Chain, copy_chain: Chain, rename: dict[str, str],
               original_solution: dict, copy_best: dict | None, copy_best_cost: float | None,
               params: FilterParams | None = None, level: str = "full") -> FilterResult:
    """Проверка копии. `rename` — исходный id -> id копии; `original_solution` — лучшее решение
    оригинала в moncayo (ключи исходные id), `copy_best` — лучшее решение копии (ключи id копии)."""
    params = params or FilterParams()
    if level not in ("full", "feasible_only"):
        raise ValueError(f"неизвестный уровень фильтра: {level!r}")
    if copy_best is None or copy_best_cost is None:
        return FilterResult(False, False, reason="в moncayo у копии нет допустимого решения")
    res = FilterResult(False, True)

    # (а) решение отличается от оригинала
    inv = {v: k for k, v in rename.items()}
    back = map_solution(copy_best, inv)
    ids = [s.id for s in original_chain.stages]
    res.differs = not _same_solution(back, original_solution, ids)
    in_copy = evaluate(copy_chain, map_solution(original_solution, rename), "moncayo")
    if not in_copy.feasible or in_copy.cost is None:
        res.original_worse = True
    else:
        res.original_worse = (in_copy.cost - copy_best_cost) > params.solution_rel_tol * abs(copy_best_cost)
    res.details["original_cost_in_copy"] = in_copy.cost if in_copy.feasible else None

    # (б) тривиальное решение заметно хуже
    try:
        triv = evaluate(copy_chain, common_start(copy_chain, "moncayo"), "moncayo")
        triv_cost = triv.cost if triv.feasible else None
    except ValueError:
        triv_cost = None
    if triv_cost is not None and copy_best_cost > 0:
        res.trivial_excess = (triv_cost - copy_best_cost) / copy_best_cost
        res.details["trivial_ok"] = res.trivial_excess >= params.min_trivial_excess
    else:
        res.trivial_excess = None
        res.details["trivial_ok"] = False
    res.details["trivial_cost"] = triv_cost

    if level == "feasible_only":
        res.passed = True
    else:
        res.passed = res.criterion_a and res.details["trivial_ok"]
        if not res.passed:
            res.reason = ", ".join(r for r, bad in (
                ("а: решение не отличается от оригинала", not res.criterion_a),
                ("б: тривиальное решение лучше порога", not res.details["trivial_ok"])) if bad)
    return res
