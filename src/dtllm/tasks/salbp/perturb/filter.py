"""Фильтр копий B: копия годится как проверка, только если выполнены условия.

(в) у копии доказан оптимум (статус `OPTIMAL`): иначе эталона нет, копия отбрасывается всегда;
(а) защита от заучивания: оптимальное решение оригинала (после переименования задач) в копии либо
    недопустимо, либо использует больше станций, чем оптимум копии;
(б) нетривиальность: лучшая из простых эвристик (`exact/heuristic.py`, три правила приоритета) не
    достигает оптимума копии.

Уровни: `full` = (в) и (а) и (б); `memory_only` = (в) и (а) (для исходных экземпляров, у которых
эвристика сама оптимальна); `relaxed` = только (в), принимается, если не нашлось лучшего (помечается).
Функции чистые: решение копии приходит снаружи, солвер здесь не запускается.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from dtllm.tasks.salbp.canon.load import Instance
from dtllm.tasks.salbp.exact.cpsat import ExactResult
from dtllm.tasks.salbp.exact.heuristic import best_heuristic
from dtllm.tasks.salbp.model.evaluate import evaluate
from dtllm.tasks.salbp.perturb.core import map_assignment

LEVELS = ("full", "memory_only", "relaxed")


@dataclass
class FilterResult:
    proven: bool                        # (в)
    memory_ok: bool | None = None       # (а)
    heuristic_gap: int | None = None    # (б): m эвристики - m* копии
    level_reached: str | None = None    # лучший уровень, который выдерживает попытка
    details: dict = field(default_factory=dict)

    def passes(self, level: str) -> bool:
        if level not in LEVELS:
            raise ValueError(f"неизвестный уровень фильтра: {level!r}")
        if self.level_reached is None:
            return False
        return LEVELS.index(self.level_reached) <= LEVELS.index(level)

    def to_dict(self) -> dict:
        return {"c_proven": self.proven, "a_memory_ok": self.memory_ok, "b_heuristic_gap": self.heuristic_gap,
                "level_reached": self.level_reached, **self.details}


def check_copy(copy_inst: Instance, rename: dict[int, int], original_assignment: dict[int, int],
               copy_result: ExactResult) -> FilterResult:
    if copy_result.status != "OPTIMAL" or copy_result.assignment is None:
        return FilterResult(False, details={"status": copy_result.status})
    m_star = copy_result.n_stations
    mapped = evaluate(copy_inst, map_assignment(original_assignment, rename))
    memory_ok = (not mapped.feasible) or mapped.n_stations > m_star
    heur, _ = best_heuristic(copy_inst)
    gap = max(heur.values()) - m_star
    res = FilterResult(True, memory_ok, gap, details={
        "original_feasible_in_copy": mapped.feasible,
        "original_stations_in_copy": mapped.n_stations if mapped.feasible else None, "m_star": m_star})
    if memory_ok and gap > 0:
        res.level_reached = "full"
    elif memory_ok:
        res.level_reached = "memory_only"
    else:
        res.level_reached = "relaxed"
    return res
