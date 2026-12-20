"""Оценка результата запуска по эталону единицы: разрыв, успех H1, успех и доля H2."""

from __future__ import annotations

from dtllm.tasks.gsm.analysis import EPS, h1_success, h2_share, h2_success

from .units import UnitRef


def score(cost: float | None, ref: UnitRef, eval_model: str) -> dict:
    """Поля оценки. moncayo: разрыв к `ref_moncayo`, успех H1. corrected: разрыв к `best_corrected`,
    успех и доля H2 относительно решения уровня Moncayo (только у единиц h2_selected)."""
    out: dict = {"cost": cost, "feasible": cost is not None}
    if eval_model == "moncayo":
        out["ref"] = ref.ref_moncayo
        out["gap"] = None if cost is None else (cost - ref.ref_moncayo) / ref.ref_moncayo
        out["h1_success"] = int(h1_success(cost, ref.ref_moncayo, EPS))
    else:
        out["ref"] = ref.best_corrected
        out["gap"] = None if cost is None else (cost - ref.best_corrected) / ref.best_corrected
        out["h2_success"] = int(h2_success(cost, ref.level_corrected, EPS))
        out["h2_share"] = h2_share(cost, ref.level_corrected, ref.best_corrected)
    return out
