"""Сверка нашего точного результата с литературным значением.

Классы: `equal` (оба доказаны и равны), `consistent` (интервалы пересекаются, хотя бы у одного оптимум не
доказан), `improved_gap` (мы доказали оптимум там, где у авторов диапазон), `conflict` (противоречие:
доказанные значения различны или интервалы не пересекаются), `no_literature` (в таблице авторов нет значения).
"""

from __future__ import annotations

from dtllm.tasks.salbp.reference.tables import LitRow


def classify(lit: LitRow | None, our_status: str, our_lb: int, our_ub: int | None) -> str:
    if lit is None:
        return "no_literature"
    if our_ub is None:
        return "consistent"
    our_proven = our_status == "OPTIMAL"
    if our_lb > lit.ub or our_ub < lit.lb:
        return "conflict"
    if lit.proven and our_proven:
        return "equal" if lit.lb == our_lb else "conflict"
    if our_proven and not lit.proven:
        return "improved_gap"
    return "consistent"
