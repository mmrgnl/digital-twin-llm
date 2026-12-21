"""Общий старт B: по одной задаче на станцию в топологическом порядке (допустимо всегда, m = n).

Одинаков для агента (рабочее решение) и простых методов. Даёт худшую допустимую цель и не раскрывает
структуру решения: порядок станций определяется только графом предшествования.
"""

from dtllm.tasks.salbp.canon.load import Instance, topological_order


def common_start(inst: Instance) -> dict[int, int]:
    return {task: k for k, task in enumerate(topological_order(inst.n, inst.edges), start=1)}
