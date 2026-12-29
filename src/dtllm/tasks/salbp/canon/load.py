"""Загрузка и проверка канона экземпляра SALBP-1 (canon/B/<набор>/<экземпляр>.yaml).

load_instance(path) -> Instance: валидация по schemas/salbp_canon.schema.json и структурные
проверки (номера задач 1..n, концы рёбер существуют, нет петель и дубликатов, граф ациклический).
"""

from __future__ import annotations

import functools
import json
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from jsonschema import Draft202012Validator

from dtllm.tasks.salbp.paths import CANON_B_DIR, SCHEMAS_DIR

SCHEMA_PATH = SCHEMAS_DIR / "salbp_canon.schema.json"


class CanonError(ValueError):
    """Канон экземпляра не прошёл проверку."""


@dataclass(frozen=True)
class Instance:
    instance_id: str
    set: str
    name: str
    cycle_time: int
    times: tuple[int, ...]  # times[i] — время задачи i+1
    edges: tuple[tuple[int, int], ...]  # прямые отношения (i, j), номера с единицы
    source: dict = field(default_factory=dict, compare=False)
    preds: tuple[tuple[int, ...], ...] = field(init=False, repr=False, compare=False)
    succs: tuple[tuple[int, ...], ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        n = len(self.times)
        p: list[list[int]] = [[] for _ in range(n)]
        s: list[list[int]] = [[] for _ in range(n)]
        for i, j in self.edges:
            p[j - 1].append(i)
            s[i - 1].append(j)
        object.__setattr__(self, "preds", tuple(tuple(x) for x in p))
        object.__setattr__(self, "succs", tuple(tuple(x) for x in s))

    @property
    def n(self) -> int:
        return len(self.times)

    def time(self, task: int) -> int:
        return self.times[task - 1]

    @property
    def total_time(self) -> int:
        return sum(self.times)


def topological_order(n: int, edges) -> list[int]:
    """Порядок Кана (по возрастанию номера среди готовых, детерминированно); при цикле CanonError."""
    import heapq

    indeg = [0] * (n + 1)
    succ: list[list[int]] = [[] for _ in range(n + 1)]
    for i, j in edges:
        indeg[j] += 1
        succ[i].append(j)
    heap = [v for v in range(1, n + 1) if indeg[v] == 0]
    heapq.heapify(heap)
    order = []
    while heap:
        v = heapq.heappop(heap)
        order.append(v)
        for w in succ[v]:
            indeg[w] -= 1
            if indeg[w] == 0:
                heapq.heappush(heap, w)
    if len(order) != n:
        raise CanonError("граф предшествования содержит цикл")
    return order


@functools.cache
def _validator() -> Draft202012Validator:
    return Draft202012Validator(json.loads(SCHEMA_PATH.read_text(encoding="utf-8")))


def instance_from_dict(d: dict) -> Instance:
    errors = sorted(_validator().iter_errors(d), key=lambda e: list(e.path))
    if errors:
        e = errors[0]
        raise CanonError(f"схема: {'/'.join(map(str, e.path))}: {e.message}")
    tasks = d["tasks"]
    n = d["n_tasks"]
    if [t["id"] for t in tasks] != list(range(1, n + 1)):
        raise CanonError("задачи должны идти подряд с номерами 1..n_tasks")
    edges = [tuple(e) for e in d["precedences"]]
    if len(set(edges)) != len(edges):
        raise CanonError("дубликаты рёбер")
    for i, j in edges:
        if not (1 <= i <= n and 1 <= j <= n) or i == j:
            raise CanonError(f"некорректное ребро {i},{j}")
    topological_order(n, edges)
    return Instance(
        instance_id=d["instance_id"], set=d["set"], name=d["name"], cycle_time=d["cycle_time"],
        times=tuple(t["time"] for t in tasks), edges=tuple(edges), source=dict(d["source"]),
    )


def load_instance(path: str | Path) -> Instance:
    p = Path(path)
    return instance_from_dict(yaml.safe_load(p.read_text(encoding="utf-8")))


def canon_path(set_name: str, instance_id: str, root: Path = CANON_B_DIR) -> Path:
    return root / set_name / f"{instance_id}.yaml"


def list_instances(set_name: str, root: Path = CANON_B_DIR) -> list[Path]:
    return sorted((root / set_name).glob("*.yaml"))
