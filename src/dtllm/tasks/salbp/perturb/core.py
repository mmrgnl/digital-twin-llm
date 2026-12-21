"""Возмущения экземпляра SALBP-1 в сыром каноне.

`perturb_instance(d, seed, params)` возвращает новый канон-словарь той же схемы и отображение
исходный номер задачи -> новый номер. Детерминированно по seed (отдельный `random.Random`).

Что меняется:
- времена задач: логнормальный множитель с обрезкой, округление до целого, результат не меньше 1
  (нулевые времена остаются нулевыми) и не больше такта (задача всегда помещается на станцию);
  такт не меняется;
- рёбра (реальные изменения): каждое ребро удаляется с вероятностью `edge_drop`; добавляется
  `edge_add` * |E| новых рёбер между задачами, ещё не связанными в транзитивном замыкании, строго по
  порядку исходного топологического порядка (граф остаётся ациклическим);
- рёбра (нейтральные): после этого граф приводится к транзитивной редукции и к нему добавляется
  случайное подмножество рёбер, уже следующих из замыкания (доля `redundant_frac` от числа рёбер
  редукции). Замыкание, а значит и задача, не меняются, меняется только вид графа;
- нумерация задач заменяется случайной перестановкой 1..n; строки задач идут по новому номеру
  (схема требует 1..n подряд), список рёбер перемешивается; имя копии нейтральное.

Копия, у которой нет решения (задача длиннее такта), невозможна по построению (время обрезано тактом).
"""

from __future__ import annotations

import copy
import hashlib
import random
from dataclasses import asdict, dataclass

PERTURB_VERSION = "1"
COPY_SET = "perturbed"


@dataclass(frozen=True)
class PerturbParams:
    """Параметры возмущения с версией (записываются в манифест)."""

    version: str = PERTURB_VERSION
    time_sigma: float = 0.15
    time_clip: tuple[float, float] = (0.7, 1.4)
    edge_drop: float = 0.03
    edge_add: float = 0.03
    redundant_frac: float = 0.25

    def to_dict(self) -> dict:
        return asdict(self)


def derive_seed(base: int, attempt: int) -> int:
    """Seed попытки `attempt` из базового seed (64 бита, детерминированно)."""
    return int(hashlib.sha256(f"attempt:{base}:{attempt}".encode()).hexdigest()[:16], 16)


def seed_id_from_seed(seed: int) -> str:
    """Идентификатор seed (12 hex); сам seed по нему не восстанавливается за разумное время."""
    return hashlib.sha256(f"seed-id:{seed}".encode()).hexdigest()[:12]


def copy_id_from_seed(seed: int) -> str:
    """Нейтральный идентификатор копии `cp` + 8 hex (не содержит имени исходного экземпляра)."""
    return "cp" + hashlib.sha256(f"copy-id:{seed}".encode()).hexdigest()[:8]


def _closure(n: int, edges: set[tuple[int, int]]) -> list[int]:
    """Маски потомков (бит j-1 = задача j) для графа с задачами 1..n, рёбра в любом порядке."""
    succ: list[list[int]] = [[] for _ in range(n + 1)]
    indeg = [0] * (n + 1)
    for i, j in edges:
        succ[i].append(j)
        indeg[j] += 1
    order, stack = [], [v for v in range(1, n + 1) if indeg[v] == 0]
    while stack:
        v = stack.pop()
        order.append(v)
        for w in succ[v]:
            indeg[w] -= 1
            if indeg[w] == 0:
                stack.append(w)
    if len(order) != n:
        raise ValueError("цикл в графе предшествования")
    desc = [0] * (n + 1)
    for v in reversed(order):
        m = 0
        for w in succ[v]:
            m |= desc[w] | (1 << (w - 1))
        desc[v] = m
    return desc


def _bits(mask: int):
    while mask:
        low = mask & -mask
        yield low.bit_length()
        mask ^= low


def transitive_reduction(n: int, edges: set[tuple[int, int]]) -> set[tuple[int, int]]:
    desc = _closure(n, edges)
    succ: dict[int, list[int]] = {}
    for i, j in edges:
        succ.setdefault(i, []).append(j)
    keep = set()
    for i, j in edges:
        # (i, j) лишнее, если j достижимо из i через другого непосредственного преемника
        if not any(k != j and (desc[k] >> (j - 1)) & 1 for k in succ[i]):
            keep.add((i, j))
    return keep


def _kahn_position(n: int, edges: set[tuple[int, int]]) -> dict[int, int]:
    import heapq
    indeg = [0] * (n + 1)
    succ: list[list[int]] = [[] for _ in range(n + 1)]
    for i, j in edges:
        indeg[j] += 1
        succ[i].append(j)
    heap = [v for v in range(1, n + 1) if indeg[v] == 0]
    heapq.heapify(heap)
    pos: dict[int, int] = {}
    while heap:
        v = heapq.heappop(heap)
        pos[v] = len(pos)
        for w in succ[v]:
            indeg[w] -= 1
            if indeg[w] == 0:
                heapq.heappush(heap, w)
    return pos


def perturb_edges(n: int, edges: list[tuple[int, int]], rng: random.Random,
                  params: PerturbParams) -> list[tuple[int, int]]:
    """Реальные и нейтральные изменения рёбер (номера задач исходные). Результат упорядочен по (i, j)."""
    base = {(i, j) for i, j in edges}
    pos = _kahn_position(n, base)  # топологический порядок исходного графа: новые рёбра идут по нему
    cur = {e for e in sorted(base) if rng.random() >= params.edge_drop}
    n_add = round(params.edge_add * len(base))
    desc = _closure(n, cur)
    tries = 0
    added = 0
    while added < n_add and tries < 50 * max(n_add, 1):
        tries += 1
        a, b = rng.sample(range(1, n + 1), 2)
        if pos[a] > pos[b]:
            a, b = b, a
        if (desc[a] >> (b - 1)) & 1 or (desc[b] >> (a - 1)) & 1:
            continue  # уже связаны в замыкании
        cur.add((a, b))
        desc = _closure(n, cur)
        added += 1
    reduction = transitive_reduction(n, cur)
    desc = _closure(n, reduction)
    implied = sorted((i, j) for i in range(1, n + 1) for j in _bits(desc[i]) if (i, j) not in reduction)
    if implied and reduction:
        q = min(1.0, params.redundant_frac * len(reduction) / len(implied))
        extra = {e for e in implied if rng.random() < q}
    else:
        extra = set()
    return sorted(reduction | extra)


def perturb_instance_full(inst: dict, seed: int, params: PerturbParams | None = None) -> tuple[dict, dict[int, int]]:
    """Возмущённая копия канон-словаря и отображение исходный номер -> новый номер."""
    params = params or PerturbParams()
    rng = random.Random(seed)
    n, c = inst["n_tasks"], inst["cycle_time"]
    times = []
    for t in inst["tasks"]:
        mult = min(max(rng.lognormvariate(0.0, params.time_sigma), params.time_clip[0]), params.time_clip[1])
        old = t["time"]
        times.append(0 if old == 0 else min(c, max(1, round(old * mult))))
    edges = perturb_edges(n, [tuple(e) for e in inst["precedences"]], rng, params)
    perm = list(range(1, n + 1))
    rng.shuffle(perm)
    rename = {old: perm[old - 1] for old in range(1, n + 1)}
    new_times = [0] * n
    for old in range(1, n + 1):
        new_times[rename[old] - 1] = times[old - 1]
    new_edges = [[rename[i], rename[j]] for i, j in edges]
    rng.shuffle(new_edges)
    cid = copy_id_from_seed(seed)
    source = {k: copy.deepcopy(v) for k, v in inst["source"].items() if k in ("file", "md5")}
    source["parent_instance"] = inst["instance_id"]
    source["perturbation"] = {"version": params.version, "seed_id": seed_id_from_seed(seed)}
    out = {
        "instance_id": cid, "problem": "SALBP-1", "set": COPY_SET, "name": cid,
        "n_tasks": n, "cycle_time": c,
        "tasks": [{"id": k + 1, "time": new_times[k]} for k in range(n)],
        "precedences": new_edges, "source": source,
    }
    return out, rename


def perturb_instance(inst: dict, seed: int, params: PerturbParams | None = None) -> dict:
    return perturb_instance_full(inst, seed, params)[0]


def map_assignment(assignment: dict[int, int], rename: dict[int, int]) -> dict[int, int]:
    """Назначение исходного экземпляра в номерах копии."""
    return {rename[t]: s for t, s in assignment.items()}


__all__ = ["PERTURB_VERSION", "COPY_SET", "PerturbParams", "derive_seed", "seed_id_from_seed",
           "copy_id_from_seed", "perturb_instance", "perturb_instance_full", "perturb_edges",
           "transitive_reduction", "map_assignment"]
