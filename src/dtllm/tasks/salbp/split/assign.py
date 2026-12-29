"""Выбор исходных экземпляров B и разбиение на tune / validation / test (чистые функции, без файлов).

Выбор (`select_units`). Берутся только экземпляры с доказанным оптимумом, подтверждённым двумя
источниками (статус `OPTIMAL` у нашего CP-SAT и совпадение с литературным доказанным значением, класс
сверки `equal`):
- Scholl 1993: графы с n от 25 до 89 (14 графов), у каждого до двух тактов (если есть «трудный» экземпляр,
  где эвристика не оптимальна, один из двух берётся из них; такты с разными m*); исключены экземпляры,
  у которых доказательство заняло больше 60 с (копии таких графов могут не доказываться за лимит);
  Wee-Mag c = 32, 33, 34, 47 и другие без доказательства отсеиваются условием статуса;
- Otto 2013, n = 20: 12 экземпляров, 6 «трудных» и 6 «простых», по два на каждую треть order strength.

Разбиение (`assign_parts`) идёт по ГРАФУ: все такты одного графа Scholl, оригиналы и все их копии лежат
в одной части. Для Otto каждый экземпляр это отдельный граф. Две независимые жеребьёвки (Scholl:
3 tune, 3 validation, 8 test графов; Otto: 3, 3, 6) с проверками покрытия страт; публичный seed
`SPLIT_SEED`; если проверка не прошла, берётся следующая жеребьёвка (`draw`).
"""

from __future__ import annotations

import random
from dataclasses import dataclass

SPLIT_SEED = 20261221  # публичный seed выбора и жеребьёвки
PARTS = ("tune", "validation", "test")
COPIES_PER_UNIT = {"tune": 2, "validation": 2, "test": 3}
SCHOLL_QUOTAS = {"tune": 3, "validation": 3, "test": 8}
OTTO_QUOTAS = {"tune": 3, "validation": 3, "test": 6}
SCHOLL_N_RANGE = (25, 89)
MAX_PROOF_SECONDS = 60.0
SCHOLL_PER_GRAPH = 2
OTTO_HARD, OTTO_EASY = 6, 6
SIZE_BANDS = ("<=35", "36-60", ">60")
SIZE_LIMITS = (35, 60)


class SplitError(ValueError):
    pass


def size_band(n: int) -> str:
    for limit, name in zip(SIZE_LIMITS, SIZE_BANDS):
        if n <= limit:
            return name
    return SIZE_BANDS[-1]


def graph_of(set_name: str, instance_id: str) -> str:
    """Идентификатор графа: у Scholl имя до `_c<такт>`, у Otto сам экземпляр."""
    return instance_id.rsplit("_c", 1)[0] if set_name == "scholl1993" else instance_id


def eligible(row: dict) -> bool:
    """Доказанный оптимум, подтверждённый литературой (`row` — строка exact_summary.csv)."""
    return row["status"] == "OPTIMAL" and row["comparison"] == "equal"


def select_units(rows: list[dict], order_strength: dict[str, float], seed: int = SPLIT_SEED) -> list[dict]:
    """Список исходных экземпляров. `rows`: строки exact_summary.csv (все наборы); `order_strength`: id -> OS."""
    chosen: list[dict] = []

    def unit(r: dict) -> dict:
        n = int(r["n_tasks"])
        return {
            "unit_id": r["instance_id"], "set": r["set"], "graph": graph_of(r["set"], r["instance_id"]),
            "n_tasks": n, "cycle_time": int(r["cycle_time"]), "m_star": int(r["n_stations"]),
            "hard": int(r["heuristic_stations"]) > int(r["n_stations"]),
            "order_strength": round(order_strength[r["instance_id"]], 3), "band": size_band(n),
        }

    scholl: dict[str, list[dict]] = {}
    for r in rows:
        if r["set"] == "scholl1993" and eligible(r) and SCHOLL_N_RANGE[0] <= int(r["n_tasks"]) <= SCHOLL_N_RANGE[1] \
                and float(r["runtime"]) <= MAX_PROOF_SECONDS:
            scholl.setdefault(graph_of(r["set"], r["instance_id"]), []).append(unit(r))
    for g in sorted(scholl):
        rng = random.Random(f"{seed}:select:{g}")
        pool = sorted(scholl[g], key=lambda u: u["cycle_time"])
        hard = [u for u in pool if u["hard"]]
        first = rng.choice(hard or pool)
        rest = [u for u in pool if u is not first]
        diff = [u for u in rest if u["m_star"] != first["m_star"]] or rest
        picks = [first] + ([rng.choice(diff)] if diff and SCHOLL_PER_GRAPH > 1 else [])
        chosen += sorted(picks, key=lambda u: u["cycle_time"])

    otto = [unit(r) for r in rows if r["set"] == "otto2013_n20" and eligible(r)]
    if not otto:
        return chosen
    rng = random.Random(f"{seed}:select:otto")
    os_sorted = sorted(u["order_strength"] for u in otto)
    cuts = (os_sorted[len(os_sorted) // 3], os_sorted[2 * len(os_sorted) // 3])

    def tercile(u):
        return sum(u["order_strength"] > c for c in cuts)

    for hard, count in ((True, OTTO_HARD), (False, OTTO_EASY)):
        pool = sorted((u for u in otto if u["hard"] == hard), key=lambda u: u["unit_id"])
        by_t = {t: [u for u in pool if tercile(u) == t] for t in range(3)}
        per = count // 3
        for t in range(3):
            if len(by_t[t]) < per:
                raise SplitError(f"Otto: мало экземпляров в страте hard={hard}, tercile={t}")
            chosen += rng.sample(by_t[t], per)
    return chosen


@dataclass(frozen=True)
class Assignment:
    parts: dict[str, list[str]]  # часть -> отсортированный список идентификаторов ГРАФОВ
    seed: int
    draws: dict[str, int]        # номер принятой жеребьёвки по семействам графов (scholl, otto)

    def part_of(self, graph: str) -> str:
        for part, graphs in self.parts.items():
            if graph in graphs:
                return part
        raise KeyError(graph)


def _draw(groups: dict[str, dict], quotas: dict[str, int], seed: int, tag: str, checks, max_draws: int = 10_000):
    ids = sorted(groups)
    if len(ids) != sum(quotas.values()):
        raise SplitError(f"{tag}: графов {len(ids)}, а квоты дают {sum(quotas.values())}")
    last = ""
    for draw in range(max_draws):
        rng = random.Random(f"{seed}:{tag}:{draw}")
        shuffled = ids[:]
        rng.shuffle(shuffled)
        labels = [p for p in PARTS for _ in range(quotas[p])]
        rng.shuffle(labels)
        parts: dict[str, list[str]] = {p: [] for p in PARTS}
        for g, p in zip(shuffled, labels):
            parts[p].append(g)
        parts = {p: sorted(v) for p, v in parts.items()}
        last = checks(parts, groups) or ""
        if not last:
            return parts, draw
    raise SplitError(f"{tag}: не найдена жеребьёвка за {max_draws} попыток: {last}")


def _scholl_checks(parts, groups):
    for p, need_hard in (("tune", 1), ("validation", 1), ("test", 4)):
        if sum(groups[g]["hard"] for g in parts[p]) < need_hard:
            return f"в {p} мало графов с трудными экземплярами"
    if {groups[g]["band"] for g in parts["test"]} != set(SIZE_BANDS):
        return "в test представлены не все полосы размера"
    for p in ("tune", "validation"):
        if len({groups[g]["band"] for g in parts[p]}) < 2:
            return f"в {p} одна полоса размера"
    return None


def _otto_checks(parts, groups):
    for p, need in (("tune", 1), ("validation", 1), ("test", 2)):
        if sum(groups[g]["hard"] for g in parts[p]) < need or sum(not groups[g]["hard"] for g in parts[p]) < 1:
            return f"в {p} нарушен баланс трудных и простых"
    return None


def assign_parts(units: list[dict], seed: int = SPLIT_SEED) -> Assignment:
    """Разбиение графов; `units` — результат `select_units`."""
    scholl_groups: dict[str, dict] = {}
    otto_groups: dict[str, dict] = {}
    for u in units:
        if u["set"] == "scholl1993":
            g = scholl_groups.setdefault(u["graph"], {"hard": False, "band": u["band"]})
            g["hard"] = g["hard"] or u["hard"]
        else:
            otto_groups[u["graph"]] = {"hard": u["hard"], "band": u["band"]}
    sp, sd = _draw(scholl_groups, SCHOLL_QUOTAS, seed, "scholl", _scholl_checks)
    op, od = _draw(otto_groups, OTTO_QUOTAS, seed, "otto", _otto_checks)
    parts = {p: sorted(sp[p] + op[p]) for p in PARTS}
    return Assignment(parts, seed, {"scholl": sd, "otto": od})
