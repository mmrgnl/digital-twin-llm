"""Загрузка и проверка канона цепи (canon/A/chain_NN.yaml).

load_chain(chain_id) -> Chain: валидация по schemas/canon_chain.schema.json и проверки
структуры: уникальные id стадий, концы дуг существуют, нет дубликатов дуг, граф
ациклический, флаги согласованы с данными, число стадий и дуг равно
Graphs/instance_description.xlsx и листу 'Summary Tables' исходного .xls.
"""

from __future__ import annotations

import functools
import json
from dataclasses import dataclass, field
from pathlib import Path

import openpyxl
import xlrd
import yaml
from jsonschema import Draft202012Validator

from dtllm.tasks.gsm.paths import CANON_A_DIR, DATA_A_DIR, SCHEMAS_DIR, WILLEMS_XLS

SCHEMA_PATH = SCHEMAS_DIR / "canon_chain.schema.json"
INSTANCE_DESCRIPTION_XLSX = DATA_A_DIR / "Graphs" / "instance_description.xlsx"


class CanonError(ValueError):
    """Канон цепи не прошёл проверку."""


@dataclass(frozen=True)
class Stage:
    id: str
    stage_time: float
    stage_cost: float
    avg_demand: float
    std_dev_demand: float
    service_level: float
    max_service_time: float
    rel_depth: int
    stage_time_std: float | None


@dataclass(frozen=True)
class Chain:
    chain_id: str
    source: dict
    flags: dict
    stages: tuple[Stage, ...]
    arcs: tuple[tuple[str, str], ...]
    index: dict[str, int] = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        object.__setattr__(self, "index", {s.id: i for i, s in enumerate(self.stages)})

    def stage(self, stage_id: str) -> Stage:
        return self.stages[self.index[stage_id]]

    def predecessors(self, stage_id: str) -> list[str]:
        return [a for a, b in self.arcs if b == stage_id]

    def successors(self, stage_id: str) -> list[str]:
        return [b for a, b in self.arcs if a == stage_id]


@functools.cache
def _validator() -> Draft202012Validator:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


@functools.cache
def expected_counts_instance_description() -> dict[str, tuple[int, int]]:
    """chain_id -> (стадии, дуги) по Graphs/instance_description.xlsx."""
    wb = openpyxl.load_workbook(INSTANCE_DESCRIPTION_XLSX, read_only=True, data_only=True)
    ws = wb["instances_structure"]
    out = {}
    for i, row in enumerate(ws.iter_rows(values_only=True)):
        if i == 0 or row[0] is None:
            continue
        out[f"{int(row[0]):02d}"] = (int(row[1]), int(row[2]))
    wb.close()
    return out


@functools.cache
def expected_counts_summary_tables() -> dict[str, tuple[int, int]]:
    """chain_id -> (стадии, дуги) по листу 'Summary Tables' (таблица с 'Total # Stages')."""
    book = xlrd.open_workbook(str(WILLEMS_XLS))
    sh = book.sheet_by_name("Summary Tables")
    hdr = None
    for r in range(sh.nrows):
        row = sh.row_values(r)
        if "Total # Stages" in row:
            hdr = r
            c_st, c_arc = row.index("Total # Stages"), row.index("Total # Arcs")
            break
    if hdr is None:
        raise CanonError("в Summary Tables не найден столбец 'Total # Stages'")
    out = {}
    for r in range(hdr + 1, sh.nrows):
        name = sh.cell_value(r, 1)
        if not isinstance(name, float):
            break
        out[f"{int(name):02d}"] = (int(sh.cell_value(r, c_st)), int(sh.cell_value(r, c_arc)))
    return out


def _is_acyclic(ids: list[str], arcs: list[tuple[str, str]]) -> bool:
    indeg = {i: 0 for i in ids}
    succ: dict[str, list[str]] = {i: [] for i in ids}
    for a, b in arcs:
        succ[a].append(b)
        indeg[b] += 1
    stack = [i for i in ids if indeg[i] == 0]
    seen = 0
    while stack:
        v = stack.pop()
        seen += 1
        for w in succ[v]:
            indeg[w] -= 1
            if indeg[w] == 0:
                stack.append(w)
    return seen == len(ids)


def validate_data(data: dict, *, check_counts: bool = True) -> None:
    """Проверки схемы и структуры; CanonError при нарушении."""
    errors = sorted(_validator().iter_errors(data), key=lambda e: list(e.absolute_path))
    if errors:
        e = errors[0]
        raise CanonError(f"схема: {'/'.join(map(str, e.absolute_path))}: {e.message}")
    cid = data["chain_id"]
    ids = [s["id"] for s in data["stages"]]
    if len(set(ids)) != len(ids):
        raise CanonError(f"цепь {cid}: повторяются id стадий")
    known = set(ids)
    arcs = [(a["source"], a["target"]) for a in data["arcs"]]
    for a, b in arcs:
        if a not in known or b not in known:
            raise CanonError(f"цепь {cid}: дуга ({a}, {b}) ссылается на несуществующую стадию")
        if a == b:
            raise CanonError(f"цепь {cid}: петля {a}")
    if len(set(arcs)) != len(arcs):
        raise CanonError(f"цепь {cid}: дубликаты дуг")
    if not _is_acyclic(ids, arcs):
        raise CanonError(f"цепь {cid}: граф содержит цикл")
    from dtllm.tasks.gsm.canon.convert import compute_flags  # без циклического импорта на уровне модуля

    if compute_flags(data["stages"], data["arcs"]) != data["flags"]:
        raise CanonError(f"цепь {cid}: флаги не согласованы с данными")
    if check_counts and "parent_chain" not in data["source"]:  # у копий чисел нет в таблицах Willems
        got = (len(ids), len(arcs))
        for name, table in (("instance_description.xlsx", expected_counts_instance_description()),
                            ("Summary Tables", expected_counts_summary_tables())):
            if table.get(cid) != got:
                raise CanonError(f"цепь {cid}: (стадии, дуги)={got}, а в {name} {table.get(cid)}")


def chain_from_data(data: dict) -> Chain:
    stages = tuple(Stage(**s) for s in data["stages"])
    arcs = tuple((a["source"], a["target"]) for a in data["arcs"])
    return Chain(data["chain_id"], data["source"], data["flags"], stages, arcs)


def load_chain(chain_id: str | int, canon_dir: Path | None = None, *, check_counts: bool = True) -> Chain:
    cid = f"{int(chain_id):02d}"
    path = Path(canon_dir or CANON_A_DIR) / f"chain_{cid}.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if data.get("chain_id") != cid:
        raise CanonError(f"{path.name}: chain_id={data.get('chain_id')!r}")
    validate_data(data, check_counts=check_counts)
    return chain_from_data(data)


def load_chain_file(path: Path, *, check_counts: bool = False) -> Chain:
    """Загрузка канона из произвольного файла (копии этапа 4); chain_id берётся из файла."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    validate_data(data, check_counts=check_counts)
    return chain_from_data(data)


def load_all(canon_dir: Path | None = None) -> dict[str, Chain]:
    return {f"{i:02d}": load_chain(i, canon_dir) for i in range(1, 39)}
