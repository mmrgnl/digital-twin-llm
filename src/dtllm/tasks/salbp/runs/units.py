"""Единицы прогонов B (оригиналы и копии) с эталонами: открытые части из derived/, test из закрытой папки B.

Единица (`RunUnit`): оригинал или копия; кластер анализа = ИСХОДНЫЙ ГРАФ (все такты графа Scholl, их оригиналы и
копии: у них общая структура; у Otto граф = экземпляр). Эталон единицы: доказанный оптимум `m_star` и решение
CP-SAT (`reference`). Признак `hard`: лучшая из трёх простых эвристик не достигает `m*` (у оригинала по
`exact_summary.csv`, у копии `heuristic_gap > 0` по сводке копий); он определяет подмножество H2 B. Копия, принятая
ниже целевого уровня фильтра (`filter_passed = False`), входит в H1 и H3, но не в подмножество H2 (см.
`docs/family_B.md`, раздел «Прогоны»).

Эталоны части test читаются только из закрытой папки и только модулями оркестратора (collect, baselines,
analysis_report); агенту они недоступны.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from dtllm.core.paths import DERIVED_DIR
from dtllm.tasks.salbp.canon.load import Instance, load_instance
from dtllm.tasks.salbp.paths import SPLIT_B_YAML
from dtllm.tasks.salbp.split.layout import Layout, original_canon_path
from dtllm.tasks.salbp.split.pipeline import read_originals_summary

PARTS = ("tune", "validation", "test")
SETS = ("scholl1993", "otto2013_n20")


@dataclass(frozen=True)
class RunContext:
    """Всё, что нужно прогонам снаружи кода: раскладка файлов B, корень derived/, публичный split_B.yaml."""
    layout: Layout
    derived: Path = DERIVED_DIR
    split_yaml: Path = SPLIT_B_YAML

    @classmethod
    def default(cls) -> "RunContext":
        return cls(Layout.default())


@dataclass(frozen=True)
class RunUnit:
    unit_id: str          # id оригинала или копии
    cluster: str          # исходный граф
    instance: str         # id исходного экземпляра (у оригинала равен unit_id)
    part: str
    kind: str             # original | copy
    set: str              # scholl1993 | otto2013_n20 | perturbed
    canon_path: Path
    ref_path: Path
    m_star: int
    n_tasks: int
    hard: bool            # простая эвристика не достигает m* у этой единицы
    filter_passed: bool = True   # у оригиналов True; у копий уровень фильтра достиг цели
    filter_level: str = ""

    def load(self) -> Instance:
        return load_instance(self.canon_path)

    def reference(self) -> dict:
        """Эталон-решение CP-SAT: `assignment` (список станций по задачам 1..n), `status`, `n_stations`, границы."""
        return json.loads(Path(self.ref_path).read_text(encoding="utf-8"))

    def reference_assignment(self) -> dict[int, int]:
        return {i + 1: s for i, s in enumerate(self.reference()["assignment"])}


def _read_csv(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def _truthy(value) -> bool:
    return str(value).strip().lower() in ("1", "true", "yes")


def _set_of(instance_id: str) -> str:
    for name in SETS:
        if original_canon_path(name, instance_id).exists():
            return name
    raise FileNotFoundError(f"нет канона оригинала {instance_id}")


def _originals_info(ctx: RunContext) -> dict[str, dict]:
    return {r["instance_id"]: r for r in read_originals_summary(ctx.layout)}


def _copy_rows(ctx: RunContext, part: str) -> dict[str, dict]:
    path = ctx.layout.closed / "test_summary.csv" if part == "test" else ctx.layout.originals_ref / "perturbed_summary.csv"
    return {r["copy_id"]: r for r in _read_csv(path) if r["part"] == part}


def list_run_units(part: str, ctx: RunContext | None = None, *, kind: str = "all",
                   clusters: list[str] | tuple[str, ...] | None = None) -> list[RunUnit]:
    """Единицы части: оригиналы, затем копии (по графам и экземплярам). Для test используется закрытая папка."""
    if part not in PARTS:
        raise ValueError(f"часть разбиения: одна из {PARTS}")
    if kind not in ("all", "originals", "copies"):
        raise ValueError("kind: all | originals | copies")
    ctx = ctx or RunContext.default()
    lay = ctx.layout
    info = _originals_info(ctx)
    if part == "test":
        manifest = json.loads(lay.manifest_path.read_text(encoding="utf-8"))
        originals = {u: m["graph"] for u, m in manifest["units"].items() if m["part"] == "test"}
        copies_of: dict[str, list[str]] = {}
        for cid, m in sorted(manifest["copies"].items()):
            if m["part"] == "test":
                copies_of.setdefault(m["parent_instance"], []).append(cid)
    else:
        doc = yaml.safe_load(ctx.split_yaml.read_text(encoding="utf-8"))
        originals = {u: m["graph"] for u, m in doc["units"].items() if m["part"] == part}
        copies_of = {u: [c["copy_id"] for c in doc["copies_public"].get(part, {}).get(u, [])] for u in originals}
    crows = _copy_rows(ctx, part)
    units: list[RunUnit] = []
    for uid in sorted(originals):
        graph = originals[uid]
        if clusters and graph not in clusters:
            continue
        set_name = _set_of(uid)
        row = info[uid]
        ref = lay.original_ref_path(set_name, uid)
        o = RunUnit(uid, graph, uid, part, "original", set_name, original_canon_path(set_name, uid), ref,
                    int(row["n_stations"]), int(row["n_tasks"]), int(row["heuristic_stations"]) > int(row["n_stations"]))
        if kind in ("all", "originals"):
            units.append(o)
        if kind in ("all", "copies"):
            for cid in copies_of.get(uid, []):
                r = crows[cid]
                units.append(RunUnit(cid, graph, uid, part, "copy", "perturbed", lay.canon_path(part, cid),
                                     lay.ref_path(part, cid), int(r["m_star"]), int(r["n_tasks"]),
                                     int(r["heuristic_gap"] or 0) > 0, _truthy(r["filter_passed"]), r["filter_level"]))
    return units
