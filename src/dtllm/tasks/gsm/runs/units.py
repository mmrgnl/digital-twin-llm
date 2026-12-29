"""Единицы анализа (оригиналы и копии), их каноны и эталоны.

Эталоны единицы (предрегистрация, раздел 2):
- оригинал: `ref_moncayo` = стоимость решения Moncayo 35min, пересчитанная нашим оценщиком в moncayo;
  `level_corrected` = то же решение в corrected; `best_corrected` = точный оптимум (HiGHS, `exact/corrected`);
- копия: `ref_moncayo` = стоимость лучшего найденного решения копии в moncayo (`exact_perturbed/moncayo`),
  «решение уровня Moncayo» = это решение; `best_corrected` из `exact_perturbed/corrected`;
- `h2_selected` = (level_corrected - best_corrected) / level_corrected > 0,005.

Эталоны части test читаются только из закрытой папки (`Layout.closed`), и только модулями
оркестратора (collect, baselines), которые агенту недоступны.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import yaml

from dtllm.tasks.gsm.analysis import UnitReference
from dtllm.tasks.gsm.canon.load import Chain, load_chain, load_chain_file
from dtllm.tasks.gsm.model.evaluate import evaluate
from dtllm.tasks.gsm.paths import CANON_A_DIR, REPO_ROOT
from dtllm.tasks.gsm.split.layout import Layout

SPLIT_YAML = REPO_ROOT / "experiments" / "gsm" / "split_A.yaml"
SPLIT_YAML_V2 = REPO_ROOT / "experiments" / "gsm" / "split_A_v2.yaml"
H2_THRESHOLD = 0.005
PARTS = ("tune", "validation", "control", "test")
MONCAYO_GROUP = "35min"


@dataclass(frozen=True)
class Unit:
    unit_id: str          # номер оригинала ("07") или copy_id ("cp...")
    cluster: str          # номер исходной цепи
    part: str
    kind: str             # original | copy
    canon_path: Path

    def load_chain(self) -> Chain:
        if self.kind == "original":
            return load_chain(self.unit_id)
        return load_chain_file(self.canon_path)


@dataclass(frozen=True)
class UnitRef:
    unit: Unit
    ref_moncayo: float
    level_corrected: float
    best_corrected: float
    h2_selected: bool
    level_solution: dict      # {"S": ..., "SI": ...}: решение уровня Moncayo

    def to_analysis(self) -> UnitReference:
        return UnitReference(self.unit.unit_id, self.unit.cluster, self.ref_moncayo, self.level_corrected,
                             self.best_corrected, self.h2_selected)

    def eval_models(self) -> tuple[str, ...]:
        return ("moncayo", "corrected") if self.h2_selected else ("moncayo",)


def split_yaml_for_wave(wave: str) -> Path:
    """Публичный файл разбиения волны: v1 (A-v1) или v2 (A-v2)."""
    return SPLIT_YAML if wave == "v1" else SPLIT_YAML_V2


def load_split(split_yaml: Path | None = None) -> dict:
    return yaml.safe_load(Path(split_yaml or SPLIT_YAML).read_text(encoding="utf-8"))


def list_units(part: str, layout: Layout | None = None, *, kind: str = "all", clusters: list[str] | None = None,
               split_yaml: Path | None = None) -> list[Unit]:
    """Единицы части: оригиналы, затем копии (по цепям). Для test копии берутся из закрытого манифеста."""
    if part not in PARTS:
        raise ValueError(f"часть разбиения: одна из {PARTS}")
    if kind not in ("all", "originals", "copies"):
        raise ValueError("kind: all | originals | copies")
    layout = layout or Layout.default()
    split = load_split(split_yaml)
    chains = [str(c) for c in split["parts"][part] if not clusters or str(c) in clusters]
    units: list[Unit] = []
    if kind in ("all", "originals"):
        units += [Unit(c, c, part, "original", CANON_A_DIR / f"chain_{c}.yaml") for c in chains]
    if kind in ("all", "copies"):
        if part == "test":
            manifest = json.loads((layout.closed / "manifest.json").read_text(encoding="utf-8"))
            copies = {c: m["parent_chain"] for c, m in sorted(manifest["copies"].items()) if m["part"] == "test"}
            by_parent: dict[str, list[str]] = {}
            for cid, parent in copies.items():
                by_parent.setdefault(parent, []).append(cid)
        else:
            by_parent = {c: [e["copy_id"] for e in split["copies_public"].get(part, {}).get(c, [])] for c in chains}
        for c in chains:
            for cid in by_parent.get(c, []):
                units.append(Unit(cid, c, part, "copy", layout.canon_path(part, cid)))
    return units


def _read(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def unit_reference(unit: Unit, layout: Layout | None = None) -> UnitRef:
    layout = layout or Layout.default()
    chain = unit.load_chain()
    if unit.kind == "original":
        m = _read(layout.originals_ref / "moncayo" / MONCAYO_GROUP / f"chain_{unit.unit_id}.json")
        level = {"S": m["S"], "SI": m["SI"]}
        best = _read(layout.originals_ref / "exact" / "corrected" / f"chain_{unit.unit_id}.json")["cost"]
    else:
        m = _read(layout.ref_path(unit.part, "moncayo", unit.unit_id))
        level = {"S": m["S"], "SI": m["SI"]}
        best = _read(layout.ref_path(unit.part, "corrected", unit.unit_id))["cost"]
    r_m = evaluate(chain, level, "moncayo")
    r_c = evaluate(chain, level, "corrected")
    if not (r_m.feasible and r_c.feasible):
        raise ValueError(f"{unit.unit_id}: решение уровня Moncayo недопустимо в оценщике")
    h2 = bool(best is not None and (r_c.cost - best) / r_c.cost > H2_THRESHOLD)
    return UnitRef(unit, r_m.cost, r_c.cost, best, h2, level)
