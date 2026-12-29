"""Единицы прогонов B (открытые части): исходные экземпляры и их копии с эталоном m*.

Читает публичный `experiments/salbp/split_B.yaml` (после `split finalize`) и открытые каталоги derived/.
Часть test здесь недоступна (ValueError): каноны и эталоны test лежат в закрытой папке и читаются только
модулями оркестратора.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import yaml

from dtllm.tasks.salbp.canon.load import Instance, load_instance
from dtllm.tasks.salbp.paths import SPLIT_B_YAML
from dtllm.tasks.salbp.split.layout import Layout, original_canon_path

OPEN_PARTS = ("tune", "validation")


@dataclass(frozen=True)
class Unit:
    unit_id: str      # id экземпляра (оригинал) или копии
    cluster: str      # исходный экземпляр (оригинал и его копии: один кластер)
    kind: str         # original | copy
    part: str
    set: str
    canon_path: Path
    m_star: int       # доказанный оптимум
    n_tasks: int
    hard: bool        # у исходного экземпляра простая эвристика не оптимальна

    def load(self) -> Instance:
        return load_instance(self.canon_path)


def list_units(parts: tuple[str, ...] = OPEN_PARTS, split_yaml: Path = SPLIT_B_YAML,
               layout: Layout | None = None) -> list[Unit]:
    bad = set(parts) - set(OPEN_PARTS)
    if bad:
        raise ValueError(f"части {sorted(bad)} недоступны: закрытые данные читает только оркестратор")
    layout = layout or Layout.default()
    doc = yaml.safe_load(split_yaml.read_text(encoding="utf-8"))
    out: list[Unit] = []
    for uid, info in sorted(doc["units"].items()):
        part = info["part"]
        if part not in parts:
            continue
        out.append(Unit(uid, uid, "original", part, info["set"], original_canon_path(info["set"], uid),
                        info["m_star"], info["n_tasks"], info["hard_for_heuristic"]))
        for c in doc["copies_public"].get(part, {}).get(uid, []):
            ref = json.loads(layout.ref_path(part, c["copy_id"]).read_text())
            out.append(Unit(c["copy_id"], uid, "copy", part, "perturbed", layout.canon_path(part, c["copy_id"]),
                            ref["n_stations"], info["n_tasks"], info["hard_for_heuristic"]))
    return out
