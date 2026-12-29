"""Единицы разбиения C: канон, общий старт, оптимум и признак трудной задачи по id.

tune и validation читаются из derived/ по списку в experiments/ihtc/split_C.yaml. test доступна
только оркестратору: нужна закрытая папка (DTLLM_CLOSED_DIR_C), список берётся из её манифеста.
Каждая задача сама себе кластер.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import yaml

from .canon.convert import from_canon, load_canon
from .model.instance import Instance
from .model.nursing import Patients
from .model.solution import Solution
from .paths import SPLIT_C_YAML
from .split.layout import OPEN_PARTS, PARTS, Layout


@dataclass(frozen=True)
class Unit:
    unit_id: str
    part: str
    canon_path: Path
    reference_path: Path
    n_patients: int
    days: int
    rooms: int
    optimum: int      # доказанный полный оптимум
    start_cost: int   # стоимость общего старта
    hard: bool        # 30 случайных жадных построений дают разрыв больше 5%

    @property
    def cluster(self) -> str:
        return self.unit_id

    def load(self) -> Instance:
        return Instance(from_canon(load_canon(self.canon_path)))

    def start(self) -> Patients:
        instance = self.load()
        ref = json.loads(self.reference_path.read_text(encoding="utf-8"))
        return dict(sorted(Solution.from_json(instance, {"patients": ref["start_patients"]}).patients.items()))


def _unit(layout: Layout, part: str, unit_id: str) -> Unit:
    path = layout.ref_path(part, unit_id)
    ref = json.loads(path.read_text(encoding="utf-8"))
    return Unit(unit_id, part, layout.canon_path(part, unit_id), path, ref["cell"]["patients"], ref["cell"]["days"],
                ref["cell"]["rooms"], ref["value"], ref["start_value"], ref["hard"])


def list_units(parts: tuple[str, ...] = OPEN_PARTS, split_yaml: Path = SPLIT_C_YAML,
               layout: Layout | None = None) -> list[Unit]:
    if set(parts) - set(PARTS):
        raise ValueError(f"неизвестные части: {sorted(set(parts) - set(PARTS))}")
    layout = layout or Layout.default()
    out = []
    for part in parts:
        if part == "test":
            if not layout.manifest_path.exists():
                raise ValueError("часть test недоступна: нет закрытой папки с манифестом")
            ids = json.loads(layout.manifest_path.read_text(encoding="utf-8"))["units"]
        else:
            doc = yaml.safe_load(split_yaml.read_text(encoding="utf-8"))
            ids = [u for u, v in doc["units"].items() if v["part"] == part]
        out += [_unit(layout, part, u) for u in sorted(ids)]
    return out


def load_unit(unit_id: str, split_yaml: Path = SPLIT_C_YAML, layout: Layout | None = None) -> Unit:
    """Единица по id; id вида t-… ищется в закрытой части."""
    part = "test" if unit_id.startswith("t-") else unit_id.split("-", 1)[0]
    if part in PARTS:
        for unit in list_units((part,), split_yaml, layout):
            if unit.unit_id == unit_id:
                return unit
    raise ValueError(f"неизвестная единица: {unit_id!r}")
