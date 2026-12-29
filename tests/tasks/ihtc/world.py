"""Искусственный мир единиц C во временной папке: маленькие задачи генератора с настоящим оптимумом CP-SAT,
открытая часть tune, часть test только в «закрытой» папке, split.yaml и манифест. Не зависит от derived/ и
закрытой папки пользователя."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import yaml

from dtllm.tasks.ihtc.canon.convert import dump_canon, from_canon, to_canon
from dtllm.tasks.ihtc.exact.cpsat import solve
from dtllm.tasks.ihtc.model.instance import Instance
from dtllm.tasks.ihtc.model.nursing import evaluate_plan
from dtllm.tasks.ihtc.model.solution import Solution
from dtllm.tasks.ihtc.model.start import start_plan
from dtllm.tasks.ihtc.runs.units import RunContext
from dtllm.tasks.ihtc.split import select
from dtllm.tasks.ihtc.split.layout import Layout, sha256_file, write_json, write_text

CELL = (5, 7, 2)
TUNE_SEEDS = (1, 7, 4)     # у задач 1 и 7 старт хуже оптимума, у 4 старт оптимален
TEST_SEEDS = (11, 10, 2)


@dataclass
class World:
    ctx: RunContext


def build_world(root: Path) -> World:
    layout = Layout(root / "canon", root / "ref", root / "closed")
    public, listed = {}, {}
    for part, seeds in (("tune", TUNE_SEEDS), ("test", TEST_SEEDS)):
        for seed in seeds:
            uid = f"tune-p05d07r2-{seed}" if part == "tune" else f"t-{seed * 2654435761 % 16**10:010x}"
            canon = to_canon(select.generate_data(seed, CELL), uid)
            instance = Instance(from_canon(canon))
            start = start_plan(instance)
            start_cost = evaluate_plan(instance, start).evaluation.total_cost
            exact = solve(instance, time_limit=30, workers=2)
            assert exact.status == "OPTIMAL"
            path = layout.canon_path(part, uid)
            write_text(path, dump_canon(canon))
            ref = {"value": exact.value, "start_value": start_cost, "hard": seed in (1, 11),
                   "cell": dict(zip(("patients", "days", "rooms"), CELL)),
                   "start_patients": Solution(start).to_json(instance)["patients"],
                   "optimal_patients": Solution(exact.solution.patients).to_json(instance)["patients"]}
            write_json(layout.ref_path(part, uid), ref)
            if part == "tune":
                public[uid] = {"part": part, "sha256": sha256_file(path)}
            else:
                listed[uid] = {"canon_sha256": sha256_file(path)}
    write_json(layout.manifest_path, {"units": listed})
    split_yaml = root / "split_C.yaml"
    write_text(split_yaml, yaml.safe_dump({"units": public, "manifest_sha256": sha256_file(layout.manifest_path)}))
    return World(RunContext(layout, root / "derived", split_yaml))


def reference(unit) -> dict:
    return json.loads(unit.reference_path.read_text(encoding="utf-8"))


def changes_to(unit) -> list[dict]:
    """Изменения, задающие оптимальный план целиком (непринятые пациенты через skip)."""
    out = []
    for p in reference(unit)["optimal_patients"]:
        if p["admission_day"] == "none":
            out.append({"patient": p["id"], "skip": True})
        else:
            out.append({"patient": p["id"], "day": p["admission_day"], "room": p["room"],
                        "theater": p["operating_theater"]})
    return out
