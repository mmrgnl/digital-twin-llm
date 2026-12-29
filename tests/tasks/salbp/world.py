"""Маленький «мир» B во временной папке: оригиналы, копии, эталоны, закрытая папка, манифест, публичный split.

Не зависит от derived/ и закрытой папки пользователя: оригиналы берутся из `canon/B` (маленькие экземпляры),
копии и эталоны считаются здесь же (CP-SAT, секунды). Части: tune (два оригинала), test (один оригинал Scholl
и один Otto); у test эталоны оригиналов лежат в `closed/originals_ref` (как после `split seal`).
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

from dtllm.tasks.salbp.canon.load import load_instance
from dtllm.tasks.salbp.exact.cpsat import solve
from dtllm.tasks.salbp.exact.heuristic import best_heuristic
from dtllm.tasks.salbp.model.evaluate import evaluate
from dtllm.tasks.salbp.model.graph import order_strength
from dtllm.tasks.salbp.runs.units import RunContext
from dtllm.tasks.salbp.split import pipeline
from dtllm.tasks.salbp.split.assign import Assignment, graph_of, size_band
from dtllm.tasks.salbp.split.layout import Layout, original_canon_path, write_json

TUNE = (("scholl1993", "jackson_c10"), ("otto2013_n20", "n20_1"))
TEST = (("scholl1993", "mitchell_c14"), ("otto2013_n20", "n20_2"))


@dataclass
class World:
    ctx: RunContext
    units: list[dict]
    assignment: Assignment
    split_yaml: Path


def _unit(set_name: str, uid: str) -> dict:
    inst = load_instance(original_canon_path(set_name, uid))
    res = solve(inst, time_limit=20)
    assert res.status == "OPTIMAL"
    heur = evaluate(inst, best_heuristic(inst)[0]).n_stations
    return {"unit_id": uid, "set": set_name, "graph": graph_of(set_name, uid), "n_tasks": inst.n,
            "cycle_time": inst.cycle_time, "m_star": res.n_stations, "hard": heur > res.n_stations,
            "order_strength": round(order_strength(inst), 3), "band": size_band(inst.n), "_res": res, "_heur": heur}


def build_world(root: Path) -> World:
    layout = Layout(root / "derived" / "canon" / "B_perturbed", root / "derived" / "reference" / "B" / "exact_perturbed",
                    root / "closed", root / "derived" / "reference" / "B")
    units, summary_pub, summary_closed = [], [], []
    for part, group in (("tune", TUNE), ("test", TEST)):
        for set_name, uid in group:
            u = _unit(set_name, uid)
            res = u.pop("_res")
            heur = u.pop("_heur")
            ref = res.to_dict() | {"instance_id": uid}
            base = layout.originals_ref if part == "tune" else layout.closed_originals
            write_json(base / "exact" / set_name / f"{uid}.json", ref)
            row = {"set": set_name, "instance_id": uid, "n_tasks": u["n_tasks"], "cycle_time": u["cycle_time"],
                   "n_stations": u["m_star"], "heuristic_stations": heur, "status": "OPTIMAL", "comparison": "equal",
                   "runtime": 0.0}
            (summary_pub if part == "tune" else summary_closed).append(row)
            units.append(u)
    for path, rows in ((layout.originals_ref / "exact_summary.csv", summary_pub),
                       (layout.closed_summary_path, summary_closed)):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    assignment = Assignment(parts={"tune": sorted({u["graph"] for u in units if u["unit_id"] in {i for _, i in TUNE}}),
                                   "validation": [],
                                   "test": sorted({u["graph"] for u in units if u["unit_id"] in {i for _, i in TEST}})},
                            seed=1, draws={})
    assert pipeline.run_copies(layout, units, assignment, workers=1, time_limit=20, max_attempts=3) == 0
    pipeline.build_summaries(layout, units, assignment)
    split_yaml = root / "split_B.yaml"
    pipeline.finalize(layout, units, assignment, split_yaml=split_yaml)
    return World(RunContext(layout, root / "derived", split_yaml), units, assignment, split_yaml)


def optimum_assignment(unit) -> dict[str, int]:
    return {str(k): v for k, v in unit.reference_assignment().items()}


def journal(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
