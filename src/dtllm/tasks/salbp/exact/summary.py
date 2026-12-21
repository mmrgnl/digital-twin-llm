"""Сводка точных эталонов B и сверка с литературой: derived/reference/B/exact_summary.csv.

    .venv/bin/python -m dtllm.tasks.salbp.exact.summary --set scholl1993
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import sys
from pathlib import Path

from dtllm.tasks.salbp.exact.run import EXACT_DIR
from dtllm.tasks.salbp.paths import REFERENCE_B_DIR
from dtllm.tasks.salbp.reference.compare import classify
from dtllm.tasks.salbp.reference.tables import OTTO_SETS, otto_reference, scholl_reference

FIELDS = ["set", "instance_id", "n_tasks", "cycle_time", "status", "n_stations", "lower_bound", "upper_bound",
          "lb_best", "heuristic_stations", "method", "runtime", "lit_lb", "lit_ub", "lit_proven", "comparison"]


def lit_for(set_name: str) -> dict:
    if set_name == "scholl1993":
        return scholl_reference()
    if set_name in OTTO_SETS:
        return otto_reference(set_name)
    return {}


def build_rows(set_name: str, root: Path = EXACT_DIR) -> list[dict]:
    lit = lit_for(set_name)
    rows = []
    for p in sorted((root / set_name).glob("*.json")):
        d = json.loads(p.read_text())
        row = lit.get(d["instance_id"])
        rows.append({
            "set": set_name, "instance_id": d["instance_id"], "n_tasks": d["n_tasks"], "cycle_time": d["cycle_time"],
            "status": d["status"], "n_stations": d["n_stations"], "lower_bound": d["lower_bound"],
            "upper_bound": d["upper_bound"], "lb_best": d["lb"].get("best"),
            "heuristic_stations": d["heuristic_stations"], "method": d["method"], "runtime": d["runtime"],
            "lit_lb": row.lb if row else "", "lit_ub": row.ub if row else "",
            "lit_proven": int(row.proven) if row else "",
            "comparison": classify(row, d["status"], d["lower_bound"], d["upper_bound"]),
        })
    rows.sort(key=lambda r: (r["n_tasks"], r["instance_id"]))
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--set", nargs="+", default=["scholl1993"])
    ap.add_argument("--exact-dir", type=Path, default=EXACT_DIR)
    ap.add_argument("--out", type=Path, default=REFERENCE_B_DIR / "exact_summary.csv")
    a = ap.parse_args(argv)
    rows = []
    for s in a.set:
        rows += build_rows(s, a.exact_dir)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} строк -> {a.out}")
    print("статусы:", dict(collections.Counter(r["status"] for r in rows)))
    print("сверка:", dict(collections.Counter(r["comparison"] for r in rows)))
    for r in rows:
        if r["comparison"] == "conflict":
            print("КОНФЛИКТ:", r["instance_id"], r["n_stations"], r["lower_bound"], r["lit_lb"], r["lit_ub"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
