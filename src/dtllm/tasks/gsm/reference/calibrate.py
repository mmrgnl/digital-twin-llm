"""Калибровка оценщика по решениям Moncayo: derived/reference/A/calibration.csv и сводка.

Запуск: .venv/bin/python -m dtllm.tasks.gsm.reference.calibrate
Относительная разница rel_diff = (exact_moncayo - log_cost) / log_cost
(положительная: лог занижает точную стоимость).
"""

from __future__ import annotations

import csv
import filecmp
import json
import sys

from dtllm.tasks.gsm.canon.load import load_chain
from dtllm.tasks.gsm.model.evaluate import evaluate, trivial_solution
from dtllm.tasks.gsm.paths import DERIVED_DIR
from dtllm.tasks.gsm.reference import moncayo as mc

CAL_DIR = DERIVED_DIR / "reference" / "A"
FIELDS = ["chain", "group", "status", "log_cost", "exact_moncayo", "rel_diff", "feasible_moncayo",
          "feasible_corrected", "exact_corrected", "n_violations_moncayo", "gap_pct", "max_round_dev"]


def calibrate() -> dict:
    mc.build_all()
    rows = []
    for g in mc.GROUPS:
        for n in range(1, 39):
            s = mc.load_snapshot(g, n)
            em, ec = s["exact"]["moncayo"], s["exact"]["corrected"]
            rows.append({
                "chain": s["chain_id"], "group": g, "status": s["status"], "log_cost": s["log_cost"],
                "exact_moncayo": em["cost"],
                "rel_diff": (em["cost"] - s["log_cost"]) / s["log_cost"] if em["cost"] is not None else None,
                "feasible_moncayo": em["feasible"], "feasible_corrected": ec["feasible"],
                "exact_corrected": ec["cost"], "n_violations_moncayo": len(em["violations"]),
                "gap_pct": s["gap_pct"], "max_round_dev": s["max_round_dev"],
            })
    CAL_DIR.mkdir(parents=True, exist_ok=True)
    with open(CAL_DIR / "calibration.csv", "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)

    summary: dict = {}
    summary["n_rows"] = len(rows)
    summary["infeasible_moncayo"] = [(r["chain"], r["group"]) for r in rows if not r["feasible_moncayo"]]
    summary["infeasible_corrected"] = [(r["chain"], r["group"]) for r in rows if not r["feasible_corrected"]]
    summary["rel_diff_negative"] = [(r["chain"], r["group"], r["rel_diff"]) for r in rows
                                    if r["rel_diff"] is not None and r["rel_diff"] < -1e-9]
    by_group = {}
    for g in mc.GROUPS:
        rs = [r for r in rows if r["group"] == g and r["rel_diff"] is not None]
        mx = max(rs, key=lambda r: r["rel_diff"])
        by_group[g] = {"max_rel_diff": mx["rel_diff"], "chain": mx["chain"]}
    summary["max_rel_diff_by_group"] = by_group
    mx = max((r for r in rows if r["rel_diff"] is not None), key=lambda r: r["rel_diff"])
    summary["max_rel_diff"] = {"value": mx["rel_diff"], "chain": mx["chain"], "group": mx["group"]}
    summary["rel_diff_le_3e-5_share_10min"] = sum(1 for r in rows if r["group"] == "10min" and abs(r["rel_diff"] or 0) <= 3e-5)
    # 10min == sol_gurobi верхнего уровня
    same = [filecmp.cmp(mc.log_path("10min", n), mc.TOP_SOL_DIR / f"gurobi_instance_{n:02d}.csv", shallow=False)
            for n in range(1, 39)]
    summary["10min_equals_top_sol_gurobi"] = {"identical": sum(same), "total": len(same)}
    # 35min против 10min по точной стоимости (модель moncayo)
    cost = {(r["chain"], r["group"]): r["exact_moncayo"] for r in rows}
    better, worse = [], []
    for n in range(1, 39):
        c = f"{n:02d}"
        a, b = cost[(c, "10min")], cost[(c, "35min")]
        if b < a * (1 - 1e-9):
            better.append((c, (a - b) / a))
        elif b > a * (1 + 1e-9):
            worse.append((c, (b - a) / a))
    summary["35min_better_than_10min"] = better
    summary["35min_worse_than_10min"] = worse
    # тривиальное решение
    nviol, names = 0, []
    for n in range(1, 39):
        ch = load_chain(f"{n:02d}")
        r = evaluate(ch, trivial_solution(ch), "moncayo")
        kinds = {v["constraint"] for v in r.violations}
        if "hidden_bound" in kinds:
            nviol += 1
            names.append(f"{n:02d}")
        rc = evaluate(ch, trivial_solution(ch), "corrected")
        if not rc.feasible:
            summary.setdefault("trivial_infeasible_corrected", []).append(f"{n:02d}")
        if kinds - {"hidden_bound"}:
            summary.setdefault("trivial_other_violations_moncayo", []).append(f"{n:02d}")
    summary["trivial_hidden_bound_count"] = nviol
    summary["trivial_hidden_bound_chains"] = names
    (CAL_DIR / "calibration_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n")
    return summary


def main() -> int:
    s = calibrate()
    print(open(CAL_DIR / "calibration.csv").read())
    print(json.dumps(s, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
