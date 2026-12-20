"""Сводка точных эталонов: derived/reference/A/exact_summary.csv.

rel_gap_moncayo = (cost_M35_moncayo - best_moncayo) / cost_M35_moncayo   (H1)
improvement_corrected = (cost_M35_corrected - best_corrected) / cost_M35_corrected   (H2)
best_* = cost точного решения (лучшее найденное; при статусе не OPTIMAL это верхняя оценка оптимума).
"""

from __future__ import annotations

import csv
import json
import sys

from dtllm.tasks.gsm.canon.load import load_chain
from dtllm.tasks.gsm.model.evaluate import evaluate, trivial_solution
from dtllm.tasks.gsm.paths import DERIVED_DIR

REF = DERIVED_DIR / "reference" / "A"
H2_THRESHOLD = 0.005
TRIVIAL_RTOL = 1e-9
COLS = ["chain", "n_stages",
        "status_moncayo", "cost_moncayo", "bound_moncayo", "gap_moncayo",
        "status_corrected", "cost_corrected", "bound_corrected", "gap_corrected",
        "cost_M35_moncayo", "cost_M35_corrected", "rel_gap_moncayo", "improvement_corrected",
        "trivial_cost_moncayo", "trivial_cost_corrected", "trivial_optimal_moncayo",
        "trivial_optimal_corrected", "h1_moncayo_proven_optimal", "h2_selected"]


def _load(p):
    return json.loads(p.read_text()) if p.exists() else None


def build_rows() -> list[dict]:
    rows = []
    for n in range(1, 39):
        c = f"{n:02d}"
        chain = load_chain(c)
        ex = {m: _load(REF / "exact" / m / f"chain_{c}.json") for m in ("moncayo", "corrected")}
        m35 = _load(REF / "moncayo" / "35min" / f"chain_{c}.json")
        r = {"chain": c, "n_stages": len(chain.stages)}
        for m in ("moncayo", "corrected"):
            e = ex[m]
            r[f"status_{m}"] = e["status"] if e else "MISSING"
            r[f"cost_{m}"] = e["cost"] if e else None
            r[f"bound_{m}"] = e["best_bound"] if e else None
            r[f"gap_{m}"] = e["gap"] if e else None
            m35c = m35["exact"][m]["cost"] if m35 else None
            r[f"cost_M35_{m}"] = m35c
            tr = evaluate(chain, trivial_solution(chain), m)
            r[f"trivial_cost_{m}"] = tr.cost if tr.feasible else None
            r[f"trivial_optimal_{m}"] = bool(
                e and e["status"] == "OPTIMAL" and tr.feasible and tr.cost is not None
                and abs(tr.cost - e["cost"]) <= TRIVIAL_RTOL * e["cost"])
        for m, key in (("moncayo", "rel_gap_moncayo"), ("corrected", "improvement_corrected")):
            a, b = r[f"cost_M35_{m}"], r[f"cost_{m}"]
            r[key] = (a - b) / a if a and b is not None and a > 0 else None
        r["h1_moncayo_proven_optimal"] = bool(
            r["status_moncayo"] == "OPTIMAL" and r["rel_gap_moncayo"] is not None
            and abs(r["rel_gap_moncayo"]) <= 1e-6)
        r["h2_selected"] = bool(r["improvement_corrected"] is not None and r["improvement_corrected"] > H2_THRESHOLD)
        rows.append(r)
    return rows


def main() -> int:
    rows = build_rows()
    out = REF / "exact_summary.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    cnt = lambda pred: sum(1 for r in rows if pred(r))
    print(f"записано {out}")
    print("OPTIMAL moncayo:", cnt(lambda r: r["status_moncayo"] == "OPTIMAL"))
    print("OPTIMAL corrected:", cnt(lambda r: r["status_corrected"] == "OPTIMAL"))
    print("решение Moncayo 35min доказанно оптимально в модели moncayo:", cnt(lambda r: r["h1_moncayo_proven_optimal"]))
    print("rel_gap_moncayo > 1e-6 при OPTIMAL:",
          [r["chain"] for r in rows if r["status_moncayo"] == "OPTIMAL" and not r["h1_moncayo_proven_optimal"]])
    print("H2 (improvement_corrected > 0.5%):", cnt(lambda r: r["h2_selected"]),
          [r["chain"] for r in rows if r["h2_selected"]])
    print("тривиально оптимальны moncayo:", [r["chain"] for r in rows if r["trivial_optimal_moncayo"]])
    print("тривиально оптимальны corrected:", [r["chain"] for r in rows if r["trivial_optimal_corrected"]])
    return 0


if __name__ == "__main__":
    sys.exit(main())
