"""Перекрёстная проверка наших решений против пакета коллеги.

Сравнивает data/reference_originals и data/reference_copies с
data/package/tables/solutions_index.csv (модель corrected):
- если в пакете OPTIMAL, наша стоимость обязана совпасть точно (относительно 1e-6)
  — расхождение = ошибка (код 1);
- если в пакете TIME_LIMIT, а у нас OPTIMAL — улучшение, фиксируем;
- отсутствующие у нас решения — предупреждение (очередь ещё идёт).

Запуск: .venv\\Scripts\\python.exe -m course.gnn.code.crosscheck
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

from .gsm_data import DATA_DIR

RTOL = 1e-6


def main() -> int:
    index_path = DATA_DIR / "package" / "tables" / "solutions_index.csv"
    rows = []
    with index_path.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["model"] == "corrected":
                rows.append(r)

    n_match = n_improved = n_missing = n_both_tl = 0
    mismatches: list[str] = []
    for r in rows:
        iid = f"chain_{r['parent_chain']}" if r["kind"] == "original" else r["copy_id"]
        our_dir = DATA_DIR / ("reference_originals" if r["kind"] == "original" else "reference_copies")
        our_path = our_dir / f"{iid}.json"
        pkg_status = r["status"]
        pkg_cost = float(r["cost"]) if r["cost"] else None
        if not our_path.exists():
            n_missing += 1
            print(f"  нет нашего решения: {iid} (в пакете {pkg_status})")
            continue
        our = json.loads(our_path.read_text(encoding="utf-8"))
        our_status, our_cost = our["status"], our["cost"]
        if pkg_status == "OPTIMAL":
            if our_status != "OPTIMAL":
                mismatches.append(f"{iid}: в пакете OPTIMAL cost={pkg_cost}, у нас {our_status}")
            elif pkg_cost is not None and abs(our_cost - pkg_cost) > RTOL * max(abs(pkg_cost), 1e-12):
                mismatches.append(f"{iid}: стоимость пакета {pkg_cost} != нашей {our_cost}")
            else:
                n_match += 1
        else:  # в пакете TIME_LIMIT
            if our_status == "OPTIMAL":
                n_improved += 1
                print(f"  улучшение: {iid} TIME_LIMIT(gap={r['gap']}) -> OPTIMAL cost={our_cost:.2f}")
            else:
                n_both_tl += 1

    print(f"\nсовпало OPTIMAL: {n_match}; дорешано до OPTIMAL: {n_improved}; "
          f"оба TIME_LIMIT: {n_both_tl}; нет наших: {n_missing}")
    if mismatches:
        print("РАСХОЖДЕНИЯ (критично):")
        for m in mismatches:
            print(f"  {m}")
        return 1
    print("расхождений нет")
    return 0


if __name__ == "__main__":
    sys.exit(main())
