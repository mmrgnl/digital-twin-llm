"""Парсер логов Gurobi из прогонов Moncayo и построение эталонов derived/reference/A/moncayo/.

Формат файла gurobi_instance_NN.csv (на деле полный лог Gurobi + таблица решения):
  строка 1: "Gurobi Optimizer version 9.5.1 build ...";
  далее лог MIP; строки "Best objective X, best bound Y, gap Z%";
  статус: "Optimal solution found" / "Solve interrupted" (остановка по таймеру обратного вызова);
  разделитель " ------" , "Time to run:, <сек> ,seconds",
  "The value of the objective using Gurobi is, <стоимость>", затем строки решения
  "<стадия> , SI , T , S" (T = время стадии, S = срок обслуживания).
Запуск: .venv/bin/python -m dtllm.tasks.gsm.reference.moncayo
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from dtllm.tasks.gsm.canon.load import load_chain
from dtllm.tasks.gsm.model.evaluate import evaluate
from dtllm.tasks.gsm.paths import DATA_A_DIR, DERIVED_DIR

GROUPS = ("1min", "4min", "10min", "35min")
REF_DIR = DERIVED_DIR / "reference" / "A" / "moncayo"
TOP_SOL_DIR = DATA_A_DIR / "sol_gurobi"


def group_dir(group: str) -> Path:
    return DATA_A_DIR / f"hint_start_{group}" / "sol_gurobi"


def log_path(group: str, chain_no: int) -> Path:
    return group_dir(group) / f"gurobi_instance_{chain_no:02d}.csv"


def parse_log(path: Path) -> dict:
    text = Path(path).read_text()
    lines = text.splitlines()
    m = re.search(r"Gurobi Optimizer version (\S+)", text)
    version = m.group(1) if m else None
    bests = re.findall(r"Best objective (\S+), best bound (\S+), gap (\S+)%", text)
    best_bound = gap = None
    if bests:
        _, b, g = bests[-1]
        best_bound, gap = float(b), float(g)
    if "Optimal solution found" in text:
        status = "OPTIMAL"
    elif "Solve interrupted" in text:
        status = "INTERRUPTED"
    elif "Time limit reached" in text:
        status = "TIME_LIMIT"
    else:
        status = "UNKNOWN"
    m = re.search(r"Time to run:,\s*(\S+)", text)
    runtime = float(m.group(1)) if m else None
    k = next((i for i, l in enumerate(lines) if l.startswith("The value of the objective using Gurobi is")), None)
    if k is None:
        raise ValueError(f"{path}: нет строки со стоимостью")
    log_cost = float(re.search(r"is,\s*(\S+)", lines[k]).group(1))
    S_raw: dict[str, float] = {}
    SI_raw: dict[str, float] = {}
    T_log: dict[str, float] = {}
    for l in lines[k + 1:]:
        p = [x.strip() for x in l.split(",")]
        if len(p) == 4:
            SI_raw[p[0]], T_log[p[0]], S_raw[p[0]] = float(p[1]), float(p[2]), float(p[3])
    dev = max([abs(v - round(v)) for v in list(S_raw.values()) + list(SI_raw.values())] or [0.0])
    return {
        "S": {i: int(round(v)) + 0 for i, v in S_raw.items()},
        "SI": {i: int(round(v)) + 0 for i, v in SI_raw.items()},
        "stage_time_in_log": T_log,
        "log_cost": log_cost,
        "best_bound": best_bound,
        "gap_pct": gap,
        "status": status,
        "gurobi_version": version,
        "runtime_s": runtime,
        "max_round_dev": dev,
    }


def build_snapshot(chain_no: int, group: str, path: Path | None = None) -> dict:
    path = path or log_path(group, chain_no)
    rec = parse_log(path)
    chain = load_chain(f"{chain_no:02d}")
    sol = {"S": rec["S"], "SI": rec["SI"]}
    # SI у источников в логе = 0, поэтому передаётся без изменений
    T_mismatch = max([abs(rec["stage_time_in_log"].get(s.id, float("nan")) - s.stage_time) for s in chain.stages] or [0.0])
    exact = {}
    for model in ("moncayo", "corrected"):
        r = evaluate(chain, sol, model)
        exact[model] = {"cost": r.cost, "feasible": r.feasible, "violations": r.violations}
    out = {
        "chain_id": f"{chain_no:02d}",
        "group": group,
        "source_file": str(path.relative_to(DATA_A_DIR)),
        "gurobi_version": rec["gurobi_version"],
        "status": rec["status"],
        "log_cost": rec["log_cost"],
        "best_bound": rec["best_bound"],
        "gap_pct": rec["gap_pct"],
        "runtime_s": rec["runtime_s"],
        "max_round_dev": rec["max_round_dev"],
        "stage_time_mismatch": T_mismatch,
        "S": rec["S"],
        "SI": rec["SI"],
        "exact": exact,
    }
    return out


def build_all(out_dir: Path | None = None) -> dict:
    """Пишет снимки; возвращает {'written': [...], 'missing': [...]}."""
    out_dir = out_dir or REF_DIR
    written, missing = [], []
    for group in GROUPS:
        for n in range(1, 39):
            p = log_path(group, n)
            if not p.exists():
                missing.append(f"{group}/chain_{n:02d}")
                continue
            snap = build_snapshot(n, group, p)
            d = out_dir / group
            d.mkdir(parents=True, exist_ok=True)
            (d / f"chain_{n:02d}.json").write_text(json.dumps(snap, ensure_ascii=False, indent=1) + "\n")
            written.append(f"{group}/chain_{n:02d}")
    return {"written": written, "missing": missing}


def load_snapshot(group: str, chain_no: int, out_dir: Path | None = None) -> dict:
    return json.loads(((out_dir or REF_DIR) / group / f"chain_{chain_no:02d}.json").read_text())


def main() -> int:
    res = build_all()
    print(f"записано снимков: {len(res['written'])}; отсутствуют: {len(res['missing'])}")
    for m in res["missing"]:
        print("  нет файла:", m)
    return 0


if __name__ == "__main__":
    sys.exit(main())
