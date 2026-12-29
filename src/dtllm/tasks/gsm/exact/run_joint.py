"""CLI: доказанные оптимумы без ветвления, derived/reference/A/exact_joint/<model>/chain_NN.json и summary.csv.

Сначала динамика по дереву, если структура цепи подходит, иначе LP. Снимки exact/ (MILP) не меняются.
Пример: .venv/bin/python -m dtllm.tasks.gsm.exact.run_joint --workers 3
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import sys
from concurrent.futures import ProcessPoolExecutor

from dtllm.tasks.gsm.canon.load import load_chain
from dtllm.tasks.gsm.exact.joint import solve_joint_lp, solve_tree_dp
from dtllm.tasks.gsm.exact.run import EXACT_DIR, MONCAYO_WS_DIR, parse_chains
from dtllm.tasks.gsm.model.evaluate import evaluate

JOINT_DIR = EXACT_DIR.parent / "exact_joint"


def run_one(job) -> dict:
    chain_id, model, time_limit = job
    path = JOINT_DIR / model / f"chain_{chain_id}.json"
    if path.exists():
        return json.loads(path.read_text())
    chain = load_chain(chain_id)
    method, res = "tree_dp", solve_tree_dp(chain, model)
    if res.status == "NOT_ATTEMPTED":
        method, res = "joint_lp", solve_joint_lp(chain, model, time_limit=time_limit)
    d = res.to_dict() | {"chain_id": chain_id, "n_stages": len(chain.stages), "method": method,
                         "snapshot_date": datetime.date.today().isoformat()}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(d, ensure_ascii=False, indent=1) + "\n")
    print(f"{chain_id} {model:9s} {method:8s} {d['status']} {d['cost']} {d['runtime']:.1f} с", flush=True)
    return d


def summary(rows: list[dict]) -> list[dict]:
    """Сверка с MILP-снимком и с опубликованным решением Moncayo (35 минут), стоимость по нашему оценщику."""
    out = []
    for d in sorted(rows, key=lambda r: (r["model"], r["chain_id"])):
        name = f"chain_{d['chain_id']}.json"
        milp = json.loads((EXACT_DIR / d["model"] / name).read_text())
        pub = json.loads((MONCAYO_WS_DIR / name).read_text())
        pub_cost = evaluate(load_chain(d["chain_id"]), {"S": pub["S"], "SI": pub["SI"]}, d["model"]).cost
        cost = d["cost"]
        out.append({"chain": d["chain_id"], "model": d["model"], "n_stages": d["n_stages"], "method": d["method"],
                    "status": d["status"], "cost": cost, "runtime": round(d["runtime"], 2),
                    "status_milp": milp["status"], "cost_milp": milp["cost"], "cost_moncayo_35min": pub_cost,
                    "gain_vs_milp": None if cost is None else 1 - cost / milp["cost"],
                    "gain_vs_moncayo": None if cost is None else 1 - cost / pub_cost})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["moncayo", "corrected", "both"], default="both")
    ap.add_argument("--chains", nargs="+", default=["all"])
    ap.add_argument("--time-limit", type=float, default=900.0)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args(argv)
    models = ["moncayo", "corrected"] if a.model == "both" else [a.model]
    jobs = [(c, m, a.time_limit) for c in parse_chains(a.chains) for m in models]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        rows = summary(list(ex.map(run_one, jobs)))
    with open(JOINT_DIR / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"доказано {sum(r['status'] == 'OPTIMAL' for r in rows)} из {len(rows)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
