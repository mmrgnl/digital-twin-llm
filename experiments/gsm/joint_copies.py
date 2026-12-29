"""Доказанные оптимумы тестовых копий (A-v1, A-v2) методом exact/joint и пересчёт разрывов агентов.

Дополнительный расчёт после тестов: выводы по гипотезам не меняет. Снимки пишутся в закрытую папку,
<closed>/reference/exact_joint/<model>/; печатаются только агрегаты.
.venv/bin/python experiments/gsm/joint_copies.py solve | report
"""
import collections
import json
import statistics as st
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from dtllm.core.paths import DERIVED_DIR
from dtllm.tasks.gsm.analysis import cluster_bootstrap_ci
from dtllm.tasks.gsm.canon.load import load_chain_file
from dtllm.tasks.gsm.exact.joint import solve_joint_lp, solve_tree_dp

ROOT = Path.home() / "digital_twin_closed/A"
WAVES = {"A-v1": (ROOT, "test_A_v1"), "A-v2": (ROOT / "v2", "test_A_v2")}
MODELS = ("moncayo", "corrected")


def solve_one(job):
    canon, model, out = job
    if not out.exists():
        chain = load_chain_file(canon)
        method, res = "tree_dp", solve_tree_dp(chain, model)
        if res.status == "NOT_ATTEMPTED":
            method, res = "joint_lp", solve_joint_lp(chain, model, time_limit=900)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res.to_dict() | {"chain_id": canon.stem, "n_stages": len(chain.stages),
                                                   "method": method}, ensure_ascii=False, indent=1))


def solve():
    jobs = [(c, m, w / "reference/exact_joint" / m / f"{c.stem}.json") for w, _ in WAVES.values()
            for c in sorted((w / "canon").glob("*.yaml")) for m in MODELS]
    with ProcessPoolExecutor(3) as ex:
        list(ex.map(solve_one, jobs))


def report():
    read = lambda p: json.loads(p.read_text())
    for wave, (root, run) in WAVES.items():
        best = {}
        for m in MODELS:
            new = {p.stem: read(p) for p in (root / "reference/exact_joint" / m).glob("*.json")}
            old = {k: read(root / "reference" / m / f"{k}.json") for k in new}
            gain = [1 - new[k]["cost"] / old[k]["cost"] for k in new if new[k]["status"] == "OPTIMAL"]
            print(wave, m, "копий", len(new), "доказано раньше", sum(o["status"] == "OPTIMAL" for o in old.values()),
                  "теперь", sum(n["status"] == "OPTIMAL" for n in new.values()),
                  "| дешевле прежнего эталона:", sum(g > 1e-6 for g in gain), "макс %", round(100 * max(gain), 3),
                  "дороже:", sum(g < -1e-6 for g in gain),
                  "| не доказано:", [(n["method"], n["n_stages"], n["status"], n.get("reason")) for n in new.values()
                                     if n["status"] != "OPTIMAL"],
                  "| время мед/макс", round(st.median(n["runtime"] for n in new.values()), 1),
                  round(max(n["runtime"] for n in new.values()), 1))
            for k, n in new.items():
                if n["status"] == "OPTIMAL":
                    best[k, m] = n["cost"]
            for p in (DERIVED_DIR / "reference/A/exact_joint" / m).glob("chain_*.json"):
                best[p.stem[6:], m] = read(p)["cost"]
        for m in MODELS:
            acc = collections.defaultdict(lambda: collections.defaultdict(list))
            skipped = collections.Counter()
            for name in ("records.jsonl", "baseline_records.jsonl"):
                for line in open(root / "runs" / run / name):
                    r = json.loads(line)
                    if r["eval_model"] != m or r.get("valid") is False or r["cost"] is None:
                        continue
                    b = best.get((r["unit"], m))
                    if b is None:
                        skipped[r["method"]] += 1
                        continue
                    acc[r["method"]][r["cluster"]].append(r["cost"] / b - 1)
            for method, cl in sorted(acc.items()):
                v = [st.mean(x) for x in cl.values()]
                alls = [x for c in cl.values() for x in c]
                print(f"  {wave} {m:9s} {method:32s} кластеров {len(v)} зап. {len(alls)} без эталона {skipped[method]} "
                      f"разрыв ср. {100 * st.mean(v):.1f} {[round(100 * x, 1) for x in cluster_bootstrap_ci(v)]} "
                      f"мед. {100 * st.median(alls):.1f} точный оптимум {100 * st.mean(st.mean(y <= 1e-4 for y in c) for c in cl.values()):.1f}%")


{"solve": solve, "report": report}[sys.argv[1]]()
