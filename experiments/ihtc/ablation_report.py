"""Абляция запрета ранней сдачи: парное сравнение ban и free по 20 задачам (docs/preregistration_C_ablation.md).

.venv/bin/python experiments/ihtc/ablation_report.py ablation_ban_2026-12-29 ablation_free_2026-12-29
"""
import collections
import json
import statistics as st
import sys

from dtllm.core.paths import DERIVED_DIR
from dtllm.tasks.gsm.analysis import cluster_bootstrap_ci, signflip_pvalue
from dtllm.tasks.ihtc.units import load_unit


def rows(run_id):
    return [json.loads(x) for x in open(DERIVED_DIR / "experiments/ihtc" / run_id / "records.jsonl")]


def main(ban, free):
    data = {"ban": rows(ban), "free": rows(free)}
    units = {u: load_unit(u) for u in {r["unit"] for rs in data.values() for r in rs}}
    gap = lambda u, c: min(max((c - units[u].optimum) / units[u].optimum, 0.0), 1.0)
    for name, as_start in (("основной", False), ("недействительные = старт", True)):
        means = {}
        for arm, rs in data.items():
            acc = collections.defaultdict(list)
            for r in rs:
                if r["valid"]:
                    acc[r["unit"]].append(gap(r["unit"], r["cost"]))
                elif as_start:
                    acc[r["unit"]].append(gap(r["unit"], units[r["unit"]].start_cost))
            means[arm] = {u: st.mean(v) for u, v in acc.items()}
            g = list(means[arm].values())
            ok = [r for r in rs if r["valid"]]
            hard = [v for u, v in means[arm].items() if units[u].hard]
            print(name, arm, "эпизодов", len(rs), "действ.", len(ok), "разрыв", round(100 * st.mean(g), 2),
                  [round(100 * x, 2) for x in cluster_bootstrap_ci(g)], "трудные", round(100 * st.mean(hard), 2),
                  "оптимум", round(100 * st.mean(gap(r["unit"], r["cost"]) < 1e-9 for r in ok), 1),
                  "<=5%", round(100 * st.mean(gap(r["unit"], r["cost"]) <= 0.05 for r in ok), 1),
                  "оценок ср./мед.", round(st.mean(30 - r["unused_evaluations"] for r in ok), 1),
                  st.median(30 - r["unused_evaluations"] for r in ok))
        d = [means["free"][u] - means["ban"][u] for u in means["ban"] if u in means["free"]]
        print(name, "разность free - ban, п. п.:", round(100 * st.mean(d), 2),
              [round(100 * x, 2) for x in cluster_bootstrap_ci(d)], "p =", signflip_pvalue(d),
              "лучше/равно/хуже:", sum(x > 1e-9 for x in d), sum(abs(x) <= 1e-9 for x in d), sum(x < -1e-9 for x in d))


main(*sys.argv[1:])
