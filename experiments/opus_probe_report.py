"""Проба Opus 5.6 на открытой validation, семейства A и B (docs/preregistration_opus_probe.md). Больница: ihtc/ablation_report.py.

.venv/bin/python experiments/opus_probe_report.py A probe_opus_A_2026-12-30
.venv/bin/python experiments/opus_probe_report.py B probe_opus_B_2026-12-30
"""
import collections
import json
import statistics as st
import sys

from dtllm.core.paths import DERIVED_DIR
from dtllm.tasks.gsm.analysis import cluster_bootstrap_ci, signflip_pvalue

REF = DERIVED_DIR / "reference/A"


def optimum_a(unit):
    name = f"exact_joint_perturbed/moncayo/{unit}" if unit.startswith("cp") else f"exact_joint/moncayo/chain_{unit}"
    ref = json.loads((REF / f"{name}.json").read_text())
    assert ref["status"] == "OPTIMAL", unit
    return ref["cost"]


def main(family, run_id):
    run = DERIVED_DIR / "experiments" / {"A": "gsm", "B": "salbp"}[family] / run_id
    load = lambda n: [json.loads(x) for x in open(run / n)]
    agents, base = load("records.jsonl"), load("baseline_records.jsonl")
    opt = {u: optimum_a(u) for u in {r["unit"] for r in agents}} if family == "A" else {}

    def value(r):
        """A: разрыв, усечённый на 1 (нет решения = 1); B: 1, если число станций равно оптимуму."""
        if family == "B":
            return float(r["s_h1_success"])
        return 1.0 if r["cost"] is None else min(max(r["cost"] / opt[r["unit"]] - 1, 0.0), 1.0)

    def table(as_failure):
        acc = collections.defaultdict(lambda: collections.defaultdict(list))
        for r in agents + base:
            if r.get("valid", True):
                acc[r["method"]][r["cluster"]].append(value(r))
            elif as_failure:
                acc[r["method"]][r["cluster"]].append(1.0 if family == "A" else 0.0)
        return acc

    for title, flag in (("основной", False), ("недействительные = неудача", True)):
        acc = table(flag)
        print("##", title)
        for m, cl in sorted(acc.items()):
            v = [st.mean(x) for x in cl.values()]
            flat = [x for c in cl.values() for x in c]
            print(f"{m:22s} кластеров {len(v)} записей {len(flat)} среднее {100 * st.mean(v):.1f} "
                  f"{[round(100 * x, 1) for x in cluster_bootstrap_ci(v)]} медиана {100 * st.median(flat):.1f}"
                  + (f" оптимум {sum(x <= 1e-4 for x in flat)}/{len(flat)}" if family == "A" else ""))
        o, s = acc["agent_V3_opus"], acc["agent_V3_sonnet"]
        sign = -1 if family == "A" else 1
        d = {c: sign * (st.mean(o[c]) - st.mean(s[c])) for c in o if c in s}
        print("преимущество Opus, п. п.:", round(100 * st.mean(d.values()), 1),
              [round(100 * x, 1) for x in cluster_bootstrap_ci(list(d.values()))], "p =",
              signflip_pvalue(list(d.values())), {c: round(100 * x, 1) for c, x in d.items()})
    for m in ("agent_V3_opus", "agent_V3_sonnet"):
        rs = [r for r in agents if r["method"] == m]
        print(m, "эпизодов", len(rs), "действительных", sum(r["valid"] for r in rs),
              "оценок в среднем", round(st.mean(r["evaluations_used"] for r in rs), 1),
              "без вызовов", sum(r["calls"] == 0 for r in rs))


main(*sys.argv[1:])
