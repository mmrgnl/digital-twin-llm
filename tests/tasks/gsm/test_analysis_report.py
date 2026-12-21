"""Итоговый анализ (`analysis_report`) на синтетических данных: кластерные H1-H3, Холм, чувствительность, H4, H5,
«на память», L1-L4. Реальные результаты test здесь не используются."""

import json

from dtllm.tasks.gsm.analysis import UnitReference
from dtllm.tasks.gsm.analysis_report import UnitInfo, analyze_run, render_markdown, to_records

# 8 кластеров: у каждого оригинал и две копии; цепи 5-8 с h2_selected; у кластеров 7-8 эталон TIME_LIMIT
CLUSTERS = [f"{i:02d}" for i in range(1, 9)]


def build_infos() -> dict[str, UnitInfo]:
    infos = {}
    for i, c in enumerate(CLUSTERS):
        h2 = i >= 4
        for u, kind in ((c, "original"), (f"cp{c}a", "copy"), (f"cp{c}b", "copy")):
            ref = UnitReference(u, c, 100.0, 120.0 if h2 else 100.0, 100.0 if h2 else 100.0, h2)
            infos[u] = UnitInfo(ref, kind, 10 * (i + 1), "OPTIMAL", "TIME_LIMIT" if i >= 6 else "OPTIMAL",
                                {"S": {"a": 1.0, "b": 2.0}, "SI": {"b": 3.0}})
    return infos


def row(method, unit, model, cost, *, cluster=None, repeat=0, **kw):
    return {"cluster": cluster or unit.removeprefix("cp")[:2], "unit": unit, "method": method, "repeat": repeat,
            "eval_model": model, "cost": cost, "finished": True, "parse_errors": 0, "valid": True,
            "evaluations_used": 3, **kw}


def make_rows(infos, agent_ok: float, h2_ok: float, label: str, *, sol=None):
    """Агент всегда решает H1 в кластерах 1..int(8*agent_ok); H2 в кластерах 5.. по доле h2_ok."""
    rows = []
    n1 = round(8 * agent_ok)
    n2 = round(4 * h2_ok)
    for u, i in infos.items():
        c = i.ref.cluster
        idx = int(c) - 1
        rows.append(row(label, u, "moncayo", 100.0 if idx < n1 else 150.0, cluster=c, solution=sol))
        if i.ref.h2_selected:
            rows.append(row(label, u, "corrected", 110.0 if idx - 4 < n2 else 125.0, cluster=c))
    return rows


def test_confirmatory_cluster_metrics_holm_and_sensitivity():
    infos = build_infos()
    agent = make_rows(infos, 1.0, 1.0, "agent_V3_sonnet") + make_rows(infos, 0.5, 0.0, "agent_V3_haiku")
    base = make_rows(infos, 0.0, 0.0, "coordinate_descent")
    res = analyze_run(agent, base, infos)
    s = res["confirmatory"]["agent_V3_sonnet"]
    assert s["H1"]["estimate"] == 1.0 and s["H1"]["n_clusters"] == 8
    assert s["H2"]["estimate"] == 1.0 and s["H2"]["n_clusters"] == 4
    assert abs(s["H1"]["pvalue"] - 2 ** -8) < 1e-12                    # все 8 кластеров выше p0: точный перебор знаков
    assert abs(s["H2"]["pvalue"] - 2 ** -4) < 1e-12 and s["H2"]["p_min"] == 2 ** -4
    assert s["reject_holm3"]["H1"] is True and s["reject_holm3"]["H2"] is False   # 1/16 > 0,025: H2 не отвергнута
    assert s["H3"]["reproduction"]["estimate"] == 1.0
    assert s["H3"]["pvalue"] == max(s["H3"]["reproduction"]["pvalue"], s["H3"]["improvement"]["pvalue"])
    h = res["confirmatory"]["agent_V3_haiku"]
    assert h["H1"]["estimate"] == 0.5 and h["H1"]["pvalue"] > 0.025
    assert h["H2"]["estimate"] == 0.0
    # чувствительность: H2 только кластеры с corrected OPTIMAL (5, 6): вдвое меньше кластеров
    assert res["sensitivity_optimal_only"]["agent_V3_sonnet"]["H2"]["n_clusters"] == 2
    assert res["sensitivity_optimal_only"]["agent_V3_sonnet"]["H1"]["n_clusters"] == 8
    # Холм по всем: два агента × три гипотезы
    assert set(res["holm_global"]["agent_V3_sonnet"]) == {"H1", "H2", "H3"}
    assert res["inputs"]["optimal_units_corrected"] == 18 and res["inputs"]["h2_selected_units"] == 12


def test_cluster_not_episode_unit_of_analysis():
    """Один кластер с шестью эпизодами не перевешивает остальные: кластерная доля, а не доля эпизодов."""
    infos = build_infos()
    rows = []
    for u, i in infos.items():
        ok = i.ref.cluster == "01"            # только кластер 01 успешен (3 единицы из 24 в moncayo)
        rows.append(row("agent_V3_sonnet", u, "moncayo", 100.0 if ok else 150.0, cluster=i.ref.cluster))
    res = analyze_run(rows, [], infos)
    assert res["confirmatory"]["agent_V3_sonnet"]["H1"]["estimate"] == 1 / 8
    assert "warning" in res            # нет записей компаратора


def test_h4_h5_memory_and_l_blocks():
    infos = build_infos()
    sol_hit = {"S": {"a": 1.0, "b": 2.0}, "SI": {"b": 9.0}}     # 2 из 3 рычагов совпали
    agent = (make_rows(infos, 1.0, 1.0, "agent_V3_sonnet", sol=sol_hit) + make_rows(infos, 0.5, 0.0, "agent_V3_haiku")
             + [r for r in make_rows(infos, 0.25, 0.0, "agent_V2_sonnet") if not r["unit"].startswith("cp")])
    # у копий агент хуже на 2 кластера (подозрение на память); у простого метода оригиналы и копии равны
    for r in agent:
        if r["method"] == "agent_V3_sonnet" and r["unit"].startswith("cp") and r["cluster"] in ("01", "02"):
            r["cost"] = 150.0 if r["eval_model"] == "moncayo" else r["cost"]
    base = make_rows(infos, 0.5, 0.0, "coordinate_descent")
    res = analyze_run(agent, base, infos)
    h4 = res["H4"][0]
    assert h4["variant"] == "agent_V2_sonnet" and h4["A1"]["base"]["estimate"] == 1.0 and h4["A1"]["variant"]["estimate"] == 0.25
    assert abs(h4["A1"]["diff"]["estimate"] - (-0.75)) < 1e-12
    h5 = res["H5"]
    assert abs(h5["diff"]["A1"]["estimate"] - (0.5 - (6 + 2 / 3) / 8)) < 1e-12 and h5["first"] == "agent_V3_haiku"
    assert len(h5["size_groups"]) == 3 and sum(len(g["clusters"]) for g in h5["size_groups"]) == 8
    assert h5["size_groups"][0]["n_stages_max"] <= h5["size_groups"][1]["n_stages_min"]
    mem = res["memory"]["agent_V3_sonnet"]["A1"]
    assert mem["originals"]["estimate"] == 1.0
    assert abs(mem["copies"]["estimate"] - 6 / 8) < 1e-12     # кластеры 01, 02: обе копии неуспешны
    assert abs(mem["diff_orig_minus_copy"]["estimate"] - 0.25) < 1e-12
    ctl = res["memory"]["agent_V3_sonnet"]["diff_vs_control"]["A1"]["estimate"]
    assert abs(ctl - 0.25) < 1e-12
    lrow = next(r for r in res["L"] if r["method"] == "agent_V3_sonnet" and r["eval_model"] == "moncayo")
    assert lrow["L1"]["feasible_share"] == 1.0 and lrow["L4"]["mean_evaluations"] == 3
    assert abs(lrow["L2"]["mean_share_matching_levels"] - 2 / 3) < 1e-12
    md = render_markdown(res, "synthetic")
    for part in ("## 1.", "## 2.", "## 4. H4", "## 5. H5", "«на память»", "## 7. L1"):
        assert part in md


def test_invalid_episodes_excluded_or_failure_and_infeasible_penalty():
    infos = build_infos()
    rows = make_rows(infos, 1.0, 1.0, "agent_V3_sonnet")
    rows[0]["valid"] = False            # недействительный по аудиту (доступ к данным)
    rows[1]["cost"] = None              # недопустимый итог
    base = make_rows(infos, 0.0, 0.0, "coordinate_descent")
    assert len(to_records(rows)) == len(rows) - 1
    failed = to_records(rows, invalid_as_failure=True)
    assert len(failed) == len(rows) and sum(r.cost is None for r in failed) == 2
    res = analyze_run(rows, base, infos)
    lrow = next(r for r in res["L"] if r["method"] == "agent_V3_sonnet" and r["eval_model"] == "moncayo")
    assert lrow["invalid"] == 1 and lrow["L1"]["feasible_share"] < 1.0
    assert lrow["L1"]["mean_gap_penalized"] > lrow["L1"]["mean_gap_feasible"]
    json.dumps(res, default=str)         # результат сериализуется
