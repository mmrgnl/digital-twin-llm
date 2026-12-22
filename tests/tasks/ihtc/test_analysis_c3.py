"""Анализ прогона C на синтетических записях с известным ответом: p-значения, Холм, бутстрап, decisions."""

import pytest

from dtllm.tasks.ihtc.analysis_report import (
    UnitInfo, analyze_run, closed_share, confirmatory, decisions, render_markdown, success,
)
from dtllm.tasks.ihtc.runs.collect import rel_gap, within

M = "agent_V3_haiku"


def infos(n):
    return {f"u{i}": UnitInfo(100, 130, i % 2 == 0, "p10d07r2") for i in range(n)}


def row(unit, method, cost, repeat=0, **kw):
    return {"unit": unit, "method": method, "repeat": repeat, "cost": cost, "valid": True, "finished": True,
            "chosen": "sol1", "used_start": False, "start_fallback": False, "no_call": False, "evaluations_used": 10,
            "feasible_evaluations": 8, "unused_evaluations": 20, "best_at": 4, "evals_after_best": 6,
            "parse_errors": 0, "audit_category": "ok", "violation_kinds": {"RoomGenderMix": 2},
            "episode": f"{unit}-{method}-{repeat}", **kw}


def rows(n, agent_cost, base_cost, method=M):
    return ([row(f"u{i}", method, agent_cost) for i in range(n)],
            [row(f"u{i}", "local_search", base_cost) for i in range(n)])


def test_gap_definitions():
    assert rel_gap(None, 100) == 1.0 and rel_gap(300, 100) == 1.0 and rel_gap(105, 100) == pytest.approx(0.05)
    assert within(105, 100) and not within(106, 100) and not within(None, 100) and within(21, 20)
    i = UnitInfo(100, 130, False)
    assert success(row("u", M, 105), i) == 1.0 and closed_share(row("u", M, 115), i) == pytest.approx(0.5)
    assert closed_share(row("u", M, 100), UnitInfo(100, 100, False)) is None


def test_all_null_nothing_rejected():
    a, b = rows(12, 130, 130)
    c = confirmatory(a, b, infos(12), method=M, baseline="local_search")
    assert c["H1"]["estimate"] == 0 and c["H2"]["n_clusters"] == 6
    assert c["H1"]["pvalue"] == 1.0 and c["H3"]["pvalue"] == 1.0 and c["H3"]["estimate"] == 0
    assert not any(c["reject_holm"].values()) and not any(decisions({M: c})[M].values())


def test_strong_effect_exact_pvalues_and_bootstrap():
    a, b = rows(12, 100, 130)
    c = confirmatory(a, b, infos(12), method=M, baseline="local_search")
    assert c["H1"]["pvalue"] == pytest.approx(2 ** -12) and c["H2"]["pvalue"] == pytest.approx(2 ** -6)
    assert c["H3"]["pvalue"] == pytest.approx(2 ** -12) and c["H3"]["estimate"] == pytest.approx(0.3)
    assert c["H3"]["ci"] == pytest.approx([0.3, 0.3]) and c["H1"]["ci"] == [1.0, 1.0]
    # Холм: 2^-6 = 0.0156 это наибольшее из трёх p, последний шаг с alpha 0.025
    assert all(c["reject_holm"].values()) and all(decisions({M: c})[M].values())
    # по всем моделям сразу строже: вторая модель без эффекта оставляет H2 первой на шаге alpha/4
    null = confirmatory(*rows(12, 130, 130, "agent_V3_sonnet"), infos(12), method="agent_V3_sonnet",
                        baseline="local_search")
    d = decisions({M: c, "agent_V3_sonnet": null})
    assert d[M] == {"H1": True, "H2": False, "H3": True} and not any(d["agent_V3_sonnet"].values())
    # агент хуже компаратора: H3 не отвергается
    worse = confirmatory(*rows(12, 130, 100), infos(12), method=M, baseline="local_search")
    assert worse["H3"]["pvalue"] == 1.0 and worse["H3"]["estimate"] == pytest.approx(-0.3)


def test_few_units_cannot_reject():
    a, b = rows(4, 100, 130)
    c = confirmatory(a, b, infos(4), method=M, baseline="local_search")
    assert c["H1"]["pvalue"] == pytest.approx(1 / 16) and c["H1"]["p_min"] == 1 / 16
    assert not any(c["reject_holm"].values())


def test_repeats_invalid_refusals_and_report():
    info = infos(3)
    a, b = rows(3, 100, 130)
    a += [row(f"u{i}", M, 130, repeat=1, no_call=True, used_start=True, chosen="start", finished=False)
          for i in range(3)]
    a.append(row("u0", M, 100, repeat=2, valid=False, audit_category="data_access"))
    res = analyze_run(a, b, info, baseline="local_search")
    assert res["confirmatory"][M]["H1"]["estimate"] == pytest.approx(0.5)      # доля 0/1 по повторам задачи
    assert res["composition"]["excluded_invalid"] == 1
    assert res["refusals"][0]["without_no_call"]["h1"]["estimate"] == 1.0
    p = res["process"][0]
    assert p["feasible_eval_share"] == pytest.approx(0.8) and p["no_call"] == 3 and p["mean_unused"] == 20
    assert p["violation_kinds"] == {"RoomGenderMix": 12} and p["no_submit_share"] == 0.5
    strict = analyze_run(a, b, info, baseline="local_search", invalid_as_failure=True)
    assert strict["composition"]["excluded_invalid"] == 0
    assert strict["confirmatory"][M]["H1"]["estimate"] == pytest.approx((1 / 3 + 0.5 + 0.5) / 3)
    assert {o["method"] for o in res["outcomes"]} == {M, "local_search", "start"}
    assert "подтверждена" in render_markdown(res, "синтетика")
    with pytest.raises(ValueError, match="компаратор"):
        analyze_run(a, b, info, baseline="random_greedy")
    with pytest.raises(ValueError, match="нет записей"):
        analyze_run(a, b[:-1], info, baseline="local_search")
