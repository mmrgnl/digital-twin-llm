"""Анализ прогона B на синтетических записях (чистая функция) и структурные метрики L2."""

import pytest

from dtllm.tasks.salbp.analysis_report import (
    UnitInfo, analyze_run, cluster_scores, is_strict, l2_row, render_markdown, success,
)
from dtllm.tasks.salbp.canon.load import load_instance
from dtllm.tasks.salbp.exact.cpsat import solve
from dtllm.tasks.salbp.model.start import common_start

from .conftest import SMALL


def infos6():
    """6 кластеров-графов; в каждом оригинал (m* = 5) и копия; две копии (графы 4 и 5) ниже целевого уровня фильтра."""
    out = {}
    for i in range(6):
        out[f"o{i}"] = UnitInfo(f"g{i}", "original", 20, 5, hard=i < 3)
        out[f"c{i}"] = UnitInfo(f"g{i}", "copy", 20, 5, hard=i < 2, filter_passed=i < 4)
    return out


def row(unit, method, cost, repeat=0, k=30, **kw):
    return {"cluster": "x", "unit": unit, "method": method, "repeat": repeat, "cost": cost, "finished": True,
            "parse_errors": 0, "k": k, "valid": True, "evaluations_used": 10, "calls": 12, "audit_category": "ok",
            "episode": f"ep-{unit}-{method}-{repeat}", "solution": None, **kw}


def test_success_and_cluster_scores_use_graph_clusters():
    infos = infos6()
    assert success(row("o0", "a", 5), infos["o0"]) == 1.0 and success(row("o0", "a", 6), infos["o0"]) == 0.0
    assert success(row("o0", "a", None), infos["o0"]) == 0.0
    rows = [row("o0", "a", 5), row("c0", "a", 6), row("o1", "a", 5, repeat=0), row("o1", "a", 6, repeat=1)]
    sc = cluster_scores(rows, infos, "a")
    assert sc == {"g0": 0.5, "g1": 0.5}               # внутри единицы среднее по повторам, внутри кластера по единицам
    assert cluster_scores(rows, infos, "a", pred=lambda i: i.kind == "copy") == {"g0": 0.0}
    assert cluster_scores(rows, infos, "a", k=7) == {}


def synthetic_runs():
    agent, base = [], []
    for u, i in infos6().items():
        agent += [row(u, "agent_V3_haiku", 5), row(u, "agent_V3_sonnet", 5 if i.hard else 6)]
        base += [row(u, "random_priority", 5 if u.endswith("5") else 6, repeat=r) for r in range(2)]
        base += [row(u, "priority_rules", 6)]
    agent += [row("o0", "agent_V3_haiku", 5, valid=False, audit_category="data_access")]   # недействительный: исключается
    agent[-1]["valid"] = False
    return agent, base


def test_confirmatory_sensitivity_memory_and_metrics():
    infos = infos6()
    agent, base = synthetic_runs()
    res = analyze_run(agent, base, infos, baseline="random_priority", p0_h1=0.5, p0_h2=0.2)
    c = res["composition"]
    assert (c["units"], c["clusters"], c["originals"], c["copies"], c["hard_units"], c["copies_below_target_level"]) == (12, 6, 6, 6, 5, 2)
    assert c["excluded_invalid"] == 1
    h = res["confirmatory"]["agent_V3_haiku"]
    assert h["H1"]["estimate"] == 1.0 and h["H1"]["n_clusters"] == 6 and h["H1"]["pvalue"] == pytest.approx(1 / 64)
    assert h["H2"]["n_clusters"] == 3                                           # трудные единицы лежат в трёх графах
    assert h["H3"]["reproduction"]["estimate"] == pytest.approx(1.0 - 1 / 6) and h["H3"]["pvalue"] >= h["H1"]["pvalue"]
    assert set(h["reject_holm"]) == {"H1", "H2", "H3"}
    s = res["confirmatory"]["agent_V3_sonnet"]
    assert s["H1"]["estimate"] == pytest.approx((1 + 1 + 0.5) / 6)
    assert 0.0 < s["H1"]["estimate"] < 1.0 and s["H2"]["estimate"] == 1.0         # sonnet берёт оптимум на трудных
    # чувствительность: без копий ниже целевого уровня фильтра в H1 остаются оригиналы и 4 копии
    strict = res["sensitivity_strict"]["agent_V3_haiku"]["H1"]
    assert strict["estimate"] == 1.0 and strict["n_clusters"] == 6
    assert is_strict(infos["o5"]) and is_strict(infos["c3"]) and not is_strict(infos["c5"])
    assert set(res["global_holm"]) == {"agent_V3_haiku", "agent_V3_sonnet"}
    # простые методы и «на память»
    names = {(b["method"], b["k"]) for b in res["baselines"]}
    assert names == {("random_priority", 30), ("priority_rules", 30)}
    mem = {m["method"]: m for m in res["memory"] if not m.get("control")}
    assert mem["agent_V3_haiku"]["original_minus_copy"]["estimate"] == 0.0
    assert any(m.get("control") for m in res["memory"])
    met = {m["method"]: m for m in res["metrics"]}
    assert met["agent_V3_haiku"]["L1"]["feasible_share"] == 1.0 and met["agent_V3_haiku"]["L1"]["mean_gap_stations"] == 0.0
    assert met["agent_V3_sonnet"]["L1"]["mean_rel_gap_penalized"] > 0
    assert met["agent_V3_haiku"]["L4"]["mean_evaluations"] == 10 and "L3" in met["agent_V3_haiku"] and "L3" not in met["random_priority"]
    md = render_markdown(res, "синтетика")
    assert "H1" in md and "agent_V3_haiku" in md and "На память" in md and "random_priority" in md


def test_invalid_as_failure_and_missing_baseline():
    infos = infos6()
    agent, base = synthetic_runs()
    res = analyze_run(agent, base, infos, baseline="random_priority", invalid_as_failure=True)
    assert res["composition"]["excluded_invalid"] == 0
    cs = cluster_scores([r for r in agent if r["method"] == "agent_V3_haiku"], infos, "agent_V3_haiku")
    assert cs["g0"] == 1.0                                       # без правила недействительная запись не меняет оценок
    with pytest.raises(ValueError, match="компаратор"):
        analyze_run(agent, base, infos, baseline="no_such")
    res = analyze_run(agent, [], infos)                          # без простых методов: описательная часть
    assert res["confirmatory"] == {} and res["metrics"]


def test_l2_structural_metrics_on_real_instance():
    inst = load_instance(SMALL)
    opt = solve(inst, 10)
    ref = tuple(frozenset(t for t, s in opt.assignment.items() if s == k) for k in sorted(set(opt.assignment.values())))
    info = UnitInfo("jackson", "original", inst.n, opt.n_stations, True, True, inst, ref)
    best = {"solution": {str(t): s for t, s in opt.assignment.items()}}
    x = l2_row(best, info)
    assert x["station_match"] == 1.0 and 0 <= x["idle_share"] < 1 and x["smoothness"] >= 0 and 0 < x["dense_share"] <= 1
    start = {"solution": {str(t): s for t, s in common_start(inst).items()}}
    y = l2_row(start, info)
    assert y["idle_share"] > x["idle_share"] and y["station_match"] < 1.0       # старт: по задаче на станцию
    assert l2_row({"solution": None}, info) is None and l2_row({"solution": {"1": 1}}, info) is None   # неполное решение
