"""Подсчёт H1/H2/H3 на синтетических данных (реальных результатов test нет)."""

import math

import pytest

from dtllm.tasks.gsm.analysis import (
    RunRecord, UnitReference, analyze, cluster_bootstrap_ci, cluster_scores, h1_success, h2_share, h2_success,
    holm, run_h1, run_h3, signflip_pvalue,
)


def make(n_clusters=10, good_agent=True):
    refs, recs = {}, []
    for i in range(n_clusters):
        c = f"{i:02d}"
        for u in (c, f"cp{i:08d}"):
            refs[u] = UnitReference(u, c, ref_moncayo=100.0, level_corrected=100.0, best_corrected=90.0,
                                    h2_selected=(i % 2 == 0))
            for rep in range(3):
                for model, agent_cost, base_cost in (("moncayo", 100.0, 130.0), ("corrected", 95.0, 100.0)):
                    recs.append(RunRecord(c, u, "agent", rep, model, agent_cost if good_agent else 130.0))
                    recs.append(RunRecord(c, u, "random_block", rep, model, base_cost))
    return recs, refs


def test_success_rules():
    assert h1_success(100.0, 100.0) and h1_success(100.009, 100.0) and not h1_success(100.02, 100.0)
    assert not h1_success(None, 100.0)
    assert h2_success(99.0, 100.0) and not h2_success(99.999, 100.0) and not h2_success(None, 100.0)
    assert h2_share(95.0, 100.0, 90.0) == pytest.approx(0.5)
    assert h2_share(80.0, 100.0, 90.0) == 1.0 and h2_share(110.0, 100.0, 90.0) == 0.0
    assert h2_share(None, 100.0, 90.0) == 0.0 and h2_share(95.0, 90.0, 90.0) == 0.0


def test_cluster_scores_use_only_h2_selected_and_cluster_means():
    recs, refs = make()
    s1 = cluster_scores(recs, refs, hypothesis="H1", method="agent")
    assert len(s1) == 10 and set(s1.values()) == {1.0}
    s2 = cluster_scores(recs, refs, hypothesis="H2", method="agent")
    assert len(s2) == 5 and set(s2.values()) == {1.0}
    assert set(cluster_scores(recs, refs, hypothesis="H2", method="random_block").values()) == {0.0}


def test_infeasible_counts_as_failure_and_parse_errors_separate():
    recs, refs = make(2)
    recs[0] = RunRecord("00", "00", "agent", 0, "moncayo", None, finished=False, parse_errors=2)
    s = cluster_scores(recs, refs, hypothesis="H1", method="agent")
    assert s["00"] < 1.0 and s["01"] == 1.0
    out = analyze(recs, refs, baseline="random_block", p0_h1=0.5, p0_h2=0.2)
    assert out["parse_error_rate"] > 0 and out["unfinished_rate"] > 0


def test_signflip_exact_and_mc():
    assert signflip_pvalue([1.0] * 10) == pytest.approx(1 / 1024)
    assert signflip_pvalue([0.0, 0.0]) == 1.0
    assert signflip_pvalue([-1.0] * 5) == 1.0
    p_mc = signflip_pvalue([1.0] * 20, n_mc=20000, seed=1)
    assert p_mc < 0.001
    assert 0.2 < signflip_pvalue([1, -1, 1, -1, 1, -1]) <= 1.0


def test_bootstrap_ci_contains_mean():
    lo, hi = cluster_bootstrap_ci([0.2, 0.4, 0.6, 0.8, 1.0], n_boot=2000, seed=3)
    assert lo <= 0.6 <= hi and lo < hi
    assert math.isnan(cluster_bootstrap_ci([])[0])


def test_holm():
    assert holm({"H1": 0.001, "H2": 0.02, "H3": 0.04}, 0.025) == {"H1": True, "H2": False, "H3": False}
    assert holm({"H1": 0.001, "H2": 0.002, "H3": 0.003}, 0.025) == {"H1": True, "H2": True, "H3": True}
    assert holm({"H1": 0.5, "H2": 0.001}, 0.025) == {"H2": True, "H1": False}


def test_h1_h3_and_full_analysis_good_agent():
    recs, refs = make(10)
    r1 = run_h1(recs, refs, p0=0.5)
    assert r1.n_clusters == 10 and r1.estimate == 1.0 and r1.pvalue == pytest.approx(1 / 1024)
    r3 = run_h3(recs, refs, baseline="random_block")
    assert r3["reproduction"].estimate == 1.0 and r3["improvement"].n_clusters == 5
    out = analyze(recs, refs, baseline="random_block", p0_h1=0.5, p0_h2=0.2)
    assert out["H2"].pvalue == pytest.approx(1 / 32)  # 5 кластеров: меньше 1/32 не получить
    assert not out["reject"]["H2"] and not out["reject"]["H3"]  # честно: мощности не хватает
    recs, refs = make(24)  # 12 кластеров h2_selected
    out = analyze(recs, refs, baseline="random_block", p0_h1=0.5, p0_h2=0.2)
    assert all(out["reject"].values())


def test_bad_agent_not_rejected():
    recs, refs = make(10, good_agent=False)
    out = analyze(recs, refs, baseline="random_block", p0_h1=0.5, p0_h2=0.2)
    assert not any(out["reject"].values())
