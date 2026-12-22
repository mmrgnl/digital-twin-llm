"""Единицы tune C и настройка простых методов на них (малый прогон)."""

import pytest

from dtllm.tasks.ihtc.baselines_tune import aggregate, config_id, rel_gap, run_stage, select_best
from dtllm.tasks.ihtc.paths import SPLIT_C_YAML
from dtllm.tasks.ihtc.search import GRIDS, METHOD_NAMES
from dtllm.tasks.ihtc.split.layout import Layout
from dtllm.tasks.ihtc.units import list_units


def test_gap_and_selection():
    assert rel_gap(110, 100) == pytest.approx(0.1) and rel_gap(500, 100) == 1.0
    rows = []
    for method, config, gaps in (("a", "x=1", (0.0, 0.2)), ("a", "x=2", (0.5, 0.5)), ("b", "-", (0.03, 0.03))):
        for unit, gap in zip(("u1", "u2"), gaps):
            for seed in (0, 1):
                rows.append({"method": method, "config": config, "unit": unit, "seed": seed, "gap": gap,
                             "hard": int(unit == "u2"), "evaluations": 30, "seconds": 0.1})
    summary = aggregate(rows)
    assert summary["a", "x=1"]["mean_gap"] == pytest.approx(0.1)
    assert summary["a", "x=1"]["mean_gap_hard"] == pytest.approx(0.2)
    assert summary["b", "-"]["share_le5"] == 1.0
    assert select_best(summary) == {"a": "x=1", "b": "-"}
    assert config_id({"b": 1, "a": 2}) == "a=2,b=1"


@pytest.mark.skipif(not SPLIT_C_YAML.exists() or not Layout.default().public_canon.exists(),
                    reason="нет разбиения C")
def test_small_tune_run(tmp_path):
    units = [u for u in list_units(("tune",)) if u.rooms == 2 and u.days == 7][:2]
    assert units and all(u.cluster == u.unit_id for u in units)
    configs = [(m, GRIDS[m][0]) for m in METHOD_NAMES]
    rows = run_stage("tune", units, configs, (0,), 1, tmp_path, budget=5)
    assert len(rows) == len(units) * len(METHOD_NAMES)
    assert all(r["evaluations"] <= 5 and r["best_cost"] <= r["start_cost"] for r in rows)
    assert all(r["gap"] == round(rel_gap(r["best_cost"], r["optimum"]), 6) >= 0.0 for r in rows)  # gap округлён
    assert run_stage("tune", units, configs, (0,), 1, tmp_path, budget=5) == rows  # возобновление
