"""Настройка простых методов: маленький прогон на двух цепях (tune и validation), test не трогается."""

import csv
import json

import pytest

from dtllm.tasks.gsm import baselines_tune as bt
from dtllm.tasks.gsm.paths import DERIVED_DIR
from dtllm.tasks.gsm.runs.baselines import run_baselines, tuned_params
from dtllm.tasks.gsm.runs.plan import PlanError, parse_plan
from dtllm.tasks.gsm.runs.units import load_split
from dtllm.tasks.gsm.search import METHOD_NAMES, PARAMS, PRIVILEGED
from dtllm.tasks.gsm.split.layout import Layout

pytestmark = pytest.mark.skipif(not (DERIVED_DIR / "reference" / "A" / "exact").exists(), reason="нет derived")

SMALL_GRIDS = {m: g[:2] for m, g in bt.GRIDS.items()}


def test_grids_cover_all_methods_with_valid_params():
    assert set(bt.GRIDS) == set(METHOD_NAMES)
    for method, grid in bt.GRIDS.items():
        assert grid
        for params in grid:
            assert PARAMS[method].from_dict(params).to_dict().keys() >= params.keys()


def test_tune_small_run_selects_best_without_privileged_and_never_touches_test(tmp_path):
    out = tmp_path / "tune"
    selected = bt.tune(out, ks=(5, 12), workers=1, limit_clusters=["01", "06"], grids=SMALL_GRIDS,
                       tune_seeds=(0, 1), validation_seeds=(10, 11))
    rows = list(csv.DictReader((out / "results.csv").open()))
    stages = {r["stage"] for r in rows}
    assert stages == {"tune", "validation"}
    test_clusters = set(load_split()["parts"]["test"])
    assert not ({r["cluster"] for r in rows} & test_clusters)
    for r in rows:
        assert (r["stage"] == "tune") == (r["cluster"] == "01")
        assert int(r["evaluations"]) <= int(r["K"])
    assert set(selected["best_simple_method"]) == {"5", "12"}
    for k, best in selected["best_simple_method"].items():
        assert best["method"] not in PRIVILEGED
    assert set(selected["tuned_params"]["5"]) == set(METHOD_NAMES)
    assert (out / "report.md").read_text().count("### K = 5") == 2
    summary = list(csv.DictReader((out / "summary.csv").open()))
    assert {s["privileged"] for s in summary} == {"True", "False"}
    with pytest.raises(FileExistsError):
        bt.tune(out, ks=(5,), workers=1, limit_clusters=["01"], grids=SMALL_GRIDS)

    # настроенные параметры подхватывает запуск простых методов по плану
    assert tuned_params(out, "random_search", 5) == selected["tuned_params"]["5"]["random_search"]
    with pytest.raises(PlanError, match="K = 7"):   # для K, который не настраивался, явная ошибка (не молчаливые умолчания)
        tuned_params(out, "random_search", 7)
    assert tuned_params(None, "random_search", 5) == {}
    layout = Layout(tmp_path / "derived", tmp_path / "closed")
    for name in ("reference", "canon"):
        (layout.derived / name).parent.mkdir(exist_ok=True)
        (layout.derived / name).symlink_to(DERIVED_DIR / name)
    plan = parse_plan('version: 1\nitems: [{part: tune, units: ["01"], budget_k: 5, baselines: {methods: [random_search], seeds: 1}}]')
    rows = run_baselines(plan, "bl", layout=layout, tune_dir=out)
    assert rows[0]["params"] == {**PARAMS["random_search"]().to_dict(), **selected["tuned_params"]["5"]["random_search"]}
