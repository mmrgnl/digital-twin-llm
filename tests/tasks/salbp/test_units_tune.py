"""Единицы открытых частей B и настройка простых методов на них (малый прогон)."""

import pytest

from dtllm.tasks.salbp.baselines_tune import GRIDS, aggregate, run_stage, select_best
from dtllm.tasks.salbp.paths import SPLIT_B_YAML
from dtllm.tasks.salbp.search import METHOD_NAMES
from dtllm.tasks.salbp.units import list_units

pytestmark = pytest.mark.skipif(not SPLIT_B_YAML.exists(), reason="нет experiments/salbp/split_B.yaml")


def test_test_part_is_not_accessible():
    with pytest.raises(ValueError, match="закрытые"):
        list_units(("test",))
    with pytest.raises(ValueError):
        list_units(("tune", "test"))


def test_units_have_proven_optimum_and_clusters():
    units = list_units(("tune", "validation"))
    originals = [u for u in units if u.kind == "original"]
    copies = [u for u in units if u.kind == "copy"]
    assert len(originals) == 18 and len(copies) == 36
    assert {u.cluster for u in copies} <= {u.unit_id for u in originals}
    for u in units:
        inst = u.load()
        assert inst.n == u.n_tasks and u.m_star >= 1
        assert "test" not in str(u.canon_path)
    for o in originals:
        assert sum(c.cluster == o.unit_id for c in copies) == 2


def test_grids_cover_methods_and_small_tune_run():
    assert set(GRIDS) == set(METHOD_NAMES)
    units = [u for u in list_units(("tune",)) if u.kind == "original"][:2]
    cfgs = {10: [(m, GRIDS[m][0]) for m in METHOD_NAMES]}
    rows = run_stage("tune", units, cfgs, (0, 1), workers=1)
    assert rows and all(r["evaluations"] <= 10 for r in rows)
    summ = aggregate(rows, ("method", "config", "K"))
    assert set(select_best(summ)) == {(m, 10) for m in METHOD_NAMES}
    assert all(0.0 <= r["success"] <= 1.0 for r in summ)
