"""Тесты парсера логов Moncayo и калибровки (нужны данные data/ семейства A)."""

import json
import math

import pytest

from dtllm.tasks.gsm.paths import DATA_A_DIR
from dtllm.tasks.gsm.reference import calibrate as cal
from dtllm.tasks.gsm.reference import moncayo as mc

pytestmark = pytest.mark.skipif(not DATA_A_DIR.exists(), reason="нет данных data/ семейства A")


@pytest.fixture(scope="module")
def summary(tmp_path_factory):
    """Генерация derived/ (идемпотентна) и сводка калибровки."""
    return cal.calibrate()


def test_parse_log_07(tmp_path):
    rec = mc.parse_log(mc.log_path("35min", 7))
    assert rec["gurobi_version"] == "9.5.1"
    assert rec["status"] == "OPTIMAL"
    assert rec["log_cost"] == pytest.approx(2324806.42)
    assert rec["gap_pct"] == pytest.approx(0.0015)
    assert rec["best_bound"] == pytest.approx(2324770.546015)
    assert rec["S"]["Manuf_0001"] == 53 and rec["SI"]["Manuf_0001"] == 25
    assert rec["S"]["Part_0010"] == 0 and isinstance(rec["S"]["Part_0010"], int)  # "-0.0" -> 0
    assert rec["max_round_dev"] < 1e-4


def test_parse_interrupted_status():
    assert mc.parse_log(mc.log_path("35min", 33))["status"] == "INTERRUPTED"


def test_all_snapshots_exist(summary):
    for g in mc.GROUPS:
        for n in range(1, 39):
            assert (mc.REF_DIR / g / f"chain_{n:02d}.json").exists()
    s = json.loads((mc.REF_DIR / "10min" / "chain_07.json").read_text())
    assert set(s) >= {"S", "SI", "log_cost", "best_bound", "gap_pct", "status", "gurobi_version", "exact"}


def test_rounding_is_small(summary):
    for g in mc.GROUPS:
        for n in range(1, 39):
            assert mc.load_snapshot(g, n)["max_round_dev"] < 1e-4


def test_calibration_all_feasible(summary):
    assert summary["n_rows"] == 152
    assert summary["infeasible_moncayo"] == []
    assert summary["infeasible_corrected"] == []


def test_calibration_log_underestimates_up_to_2pct(summary):
    mx = summary["max_rel_diff"]
    assert mx["chain"] == "14"
    assert mx["value"] == pytest.approx(0.0192, abs=5e-4)
    assert summary["rel_diff_negative"] == [] or all(v > -1e-6 for _, _, v in summary["rel_diff_negative"])
    # цепь 05 в группе 10min
    import csv
    rows = list(csv.DictReader(open(cal.CAL_DIR / "calibration.csv")))
    r05 = next(r for r in rows if r["chain"] == "05" and r["group"] == "10min")
    assert float(r05["rel_diff"]) == pytest.approx(0.0106, abs=5e-4)
    assert all(float(r["rel_diff"]) < 0.02 for r in rows)


def test_10min_equals_top_level(summary):
    assert summary["10min_equals_top_sol_gurobi"] == {"identical": 38, "total": 38}


def test_35min_vs_10min(summary):
    better = dict(summary["35min_better_than_10min"])
    assert len(better) == 9
    assert better["33"] == pytest.approx(0.458, abs=2e-3)
    assert summary["35min_worse_than_10min"] == []


def test_trivial_hidden_bound_count(summary):
    assert summary["trivial_hidden_bound_count"] == 11
    assert "07" in summary["trivial_hidden_bound_chains"]
    assert not summary.get("trivial_other_violations_moncayo")
