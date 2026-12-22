"""Выбор исходных экземпляров и разбиение B: чистые функции и размещение файлов."""

import hashlib
import csv
import json
import os
import stat

import pytest
import yaml

from dtllm.tasks.salbp.paths import REFERENCE_B_DIR, SPLIT_B_YAML
from dtllm.tasks.salbp.split import pipeline
from dtllm.tasks.salbp.split.assign import (
    Assignment, COPIES_PER_UNIT, PARTS, SIZE_BANDS, SPLIT_SEED, assign_parts, eligible, graph_of, select_units, size_band,
)
from dtllm.tasks.salbp.split.layout import Layout

SUMMARY = REFERENCE_B_DIR / "exact_summary.csv"
needs_derived = pytest.mark.skipif(not SUMMARY.exists(), reason="нет derived/reference/B/exact_summary.csv")


def synthetic_rows():
    rows = []
    for g, n in (("ga", 30), ("gb", 40), ("gc", 70), ("gd", 80), ("ge", 28), ("gf", 50), ("gg", 60), ("gh", 33),
                 ("gi", 45), ("gj", 65), ("gk", 85), ("gl", 26), ("gm", 55), ("gn", 75)):
        for c in (10, 20, 30):
            rows.append({"set": "scholl1993", "instance_id": f"{g}_c{c}", "n_tasks": n, "cycle_time": c,
                         "status": "OPTIMAL", "n_stations": 5 + c // 10, "heuristic_stations": 6 + c // 10,
                         "runtime": 0.1, "comparison": "equal"})
    for i in range(60):
        rows.append({"set": "otto2013_n20", "instance_id": f"n20_{i}", "n_tasks": 20, "cycle_time": 1000,
                     "status": "OPTIMAL", "n_stations": 5, "heuristic_stations": 5 + (i % 4 == 0),
                     "runtime": 0.0, "comparison": "equal"})
    # не подходят: не доказан, дольше лимита, вне диапазона n, расходится с литературой
    rows.append({"set": "scholl1993", "instance_id": "wee_mag_c32", "n_tasks": 75, "cycle_time": 32, "status": "FEASIBLE",
                 "n_stations": 61, "heuristic_stations": 61, "runtime": 300.0, "comparison": "consistent"})
    rows.append({"set": "scholl1993", "instance_id": "slow_c1", "n_tasks": 50, "cycle_time": 1, "status": "OPTIMAL",
                 "n_stations": 5, "heuristic_stations": 6, "runtime": 100.0, "comparison": "equal"})
    rows.append({"set": "scholl1993", "instance_id": "tiny_c1", "n_tasks": 7, "cycle_time": 1, "status": "OPTIMAL",
                 "n_stations": 5, "heuristic_stations": 6, "runtime": 0.0, "comparison": "equal"})
    return rows


def os_map(rows):
    # sha256, а не hash(): встроенный хэш строк меняется от процесса к процессу
    return {r["instance_id"]: int(hashlib.sha256(r["instance_id"].encode()).hexdigest(), 16) % 100 / 100 for r in rows}


def test_eligibility_rules():
    rows = synthetic_rows()
    ids = {r["instance_id"] for r in rows if eligible(r)}
    assert "wee_mag_c32" not in ids and "slow_c1" in ids  # время доказательства отсекается в select_units
    units = select_units(rows, os_map(rows))
    names = {u["unit_id"] for u in units}
    assert not names & {"wee_mag_c32", "slow_c1", "tiny_c1"}
    assert all(u["m_star"] > 0 for u in units)


def test_selection_and_assignment_by_graph():
    rows = synthetic_rows()
    units = select_units(rows, os_map(rows))
    assert units == select_units(rows, os_map(rows))  # детерминированно
    scholl = [u for u in units if u["set"] == "scholl1993"]
    assert len({u["graph"] for u in scholl}) == 14 and all(1 <= sum(x["graph"] == g for x in scholl) <= 2 for g in {u["graph"] for u in scholl})
    otto = [u for u in units if u["set"] == "otto2013_n20"]
    assert len(otto) == 12 and sum(u["hard"] for u in otto) == 6
    a = assign_parts(units)
    assert a == assign_parts(units) and a.seed == SPLIT_SEED
    assert {p: len(a.parts[p]) for p in PARTS} == {"tune": 6, "validation": 6, "test": 14}
    # все такты одного графа в одной части; части не пересекаются
    for g in {u["graph"] for u in units}:
        assert sum(g in a.parts[p] for p in PARTS) == 1
    bands = {u["band"] for u in scholl if a.part_of(u["graph"]) == "test"}
    assert bands == set(SIZE_BANDS)
    assert graph_of("scholl1993", "arc83_c5048") == "arc83" and graph_of("otto2013_n20", "n20_5") == "n20_5"
    assert size_band(35) == "<=35" and size_band(36) == "36-60" and size_band(61) == ">60"


@needs_derived
def test_real_selection_is_proven_and_stable():
    units, a = pipeline.make_selection(Layout.default())
    assert len(units) == 40
    rows = {r["instance_id"]: r for r in pipeline.read_originals_summary(Layout.default())}
    for u in units:
        r = rows[u["unit_id"]]
        assert r["status"] == "OPTIMAL" and r["comparison"] == "equal"
        assert u["unit_id"] not in {"wee_mag_c32", "wee_mag_c33", "wee_mag_c34", "wee_mag_c47"}
    assert {p: sum(a.part_of(u["graph"]) == p for u in units) for p in PARTS} == {"tune": 9, "validation": 9, "test": 22}
    if SPLIT_B_YAML.exists():
        doc = yaml.safe_load(SPLIT_B_YAML.read_text())
        expected = {u["unit_id"]: a.part_of(u["graph"]) for u in units}
        # ключи test-единиц нейтральные (`t-xxxxxxxx`, без такта); открытые совпадают с id экземпляров
        assert {u: v["part"] for u, v in doc["units"].items() if v["part"] != "test"} == {
            u: p for u, p in expected.items() if p != "test"}
        assert sorted(v["graph"] for v in doc["units"].values() if v["part"] == "test") == sorted(
            u["graph"] for u in units if a.part_of(u["graph"]) == "test")
        assert all(k.startswith("t-") for k, v in doc["units"].items() if v["part"] == "test")
        # у test-единиц в публичном файле нет эталонных чисел и признаков трудности
        secret = {"m_star", "hard_for_heuristic", "order_strength", "cycle_time", "n_tasks"}
        for v in doc["units"].values():
            assert (v["part"] != "test") or not secret & set(v)
            assert (v["part"] == "test") or secret <= set(v)


@needs_derived
def test_derived_has_no_test_originals():
    """В открытом derived/reference/B нет эталонов, строк сводки и журналов test-графов (после `split seal`)."""
    lay = Layout.default()
    units, a = pipeline.make_selection(lay)
    tests = set(a.parts["test"])
    rows = list(csv.DictReader(SUMMARY.open()))
    assert not [r for r in rows if graph_of(r["set"], r["instance_id"]) in tests]
    for p in (lay.originals_ref / "exact").glob("*/*.json"):
        assert graph_of(p.parent.name, p.stem) not in tests
    assert not list(lay.originals_ref.glob("run_*.log"))


def test_seal_originals_moves_test_graphs(tmp_path):
    ref = tmp_path / "ref"
    (ref / "exact" / "scholl1993").mkdir(parents=True)
    fields = ["set", "instance_id", "n_tasks"]
    with (ref / "exact_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows([{"set": "scholl1993", "instance_id": "ga_c1", "n_tasks": 3},
                     {"set": "scholl1993", "instance_id": "gb_c1", "n_tasks": 4}])
    for i in ("ga_c1", "gb_c1"):
        (ref / "exact" / "scholl1993" / f"{i}.json").write_text("{}")
    (ref / "run_x.log").write_text("ga_c1\n")
    layout = Layout(tmp_path / "pub", tmp_path / "pubref", tmp_path / "closed", ref)
    asg = Assignment(parts={"tune": ["gb"], "validation": [], "test": ["ga"]}, seed=1, draws={})
    moved = pipeline.seal_originals(layout, [], asg)
    assert moved == {"files": 1, "rows": 1, "logs": 1}
    assert pipeline.seal_originals(layout, [], asg) == {"files": 0, "rows": 0, "logs": 0}
    assert not (ref / "exact" / "scholl1993" / "ga_c1.json").exists() and (ref / "exact" / "scholl1993" / "gb_c1.json").exists()
    assert layout.original_ref_path("scholl1993", "ga_c1").exists()
    assert [r["instance_id"] for r in pipeline.read_originals_summary(layout)] == ["gb_c1", "ga_c1"]
    assert not list(ref.glob("run_*.log"))


@needs_derived
def test_run_copies_in_temp_layout(tmp_path):
    """Копии одной единицы tune и одной test в временной раскладке: права, закрытость, эталон, сводка."""
    units, a = pipeline.make_selection(Layout.default())
    layout = Layout(tmp_path / "pub" / "canon", tmp_path / "pub" / "ref", tmp_path / "closed", REFERENCE_B_DIR)
    tune_unit = next(u for u in units if a.part_of(u["graph"]) == "tune" and u["set"] == "otto2013_n20")
    test_unit = next(u for u in units if a.part_of(u["graph"]) == "test" and u["set"] == "otto2013_n20")
    only = (tune_unit["unit_id"], test_unit["unit_id"])
    # эталон test-оригинала лежит в закрытой папке (после `split seal`); копия в временную раскладку
    real = Layout.default().original_ref_path(test_unit["set"], test_unit["unit_id"])
    if not real.exists():
        pytest.skip("нет эталона test-оригинала (закрытая папка B недоступна)")
    dst = layout.closed_originals / "exact" / test_unit["set"] / real.name
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(real.read_bytes())
    assert pipeline.run_copies(layout, units, a, workers=2, time_limit=20, only=only) == 0
    # повторный запуск ничего не пересчитывает (возобновляемость)
    assert pipeline.run_copies(layout, units, a, workers=2, time_limit=20, only=only) == 0
    seeds = layout.seeds_path
    assert stat.S_IMODE(seeds.stat().st_mode) == 0o600 and stat.S_IMODE(layout.closed.stat().st_mode) == 0o700
    keys = json.loads(seeds.read_text())
    assert len(keys) == COPIES_PER_UNIT["test"] and all(k.startswith("test_") for k in keys)
    assert len(list(layout.public_canon.glob("cp*.yaml"))) == COPIES_PER_UNIT["tune"]
    assert len(list(layout.closed.glob("canon/cp*.yaml"))) == COPIES_PER_UNIT["test"]
    assert not list(layout.public_canon.rglob("*" + test_unit["unit_id"] + "*"))
    for p in layout.public_ref.glob("*.json"):
        d = json.loads(p.read_text())
        assert d["status"] == "OPTIMAL" and d["solver_version"] and d["assignment"] and d["snapshot_date"]
    rows = pipeline.summary_rows(layout, units, a, ("tune", "test"))
    assert len(rows) == COPIES_PER_UNIT["tune"] + COPIES_PER_UNIT["test"]
    assert all(r["status"] == "OPTIMAL" for r in rows)
    digest = pipeline.finalize(layout, units, a, split_yaml=tmp_path / "split.yaml")
    manifest = json.loads(layout.manifest_path.read_text())
    assert len(manifest["copies"]) == len(rows) and all(len(v["sha256"]) == 64 for v in manifest["copies"].values())
    doc = yaml.safe_load((tmp_path / "split.yaml").read_text())
    assert doc["manifest_sha256"] == digest
    text = (tmp_path / "split.yaml").read_text()
    for v in manifest["copies"].values():
        if v["part"] == "test":
            assert not any(c in text for c in manifest["copies"] if manifest["copies"][c]["part"] == "test")
    assert os.path.exists(layout.manifest_path)


def test_seed_and_id_ranges():
    assert pipeline.public_base_seed("tune", "u", 0) != pipeline.public_base_seed("tune", "u", 1)
