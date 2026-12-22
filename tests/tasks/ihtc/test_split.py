"""Разбиение C: ячейки, правила отбора, построение в каталогах теста, воспроизводимость открытых частей."""

import json
from collections import Counter

import pytest
import yaml

from dtllm.tasks.ihtc.canon.convert import dump_canon, load_canon, to_canon
from dtllm.tasks.ihtc.paths import SPLIT_C_YAML
from dtllm.tasks.ihtc.split import pipeline, select
from dtllm.tasks.ihtc.split.layout import (CELLS, DAYS, OPEN_PARTS, OPEN_SEED_BASE, PATIENTS, QUOTAS, ROOMS, Layout,
                                           cell_quota, sha256_file)
from dtllm.tasks.ihtc.units import list_units, load_unit

from .conftest import needs_validator

DEBUG_SEEDS = {*range(1000, 1005), *range(2000, 2008)}


def test_cells_and_quotas():
    assert sorted(CELLS) == sorted((p, d, r) for p in PATIENTS for d in DAYS for r in ROOMS)
    for part, total in QUOTAS.items():
        counts = [cell_quota(part, c) for c in range(len(CELLS))]
        assert sum(counts) == total and max(counts) - min(counts) <= 1
    ranges = [set(range(base, base + 100 * len(CELLS))) for base in OPEN_SEED_BASE.values()]
    assert not ranges[0] & ranges[1] and not (ranges[0] | ranges[1]) & DEBUG_SEEDS


def test_hard_flag():
    assert select.is_hard(None, 100) and select.is_hard(106, 100) and not select.is_hard(105, 100)


@needs_validator
def test_build_small_split_in_tmp(tmp_path, capsys):
    """По одной единице на часть из самой маленькой ячейки; test живёт только в «закрытой» папке."""
    layout = Layout(tmp_path / "canon", tmp_path / "ref", tmp_path / "closed")
    quotas = {"tune": 1, "validation": 1, "test": 1}
    for parts in (("tune", "validation"), ("test",)):
        pipeline.build(layout, parts, parallel=1, quotas=quotas)
    split_yaml = tmp_path / "split.yaml"
    digest = pipeline.finalize(layout, split_yaml=split_yaml, quotas=quotas)
    doc = yaml.safe_load(split_yaml.read_text())
    assert doc["manifest_sha256"] == digest == sha256_file(layout.manifest_path)
    assert doc["parts"]["test"] == {"units": 1} and len(doc["units"]) == 2

    result = pipeline.verify(layout, split_yaml=split_yaml, parallel=1)
    assert result["manifest_sha256_ok"] and not result["duplicates"]
    assert all(not p["bad_files"] and not p["failed"] and p["units"] == 1 for p in result["parts"].values())

    (unit,) = list_units(("test",), split_yaml, layout)
    record = json.loads(unit.reference_path.read_text())
    assert unit.unit_id.startswith("t-") and str(record["seed"]) not in unit.unit_id
    public = split_yaml.read_text() + capsys.readouterr().out
    assert str(record["seed"]) not in public and unit.unit_id not in public
    for path in (tmp_path / "canon", tmp_path / "ref"):
        assert not any("test" in p.name or p.name.startswith("t-") for p in path.rglob("*"))
    assert load_unit(unit.unit_id, split_yaml, layout) == unit
    assert unit.optimum < unit.start_cost and unit.start()

    with pytest.raises(RuntimeError, match="один раз"):
        pipeline.build(layout, ("test",), parallel=1, quotas=quotas)


def test_test_part_needs_closed_dir(tmp_path):
    layout = Layout(tmp_path, tmp_path, tmp_path / "none")
    with pytest.raises(ValueError, match="недоступна"):
        list_units(("test",), layout=layout)
    with pytest.raises(ValueError):
        list_units(("train",), layout=layout)
    with pytest.raises(ValueError):
        load_unit("nope", layout=layout)


@pytest.mark.skipif(not SPLIT_C_YAML.exists() or not Layout.default().public_canon.exists(),
                    reason="нет разбиения C")
def test_open_parts_of_real_split():
    doc = yaml.safe_load(SPLIT_C_YAML.read_text(encoding="utf-8"))
    units = list_units(OPEN_PARTS)
    assert Counter(u.part for u in units) == {p: QUOTAS[p] for p in OPEN_PARTS}
    assert all(v["part"] in OPEN_PARTS for v in doc["units"].values())
    assert doc["parts"]["test"] == {"units": QUOTAS["test"]}
    hashes = set()
    for u in units:
        info = doc["units"][u.unit_id]
        assert sha256_file(u.canon_path) == info["sha256"] and info["seed"] not in DEBUG_SEEDS
        ref = json.loads(u.reference_path.read_text())
        assert ref["status"] == "OPTIMAL" and (u.start_cost - u.optimum) / u.optimum > select.GAP_MIN
        hashes.add(ref["data_sha256"])
    assert len(hashes) == len(units)
    for u in units[::5]:  # те же seed-ы дают те же байты
        info = doc["units"][u.unit_id]
        data = select.generate_data(info["seed"], (info["patients"], info["days"], info["rooms"]))
        assert dump_canon(to_canon(data, u.unit_id)).encode() == u.canon_path.read_bytes()
        assert load_canon(u.canon_path)["instance_id"] == u.unit_id
