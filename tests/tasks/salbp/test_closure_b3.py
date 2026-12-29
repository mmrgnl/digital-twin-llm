"""Закрытие замечаний B2: ключи test в публичном split_B.yaml без такта, документы без имён и чисел test-графов."""

import json
import re
import stat
from pathlib import Path

import pytest
import yaml

from dtllm.tasks.salbp.paths import SPLIT_B_YAML
from dtllm.tasks.salbp.split import pipeline
from dtllm.tasks.salbp.split.layout import Layout

ROOT = Path(__file__).resolve().parents[3]
NEUTRAL = re.compile(r"^t-[0-9a-f]{8,10}$")


def lay(tmp_path):
    return Layout(tmp_path / "pc", tmp_path / "pr", tmp_path / "closed", tmp_path / "ref")


def test_public_ids_stable_private_and_neutral(tmp_path):
    layout = lay(tmp_path)
    ids = pipeline.ensure_public_ids(layout, ["arc83_c3786", "n20_109", "arc83_c4454"])
    assert all(NEUTRAL.match(v) for v in ids.values()) and len(set(ids.values())) == 3
    assert not any("_c" in v or "arc" in v or "3786" in v for v in ids.values())
    assert stat.S_IMODE(layout.public_ids_path.stat().st_mode) == 0o600 and stat.S_IMODE(layout.closed.stat().st_mode) == 0o700
    again = pipeline.ensure_public_ids(layout, ["arc83_c3786", "n20_109", "arc83_c4454"])
    assert again == ids                                           # идемпотентно
    more = pipeline.ensure_public_ids(layout, ["arc83_c3786", "hahn_c2004"])
    assert more["arc83_c3786"] == ids["arc83_c3786"] and NEUTRAL.match(more["hahn_c2004"])   # старые записи не меняются
    doc = json.loads(layout.public_ids_path.read_text())
    assert set(doc["ids"]) == {"arc83_c3786", "n20_109", "arc83_c4454", "hahn_c2004"} and len(doc["salt"]) == 32


def test_rekey_split_yaml_keeps_everything_else(tmp_path):
    layout = lay(tmp_path)
    doc = {"version": 1, "manifest_sha256": "ab" * 32, "parts": {"test": ["arc83"]},
           "units": {"arc83_c3786": {"part": "test", "graph": "arc83", "set": "scholl1993", "band": ">60"},
                     "gunther_c41": {"part": "tune", "graph": "gunther", "set": "scholl1993", "cycle_time": 41}}}
    path = tmp_path / "split.yaml"
    path.write_text(yaml.dump(doc, allow_unicode=True, sort_keys=False))
    assert pipeline.rekey_split_yaml(layout, path) == {"renamed": 1}
    new = yaml.safe_load(path.read_text())
    keys = list(new["units"])
    assert "gunther_c41" in keys and not any("arc83" in k for k in keys) and sum(bool(NEUTRAL.match(k)) for k in keys) == 1
    assert new["manifest_sha256"] == doc["manifest_sha256"] and new["parts"] == doc["parts"]
    test_key = next(k for k in keys if NEUTRAL.match(k))
    assert new["units"][test_key] == doc["units"]["arc83_c3786"] and "cycle_time" not in new["units"][test_key]
    assert pipeline.rekey_split_yaml(layout, path) == {"renamed": 0}   # повтор ничего не меняет
    assert yaml.safe_load(path.read_text()) == new


def test_finalize_writes_neutral_test_keys(world):
    doc = yaml.safe_load(world.split_yaml.read_text())
    test = {k: v for k, v in doc["units"].items() if v["part"] == "test"}
    assert len(test) == 2 and all(NEUTRAL.match(k) for k in test)
    assert all(set(v) == {"part", "graph", "set", "band"} for v in test.values())    # ни такта, ни m*, ни признака трудности
    assert all(not NEUTRAL.match(k) for k, v in doc["units"].items() if v["part"] != "test")
    text = world.split_yaml.read_text()
    assert "mitchell_c14" not in text and "n20_2:" not in text and "_c14" not in text
    mapping = json.loads(world.ctx.layout.public_ids_path.read_text())["ids"]
    assert set(mapping) == {"mitchell_c14", "n20_2"} and set(mapping.values()) == set(test)


@pytest.mark.skipif(not SPLIT_B_YAML.exists(), reason="нет experiments/salbp/split_B.yaml")
def test_real_public_split_has_neutral_test_keys():
    doc = yaml.safe_load(SPLIT_B_YAML.read_text(encoding="utf-8"))
    test = {k: v for k, v in doc["units"].items() if v["part"] == "test"}
    assert test and all(NEUTRAL.match(k) for k in test)
    assert all(set(v) == {"part", "graph", "set", "band"} for v in test.values())
    assert not any(re.search(r"_c\d", k) for k, v in doc["units"].items() if v["part"] == "test")
    assert doc["manifest_sha256"] and len(doc["copies_public"]) == 2 and "test" not in doc["copies_public"]


@pytest.mark.skipif(not SPLIT_B_YAML.exists(), reason="нет experiments/salbp/split_B.yaml")
def test_docs_do_not_name_test_graphs():
    """В документах B нет имён test-графов (по публичному списку частей), нет их тактов и чисел по test."""
    doc = yaml.safe_load(SPLIT_B_YAML.read_text(encoding="utf-8"))
    names = doc["parts"]["test"]
    assert len(names) == 14
    for rel in ("docs/family_B.md", "experiments/salbp/README.md"):
        text = (ROOT / rel).read_text(encoding="utf-8").lower()
        for g in names:
            for variant in {g, g.replace("_", "-"), g.replace("_", " ")}:
                assert variant.lower() not in text, (rel, g)
