"""Разбиение 38 цепей, пайплайн копий в изолированных каталогах, изоляция агентских модулей."""

import ast
import json
from pathlib import Path

import pytest
import yaml

from dtllm.tasks.gsm.canon.load import load_chain, load_chain_file
from dtllm.tasks.gsm.exact.milp import solve
from dtllm.tasks.gsm.paths import CANON_A_DIR, REPO_ROOT
from dtllm.tasks.gsm.perturb import PerturbParams
from dtllm.tasks.gsm.split import (
    BAND_NAMES, CONTROL, COPIES_PER_CHAIN, FORCED_TUNE, MIN_TEST_H2, PARTS, QUOTAS, SPLIT_SEED, SplitError,
    assign, size_band,
)
from dtllm.tasks.gsm.split import pipeline
from dtllm.tasks.gsm.split.layout import Layout, load_original_dict, slot_key

SPLIT_YAML = REPO_ROOT / "experiments" / "gsm" / "split_A.yaml"
SUMMARY = REPO_ROOT / "derived" / "reference" / "A" / "exact_summary.csv"


def synthetic():
    ids = [f"{i:02d}" for i in range(1, 39)]
    sizes = [8, 13, 17, 22, 27, 28, 38, 40, 49, 58, 68, 88, 108, 116, 133, 145, 152, 154, 156, 156, 186, 253,
             271, 334, 409, 468, 482, 577, 617, 626, 706, 844, 976, 1206, 1386, 1451, 1479, 2025]
    n = dict(zip(ids, sizes))
    h2 = {c: c in {"03", "07", "09", "10", "11", "12", "20", "23", "25", "26", "30", "33", "34", "36", "37"}
          for c in ids}
    return n, h2


def check_rules(a, n, h2):
    parts = a.parts
    everything = sorted(c for p in PARTS for c in parts[p])
    assert everything == sorted(n) and len(everything) == 38 and len(set(everything)) == 38
    assert set(FORCED_TUNE) <= set(parts["tune"])
    assert set(CONTROL) == set(parts["control"])
    assert not set(CONTROL) & set(parts["test"])
    assert len(parts["tune"]) == 4 + QUOTAS["tune"]
    assert len(parts["validation"]) == QUOTAS["validation"] and len(parts["test"]) == QUOTAS["test"]
    assert sum(h2[c] for c in parts["test"]) >= MIN_TEST_H2
    assert {size_band(n[c]) for c in parts["test"]} == set(BAND_NAMES)


def test_size_bands():
    got = [size_band(x) for x in (1, 60, 61, 200, 201, 700, 701)]
    assert got == ["<=60", "<=60", "61-200", "61-200", "201-700", "201-700", ">700"]


def test_assign_rules_and_determinism_synthetic():
    n, h2 = synthetic()
    a = assign(n, h2)
    check_rules(a, n, h2)
    assert a == assign(n, h2) and a.seed == SPLIT_SEED
    b = assign(n, h2, seed=SPLIT_SEED + 1)
    check_rules(b, n, h2)
    assert a.parts != b.parts


def test_assign_impossible_raises():
    n, h2 = synthetic()
    with pytest.raises(SplitError):
        assign(n, {c: False for c in h2}, max_draws=20)  # test без h2_selected не соберётся


def test_slots_count():
    n, h2 = synthetic()
    a = assign(n, h2)
    slots = pipeline.list_slots(a)
    assert len(slots) == 8 * 2 + 8 * 2 + 2 * 1 + 20 * 3 == 94
    for part, k in COPIES_PER_CHAIN.items():
        assert sum(s["part"] == part for s in slots) == len(a.parts[part]) * k
    assert len({s["key"] for s in slots}) == 94


def test_public_seeds_deterministic_and_distinct():
    seeds = {pipeline.public_base_seed(p, c, k) for p in ("tune", "validation") for c in ("05", "06") for k in (0, 1)}
    assert len(seeds) == 8
    assert pipeline.public_base_seed("tune", "05", 0) == pipeline.public_base_seed("tune", "05", 0)


@pytest.mark.skipif(not SUMMARY.exists(), reason="нет derived/reference/A/exact_summary.csv")
def test_real_assignment_matches_public_yaml():
    from dtllm.tasks.gsm.split.layout import load_originals_summary
    n, h2 = load_originals_summary()
    a = assign(n, h2)
    check_rules(a, n, h2)
    if SPLIT_YAML.exists():
        doc = yaml.safe_load(SPLIT_YAML.read_text(encoding="utf-8"))
        assert doc["parts"] == a.parts and doc["public_split_seed"] == SPLIT_SEED
        assert len(doc["manifest_sha256"]) == 64
        # копии лежат в той же части, что оригинал; seed-ов test в публичном файле нет
        assert "test" not in doc["copies_public"]
        for part, by_parent in doc["copies_public"].items():
            assert set(by_parent) <= set(a.parts[part])
            assert all(len(v) == COPIES_PER_CHAIN[part] for v in by_parent.values())
        assert doc["test_copies"]["total"] == 20 * 3
        text = SPLIT_YAML.read_text(encoding="utf-8")
        assert "digital_twin_closed" not in text


# ---------- пайплайн в изолированных каталогах ----------

@pytest.fixture()
def tmp_layout(tmp_path):
    lay = Layout(tmp_path / "derived", tmp_path / "closed")
    r = solve(load_chain("05"), "moncayo", 60)
    p = lay.originals_ref / "exact" / "moncayo" / "chain_05.json"
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps({"S": r.S, "SI": r.SI}))
    return lay


def _job(lay, part, k=0):
    return {"part": part, "parent": "05", "k": k, "key": slot_key(part, "05", k), "base_seed": (1234 if part != "test" else 987654) + k,
            "derived": str(lay.derived), "closed": str(lay.closed), "time_limit": 30.0, "max_attempts": 6}


def test_run_slot_public_and_test_isolated_locations(tmp_layout):
    lay = tmp_layout
    pub = pipeline.run_slot(_job(lay, "tune"))
    tst = pipeline.run_slot(_job(lay, "test"))
    assert pub["ok"] and tst["ok"]
    pub_slot = json.loads(lay.slot_path("tune", "tune_05_0").read_text())
    tst_slot = json.loads(lay.slot_path("test", "test_05_0").read_text())
    # открытая копия воспроизводима по публичному seed
    chain = load_chain_file(lay.canon_path("tune", pub_slot["copy_id"]))
    assert chain.source["parent_chain"] == "05"
    from dtllm.tasks.gsm.perturb import perturb_chain_full
    from dtllm.tasks.gsm.canon.convert import dump_chain
    data, rename = perturb_chain_full(load_original_dict("05"), pub_slot["seed"], PerturbParams())
    assert dump_chain(data) == lay.canon_path("tune", pub_slot["copy_id"]).read_text()
    assert rename == pub_slot["rename"]
    # test: ничего test-овского в открытом дереве
    assert lay.canon_path("test", tst_slot["copy_id"]).exists()
    assert not (lay.public_canon / f"{tst_slot['copy_id']}.yaml").exists()
    assert not list(lay.public_ref.rglob(f"{tst_slot['copy_id']}.json"))
    for f in lay.derived.rglob("*"):
        if f.is_file():
            assert tst_slot["copy_id"] not in f.read_text(errors="ignore")
            assert str(tst_slot["seed"]) not in f.read_text(errors="ignore")
    # принятая копия записана с уровнем фильтра и журналом попыток
    assert pub_slot["filter_level"] in ("full", "relaxed") and pub_slot["attempts_total"] == len(pub_slot["attempts"])
    assert pub_slot["accepted_attempt"] < pub_slot["attempts_total"]


def test_pipeline_references_summary_manifest(tmp_layout):
    lay = tmp_layout
    a_parts = {"tune": ["05"], "validation": [], "control": [], "test": []}
    from dtllm.tasks.gsm.split.assign import Assignment
    a = Assignment(a_parts, SPLIT_SEED, 0)
    pipeline.run_slot(_job(lay, "tune", 0))
    pipeline.run_slot(_job(lay, "tune", 1))
    rows_failed = pipeline.run_references(lay, a, workers=1, time_limit=30.0, parts=("tune",))
    assert rows_failed == 0
    agg = pipeline.build_summaries(lay, a)
    assert agg["tune"]["copies"] == 2 and agg["tune"]["optimal_moncayo"] == 2 and agg["tune"]["optimal_corrected"] == 2
    csv_text = (lay.originals_ref / "perturbed_summary.csv").read_text()
    assert "level_cost_corrected" in csv_text and csv_text.count("\n") == 3
    assert (lay.closed / "test_summary.csv").exists()
    manifest = pipeline.build_manifest(lay, a)
    assert len(manifest["copies"]) == 2 and manifest["originals_sha256"]["05"]
    assert all(len(v["sha256"]) == 64 for v in manifest["copies"].values())


# ---------- изоляция агентских модулей ----------

SRC = REPO_ROOT / "src" / "dtllm"
AGENT_FILES = (
    [p for p in (SRC / "core").rglob("*.py") if p.name != "paths.py"]
    + [SRC / "tasks" / "gsm" / n for n in ("environment.py", "baselines.py", "agent_cli.py")]
    + list((SRC / "tasks" / "gsm" / "mcp_server").rglob("*.py"))
    + list((SRC / "tasks" / "gsm" / "model").rglob("*.py"))
    + [SRC / "tasks" / "gsm" / "canon" / "load.py"]
)
FORBIDDEN_NAMES = {"closed_dir", "CLOSED_DIR_ENV", "DEFAULT_CLOSED_DIR", "split", "perturb", "analysis"}
FORBIDDEN_STRINGS = ("DTLLM_CLOSED_DIR", "digital_twin_closed", "exact_perturbed", "derived/reference")


def test_agent_modules_do_not_touch_split_perturb_closed():
    assert len(AGENT_FILES) >= 10 and all(p.exists() for p in AGENT_FILES)
    for path in AGENT_FILES:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [part for a in node.names for part in a.name.split(".")]
            elif isinstance(node, ast.ImportFrom):
                names = (node.module or "").split(".") + [a.name for a in node.names]
            elif isinstance(node, ast.Name):
                names = [node.id]
            elif isinstance(node, ast.Attribute):
                names = [node.attr]
            bad = FORBIDDEN_NAMES & set(names)
            assert not bad, f"{path.relative_to(REPO_ROOT)} использует {bad}"
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert not any(s in node.value for s in FORBIDDEN_STRINGS), f"{path.name}: {node.value[:40]}"


def test_split_modules_not_imported_by_agent_modules_transitively():
    """Модули, доступные агенту, не должны вести к split/perturb через собственные импорты tasks.gsm."""
    import importlib
    import sys
    for mod in ("dtllm.tasks.gsm.environment", "dtllm.tasks.gsm.baselines"):
        for k in [k for k in sys.modules if k.startswith("dtllm.tasks.gsm.")]:
            sys.modules.pop(k)
        importlib.import_module(mod)
        loaded = {k for k in sys.modules if k.startswith("dtllm.tasks.gsm.")}
        assert not any(k.startswith(("dtllm.tasks.gsm.split", "dtllm.tasks.gsm.perturb")) for k in loaded), mod
