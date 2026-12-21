"""Волна копий A-v2: свежие копии test в <closed>/v2/, файлы A-v1 не затрагиваются, id и seed-ы не пересекаются.

Пайплайн проверяется в изолированных каталогах (цепь 05, лимит 30 с). Проверки по реальной закрытой папке v2
(если она есть) читают только агрегаты и множества id, чисел по отдельным test-единицам не печатают.
"""

import hashlib
import importlib
import json
from pathlib import Path

import pytest
import yaml

from dtllm.tasks.gsm.exact.milp import solve
from dtllm.tasks.gsm.canon.load import load_chain
from dtllm.tasks.gsm.paths import REPO_ROOT
from dtllm.tasks.gsm.runs.plan import PlanError, load_plan, parse_plan
from dtllm.tasks.gsm.runs.prepare import plan_grid
from dtllm.tasks.gsm.split import pipeline
from dtllm.tasks.gsm.split.assign import SPLIT_SEED, Assignment
from dtllm.tasks.gsm.split.layout import Layout, slot_key

# Файлы A-v1 заморожены: их хэши зафиксированы (2026-12-21, до появления волны v2).
V1_FILE_HASHES = {
    "experiments/gsm/split_A.yaml": "28978810983b631fb4355180e31f2942bd8dc7d05ac87c253a28ddb68faceb80",
    "experiments/gsm/plan_test_A_v1.yaml": "d7575a2ba293db6f1e79775b50fa792c57b86323df1d71812e485118b759edb4",
    "docs/preregistration_A.md": "fad2f0c273ca51a9601c5da3bb4cf62bb820a05b316342323cadb273fc6b58aa",
    "src/dtllm/tasks/gsm/prompts/agent_shell_v2.txt": "f30d2f2ef17a3e6faae1e94b9754bd494006ce96bc870e548f60da909ec88a1f",
}
PLAN_V2 = REPO_ROOT / "experiments" / "gsm" / "plan_test_A_v2.yaml"
SPLIT_V2 = REPO_ROOT / "experiments" / "gsm" / "split_A_v2.yaml"


def _tree_hashes(root: Path) -> dict[str, str]:
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


def test_v1_public_files_unchanged():
    for rel, digest in V1_FILE_HASHES.items():
        assert hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest() == digest, rel


def test_layout_wave_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("DTLLM_CLOSED_DIR", str(tmp_path / "closed"))
    v1, v2 = Layout.for_wave("v1", tmp_path / "d"), Layout.for_wave("v2", tmp_path / "d")
    assert v1.closed == tmp_path / "closed" and v1.wave == "v1"
    assert v2.closed == tmp_path / "closed" / "v2" and v2.wave == "v2"
    assert v2.canon_path("test", "cpx").parents[1] == v2.closed
    assert tmp_path / "d" not in v2.canon_path("test", "cpx").parents
    assert tmp_path / "d" not in v2.ref_path("test", "corrected", "cpx").parents
    assert v2.seeds_path == v2.closed / "seeds.json"
    for part in ("tune", "validation", "control"):   # открытые части в волне v2 недоступны
        for call in (lambda: v2.canon_dir(part), lambda: v2.slots_dir(part), lambda: v2.ref_path(part, "moncayo", "x")):
            with pytest.raises(ValueError):
                call()
    assert v1.canon_dir("tune") == tmp_path / "d" / "canon" / "A_perturbed"   # поведение A-v1 прежнее
    with pytest.raises(ValueError):
        Layout.for_wave("v3")


def test_plan_wave_key():
    base = "version: 1\nitems:\n  - part: %s\n    units: copies\n    variants: [V3]\n    agent_models: [haiku]\n    budget_k: 30\n"
    assert parse_plan(base % "test").wave == "v1"
    assert parse_plan("wave: v2\n" + base % "test").wave == "v2"
    with pytest.raises(PlanError):
        parse_plan("wave: v2\n" + base % "tune")
    with pytest.raises(PlanError):
        parse_plan("wave: v9\n" + base % "test")


@pytest.fixture()
def wave_env(tmp_path, monkeypatch):
    """Каталоги: derived с эталоном оригинала 05, «A-v1» закрытая папка с копией test, волна v2 внутри."""
    monkeypatch.setenv("DTLLM_CLOSED_DIR", str(tmp_path / "closed"))
    v1 = Layout.for_wave("v1", tmp_path / "derived")
    v2 = Layout.for_wave("v2", tmp_path / "derived")
    r = solve(load_chain("05"), "moncayo", 60)
    p = v1.originals_ref / "exact" / "moncayo" / "chain_05.json"
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps({"S": r.S, "SI": r.SI}))
    (v1.originals_ref / "exact_summary.csv").write_text("chain,n_stages,h2_selected\n05,%d,False\n" % len(load_chain("05").stages))
    return v1, v2


def _job(lay, k, base_seed, forbidden=()):
    return {"part": "test", "parent": "05", "k": k, "key": slot_key("test", "05", k), "base_seed": base_seed,
            "derived": str(lay.derived), "closed": str(lay.closed), "time_limit": 30.0, "max_attempts": 6,
            "wave": lay.wave, "forbidden_ids": list(forbidden)}


def test_wave_v2_pipeline_does_not_touch_v1_and_ids_disjoint(wave_env):
    v1, v2 = wave_env
    # другие тесты перезагружают модули dtllm: для процессов-исполнителей берём актуальный модуль
    pipeline = importlib.import_module("dtllm.tasks.gsm.split.pipeline")
    assert pipeline.run_slot(_job(v1, 0, 987654))["ok"]
    v1_slot = json.loads(v1.slot_path("test", "test_05_0").read_text())
    a = Assignment({"tune": [], "validation": [], "control": [], "test": ["05"]}, SPLIT_SEED, 0)
    v1.seeds_path.write_text(json.dumps({"test_05_0": 987654}))
    (v1.closed / "manifest.json").write_text(json.dumps({
        "parts": a.parts, "copies": {v1_slot["copy_id"]: {"part": "test", "parent_chain": "05", "k": 0}}}))
    before = _tree_hashes(v1.closed) | {"derived/" + k: v for k, v in _tree_hashes(v1.derived).items()}
    before_v1_only = {k: v for k, v in before.items()}

    assert pipeline.run_copies(v2, a, workers=1, time_limit=30.0) == 0
    assert pipeline.run_references(v2, a, workers=1, time_limit=30.0) == 0
    agg = pipeline.build_summaries(v2, a)
    assert list(agg) == ["test"] and agg["test"]["copies"] == 3 and agg["test"]["optimal_moncayo"] == 3
    split_v2 = v2.derived / "split_A_v2.yaml"
    digest = pipeline.finalize(v2, a, split_yaml=split_v2)
    with pytest.raises(ValueError):   # файл A-v1 волна v2 писать не может
        pipeline.finalize(v2, a, split_yaml=pipeline.SPLIT_YAML)

    # файлы A-v1 (закрытая папка и derived) не изменились; новые файлы только внутри v2/
    after = _tree_hashes(v1.closed)
    for k, v in before_v1_only.items():
        if k.startswith("derived/"):
            assert _tree_hashes(v1.derived)[k[len("derived/"):]] == v, k
        else:
            assert after[k] == v, k
    new_files = set(after) - {k for k in before_v1_only if not k.startswith("derived/")}
    assert new_files and all(f.startswith("v2/") for f in new_files)
    # публичной сводки A-v1 нет, никаких открытых копий и test-данных в derived
    assert not (v1.originals_ref / "perturbed_summary.csv").exists()
    assert not v1.public_canon.exists()

    # id и seed-ы не пересекаются с A-v1
    v2_slots = [json.loads(v2.slot_path("test", f"test_05_{k}").read_text()) for k in range(3)]
    v2_ids = {s["copy_id"] for s in v2_slots}
    assert len(v2_ids) == 3 and not v2_ids & {v1_slot["copy_id"]}
    assert 987654 not in {s["base_seed"] for s in v2_slots}
    assert {s["seed"] for s in v2_slots}.isdisjoint({v1_slot["seed"]})
    seeds = json.loads(v2.seeds_path.read_text())
    assert len(seeds) == 3 and 987654 not in seeds.values() and (v2.seeds_path.stat().st_mode & 0o777) == 0o600
    assert (v2.closed.stat().st_mode & 0o777) == 0o700

    manifest = json.loads((v2.closed / "manifest.json").read_text())
    assert manifest["wave"] == "v2" and len(manifest["copies"]) == 3 and set(manifest["originals_sha256"]) == {"05"}
    assert manifest["v1_manifest_sha256"] == hashlib.sha256((v1.closed / "manifest.json").read_bytes()).hexdigest()
    doc = yaml.safe_load(split_v2.read_text(encoding="utf-8"))
    assert doc["manifest_sha256"] == digest and doc["wave"] == "v2" and not doc["copies_public"]
    assert doc["test_copies"]["total"] == 3
    text = split_v2.read_text(encoding="utf-8")
    assert "digital_twin_closed" not in text
    for s in v2_slots:
        assert s["copy_id"] not in text and str(s["seed"]) not in text and str(s["base_seed"]) not in text


def test_forbidden_copy_id_is_skipped(wave_env):
    v1, v2 = wave_env
    pipeline.run_slot(_job(v1, 0, 424242))
    first = json.loads(v1.slot_path("test", "test_05_0").read_text())["copy_id"]
    # тот же базовый seed в волне v2, но id первой попытки запрещён: берётся другая попытка
    assert pipeline.run_slot(_job(v2, 0, 424242, forbidden=[first]))["ok"]
    got = json.loads(v2.slot_path("test", "test_05_0").read_text())
    assert got["copy_id"] != first
    assert pipeline.run_slot(_job(v2, 1, 424242))["ok"]   # без запрета совпадает с v1 при том же seed
    assert json.loads(v2.slot_path("test", "test_05_1").read_text())["copy_id"] == first


def test_private_seeds_avoid_v1(wave_env, monkeypatch):
    v1, v2 = wave_env
    v1.closed.mkdir(parents=True, exist_ok=True)
    v1.seeds_path.write_text(json.dumps({"test_05_0": 777}))
    it = iter([777, 777, 888])
    monkeypatch.setattr(pipeline.secrets, "randbits", lambda bits: next(it))
    seeds = pipeline.load_private_seeds(v2, [{"part": "test", "key": "test_05_0"}])
    assert seeds == {"test_05_0": 888}


# ---------- реальные файлы волны v2 (если подготовлены) ----------

def _real_v2():
    lay = Layout.for_wave("v2")
    if not (lay.closed / "manifest.json").exists() or not SPLIT_V2.exists():
        pytest.skip("волна v2 не подготовлена")
    return lay


def test_real_split_v2_public_file():
    lay = _real_v2()
    doc = yaml.safe_load(SPLIT_V2.read_text(encoding="utf-8"))
    v1 = yaml.safe_load((REPO_ROOT / "experiments/gsm/split_A.yaml").read_text(encoding="utf-8"))
    assert doc["wave"] == "v2" and doc["parts"] == v1["parts"] and doc["test_copies"]["total"] == 60
    assert doc["manifest_sha256"] == hashlib.sha256((lay.closed / "manifest.json").read_bytes()).hexdigest()
    assert not doc["copies_public"]
    text = SPLIT_V2.read_text(encoding="utf-8")
    manifest = json.loads((lay.closed / "manifest.json").read_text())
    seeds = json.loads(lay.seeds_path.read_text())
    assert "digital_twin_closed" not in text
    assert not any(cid in text for cid in manifest["copies"]) and not any(str(s) in text for s in seeds.values())


def test_real_v2_disjoint_from_v1_and_layout():
    lay = _real_v2()
    m2 = json.loads((lay.closed / "manifest.json").read_text())
    m1 = json.loads((lay.closed.parent / "manifest.json").read_text())
    assert len(m2["copies"]) == 60 and set(m2["copies"]).isdisjoint(m1["copies"])
    assert {c["parent_chain"] for c in m2["copies"].values()} == set(m2["parts"]["test"]) and m2["parts"] == m1["parts"]
    s1 = set(json.loads((lay.closed.parent / "seeds.json").read_text()).values())
    s2 = set(json.loads(lay.seeds_path.read_text()).values())
    assert len(s2) == 60 and s1.isdisjoint(s2)
    assert (lay.seeds_path.stat().st_mode & 0o777) == 0o600
    for cid in m2["copies"]:   # каноны и эталоны только в закрытой папке v2
        assert lay.canon_path("test", cid).parent == lay.closed / "canon" and lay.canon_path("test", cid).exists()
        for model in ("moncayo", "corrected"):
            assert lay.ref_path("test", model, cid).exists()
    for c in m2["copies"]:
        assert not (REPO_ROOT / "derived" / "canon" / "A_perturbed" / f"{c}.yaml").exists()
        assert not list((REPO_ROOT / "derived" / "reference" / "A" / "exact_perturbed").rglob(f"{c}.json"))


def test_real_plan_v2_dry_run():
    lay = _real_v2()
    plan = load_plan(PLAN_V2)
    assert plan.wave == "v2" and plan.template == "agent_shell_v4" and plan.audit_rule == "v3" and plan.is_test
    grid = plan_grid(plan)
    assert grid["units_total"] == 180 and grid["test"] is True      # 60 копий в каждом из трёх пунктов
    assert grid["missing_canon_files"] == 0 and grid["test_canons_outside_closed"] == 0
    assert grid["episodes_total"] == (60 + grid["h2_selected_units"] // 3) * 2 * 2 * 2      # h2 считается по трём пунктам; две модели агента, два повтора, два режима
    cells = [c for c in grid["cells"] if c.get("variant")]
    assert all(c["part"] == "test" and c["variant"] == "V3" and c["k"] == 30 and c["repeats"] == 2 for c in cells)
    assert {c["cost_info"] for c in cells} == {"hidden", "form"} and grid["episodes_total"] == 768
    assert {c["agent_model"] for c in cells} == {"haiku", "sonnet"}
    manifest = json.loads((lay.closed / "manifest.json").read_text())
    text = json.dumps(grid)
    assert str(lay.closed) not in text and not any(cid in text for cid in manifest["copies"])
