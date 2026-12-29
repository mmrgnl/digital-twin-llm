"""Волна v2 семейства C: новые задачи test в <closed C>/v2/, файлы и поведение волны v1 не меняются.

Всё на искусственном мире во временной папке; настоящая закрытая папка не читается.
"""

import hashlib
import json
import re
from pathlib import Path

import pytest
import yaml

from dtllm.core.episodes.protocol import request
from dtllm.tasks.ihtc import analysis_report
from dtllm.tasks.ihtc.paths import SPLIT_C_V2_YAML
from dtllm.tasks.ihtc.runs import audit as audit_mod
from dtllm.tasks.ihtc.runs import collect as collect_mod
from dtllm.tasks.ihtc.runs.baselines import run_baselines
from dtllm.tasks.ihtc.runs.episode_stats import build_stats
from dtllm.tasks.ihtc.runs.plan import PlanError, load_plan, parse_plan
from dtllm.tasks.ihtc.runs.prepare import plan_grid, prepare
from dtllm.tasks.ihtc.runs.units import RunContext, list_run_units
from dtllm.tasks.ihtc.split import __main__ as split_cli
from dtllm.tasks.ihtc.split import pipeline
from dtllm.tasks.ihtc.split.layout import CELLS, WAVE_QUOTAS, Layout, cell_quota, sha256_file

from .conftest import needs_validator
from .test_runs_c3 import PLAN, ROOT, WRAP, _call, _evaluate, _transcript, _tune_dir, daemon  # noqa: F401 (фикстура daemon)
from .world import changes_to

PLAN_V2 = ROOT / "experiments" / "ihtc" / "plan_test_C_v2.yaml"
QUOTAS_V1 = {"tune": 1, "validation": 1, "test": 1}
QUOTAS_V2 = {"test": 2}
# файлы волны v1 заморожены вместе с каркасом C-v1
V1_FILE_HASHES = {
    "experiments/ihtc/split_C.yaml": "0ffe4c3ae41149c317c2e40e9f67ddab261a0f6b5e804fee0789345c8ec648b0",
    "experiments/ihtc/plan_test_C.yaml": "c99e058112a4761024058a49b16ad71bd5f6fa52c3a654afa0e1845b03152008",
    "src/dtllm/tasks/ihtc/prompts/agent_shell_c2.txt": "cc5f7364470e9cbae67af9d99bfbabb354bf64fb2a393908aa820b15fb16f86e",
}


def _tree(root: Path, skip: Path) -> dict[str, str]:
    return {str(p.relative_to(root)): sha256_file(p) for p in sorted(root.rglob("*"))
            if p.is_file() and skip not in p.parents}


def test_v1_files_unchanged():
    for rel, digest in V1_FILE_HASHES.items():
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == digest, rel


def test_layout_and_context(tmp_path, monkeypatch):
    monkeypatch.setenv("DTLLM_CLOSED_DIR_C", str(tmp_path / "closed"))
    v1 = Layout.default()
    v2 = v1.for_wave("v2")
    assert v1.wave == "v1" and v1.for_wave("v1") is v1 and v2.for_wave("v2") is v2
    assert v2.closed == tmp_path / "closed" / "v2" and v2.base() == v1
    assert v2.canon_path("test", "t-x").parents[1] == v2.closed and v2.ref_path("test", "t-x").parents[1] == v2.closed
    for part in ("tune", "validation"):
        for call in (lambda: v2.canon_path(part, "x"), lambda: v2.ref_path(part, "x"),
                     lambda: v2.candidate_path(part, 0, 0)):
            with pytest.raises(ValueError):
                call()
    for bad in (lambda: v1.for_wave("v3"), lambda: v2.for_wave("v1")):
        with pytest.raises(ValueError):
            bad()
    ctx = RunContext.default()
    assert ctx.for_wave("v1") is ctx and ctx.for_wave("v2").split_yaml == SPLIT_C_V2_YAML
    assert ctx.for_wave("v2").for_wave("v2").layout == v2
    assert [cell_quota("test", c, WAVE_QUOTAS["v2"]) for c in range(len(CELLS))] == [5] * 12
    assert not (tmp_path / "closed").exists()


def test_plan_wave_key():
    base = "version: 1\n%sitems:\n  - {part: %s, budget_k: 5, agent_models: [a]}\n"
    assert parse_plan(base % ("", "test")).wave == "v1"
    assert parse_plan(base % ("wave: v2\n", "test")).wave == "v2"
    for text in (base % ("wave: v2\n", "tune"), base % ("wave: v9\n", "test")):
        with pytest.raises(PlanError):
            parse_plan(text)
    v2, v1 = load_plan(PLAN_V2), load_plan(PLAN_V2.with_name("plan_test_C.yaml"))
    assert v2.wave == "v2" and v1.wave == "v1" and (v2.template, v2.audit_rule) == (v1.template, v1.audit_rule)
    a, b = v2.items[0], v1.items[0]
    for key in ("part", "units", "repeats", "budget_k", "baseline_methods", "baseline_seeds",
                "min_evaluations", "batch"):
        assert getattr(a, key) == getattr(b, key), key
    assert list(a.agent_models) == ["opus", "sonnet"]      # решение 2026-12-23: Opus 5.6 вместо Haiku 5.5


def test_cli_wave(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("DTLLM_CLOSED_DIR_C", str(tmp_path / "closed"))
    seen = {}
    monkeypatch.setattr(split_cli, "build", lambda layout, parts, **kw: seen.update(layout=layout, parts=parts))
    assert split_cli.main(["build", "--wave", "v2"]) == 0
    assert seen["parts"] == ("test",) and seen["layout"].closed == tmp_path / "closed" / "v2"
    assert split_cli.main(["build", "--parts", "tune"]) == 0 and seen["layout"].closed == tmp_path / "closed"
    with pytest.raises(SystemExit):
        split_cli.main(["build", "--wave", "v2", "--parts", "tune"])
    with pytest.raises(SystemExit):
        split_cli.main(["build"])


@pytest.fixture(scope="module")
def waves(tmp_path_factory):
    """Маленькое разбиение v1 настоящим пайплайном и волна v2 поверх него."""
    root = tmp_path_factory.mktemp("wavesC")
    v1 = Layout(root / "canon", root / "ref", root / "closed")
    pipeline.build(v1, ("tune", "validation", "test"), parallel=1, quotas=QUOTAS_V1)
    split_yaml = root / "split_C.yaml"
    pipeline.finalize(v1, split_yaml=split_yaml, quotas=QUOTAS_V1)
    before = _tree(root, root / "closed" / "v2"), split_yaml.read_bytes()
    v2 = v1.for_wave("v2")
    pipeline.build(v2, ("test",), parallel=1, quotas=QUOTAS_V2)
    split_v2 = root / "split_C_v2.yaml"
    digest = pipeline.finalize(v2, split_yaml=split_v2, quotas=QUOTAS_V2)
    assert (_tree(root, root / "closed" / "v2"), split_yaml.read_bytes()) == (
        before[0] | {"split_C_v2.yaml": sha256_file(split_v2)}, before[1])
    return root, v1, v2, split_yaml, split_v2, digest


@needs_validator
def test_wave_split(waves, capsys):
    root, v1, v2, split_yaml, split_v2, digest = waves
    doc = yaml.safe_load(split_v2.read_text())
    assert set(doc) == {"version", "wave", "date", "family", "rules", "parts", "rejected", "manifest_sha256"}
    assert doc["manifest_sha256"] == digest == sha256_file(v2.manifest_path)
    assert doc["parts"]["test"]["units"] == 2 and set(doc["parts"]) == {"test"}
    assert oct(v2.closed.stat().st_mode & 0o777) == "0o700"
    ctx = RunContext(v1, root / "derived", split_yaml).for_wave("v2")
    units = list_run_units("test", ctx)
    assert ctx.split_yaml == split_v2 and len(units) == 2
    public = split_v2.read_text()
    for unit in units:
        record = json.loads(unit.reference_path.read_text())
        assert v2.closed in unit.canon_path.parents
        assert unit.unit_id not in public and str(record["seed"]) not in public
    hashes = {json.loads(u.reference_path.read_text())["data_sha256"] for u in units}
    assert not hashes & pipeline.previous_hashes(v2) and len(pipeline.previous_hashes(v2)) == 3
    result = pipeline.verify(v2, split_yaml=split_v2, parallel=1)
    assert result["manifest_sha256_ok"] and result["duplicates"] == result["duplicates_with_previous"] == 0
    assert result["parts"] == {"test": {"units": 2, "bad_files": 0, "failed": {}}}
    assert "duplicates_with_previous" not in pipeline.verify(v1, split_yaml=split_yaml, parallel=1)
    with pytest.raises(RuntimeError, match="один раз"):
        pipeline.build(v2, ("test",), parallel=1, quotas=QUOTAS_V2)
    with pytest.raises(RuntimeError, match="только части"):
        pipeline.build(v2, ("tune",), parallel=1, quotas=QUOTAS_V2)


def test_previous_parts_required(tmp_path):
    v2 = Layout(tmp_path / "c", tmp_path / "r", tmp_path / "closed").for_wave("v2")
    with pytest.raises(RuntimeError, match="манифеста"):
        pipeline.previous_hashes(v2)


@needs_validator
def test_full_chain_goes_to_wave_dir(waves, daemon, capsys):  # noqa: F811
    root, v1, v2, split_yaml, split_v2, _ = waves
    ctx = RunContext(v1, root / "derived", split_yaml)      # как RunContext.default(): волна из плана и манифеста
    plan = parse_plan("wave: v2\n" + PLAN.format(part="test", repeats=1))
    closed_before = _tree(v1.closed, v2.closed)
    grid = plan_grid(plan, ctx)
    assert grid["wave"] == "v2" and grid["episodes_total"] == 2 and grid["test_canons_outside_closed"] == 0
    manifest = prepare(plan, "w2", ctx=ctx, socket=daemon, lazy=True)
    public, private = ctx.run_dir("w2"), v2.closed / "runs" / "w2"
    assert manifest["wave"] == "v2" and manifest["split_sha256"] == sha256_file(split_v2)
    priv = json.loads((private / "episodes_private.json").read_text())["episodes"]
    units = {u.unit_id: u for u in list_run_units("test", ctx.for_wave("v2"))}
    assert {e["unit"] for e in priv} == set(units)
    token = manifest["episodes"][0]["token"]
    assert _evaluate(daemon, token, changes_to(units[priv[0]["unit"]]))[1]["feasible"]
    assert _call(daemon, token, "submit", '{"solution_id":"sol1"}')[0] == 0
    for e in manifest["episodes"]:
        request(daemon, {"op": "close", "token": e["token"]}, timeout=30)
    tdir = root / "transcripts"
    tdir.mkdir()
    for i, e in enumerate(manifest["episodes"]):
        _transcript(tdir / f"agent-{i}.jsonl", e["token"], f"{WRAP} {e['token']} tools")
    assert audit_mod.main(["--transcripts", str(tdir), "--run-id", "w2", "--call-prefix", WRAP], ctx=ctx) == 0
    assert collect_mod.main(["--run-id", "w2"], ctx=ctx) == 0
    run_baselines(plan, "w2", ctx=ctx, tune_dir=_tune_dir(root / "tune_k4"))
    assert len(build_stats("w2", tdir, ctx=ctx)[0]) == 2
    assert analysis_report.main(["--run-id", "w2"], ctx=ctx) == 0
    for name in ("audit.json", "records.jsonl", "baseline_records.jsonl", "episode_stats.json", "analysis.md"):
        assert (private / name).exists(), name
    assert _tree(v1.closed, v2.closed) == closed_before       # в закрытой папке v1 ничего не появилось
    blob = "\n".join(p.read_text(errors="ignore") for p in public.rglob("*") if p.is_file())
    assert str(v2.closed) not in blob and not re.search(r"t-[0-9a-f]{10}", blob) and '"cost"' not in blob
    printed = capsys.readouterr().out
    assert "%" not in printed and not re.search(r"t-[0-9a-f]{10}", printed)
