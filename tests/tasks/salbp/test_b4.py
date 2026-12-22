"""B4: отложенный старт, точные id моделей, аудит со служебным сообщением, отказы на test, чувствительности."""

import json
import re
from pathlib import Path

import pytest

from dtllm.core.episodes.protocol import request
from dtllm.tasks.salbp import analysis_report, diagnostics
from dtllm.tasks.salbp.paths import SPLIT_B_YAML
from dtllm.tasks.salbp.runs import audit as audit_mod
from dtllm.tasks.salbp.runs import baselines as baselines_mod
from dtllm.tasks.salbp.runs import collect as collect_mod
from dtllm.tasks.salbp.runs import prepare as prepare_mod
from dtllm.tasks.salbp.runs import workflow_script as wf
from dtllm.tasks.salbp.runs.plan import PlanError, load_plan, parse_plan
from dtllm.tasks.salbp.runs.units import RunContext

from .test_analysis_b3 import infos6, row, synthetic_runs
from .test_runs_b3 import PLAN_TEST, PLAN_TUNE, TOK, WRAP, _agent_call, _write_transcript

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def ctx_run(world, tmp_path, daemon):
    return RunContext(world.ctx.layout, tmp_path / "derived_b4", world.ctx.split_yaml), daemon


def test_plan_test_B_file():
    plan = load_plan(ROOT / "experiments" / "salbp" / "plan_test_B.yaml")
    it = plan.items[0]
    assert plan.is_test and plan.template == "agent_shell_b1" and plan.audit_rule == "v3"
    assert (it.units, it.variants, it.agent_models, it.repeats, it.budget_k, len(it.baseline_seeds)) == (
        "all", ("V3",), ("haiku", "sonnet"), 2, 30, 3)


def test_prepare_lazy_starts_server_on_first_call(ctx_run):
    ctx, sock = ctx_run
    manifest = prepare_mod.prepare(parse_plan(PLAN_TUNE), "lazyB", ctx=ctx, socket=sock, lazy=True)
    eps = manifest["episodes"]
    run_dir = ctx.derived / "experiments" / "salbp" / "lazyB"
    assert not list((run_dir / "logs").glob("ep[0-9][0-9][0-9][0-9].jsonl"))     # серверы не запущены
    code, _ = _agent_call(sock, eps[0]["token"], "get_summary", "{}")
    assert code == 0 and Path(eps[0]["log"]).exists() and not Path(eps[1]["log"]).exists()
    for e in eps:
        request(sock, {"op": "close", "token": e["token"]}, timeout=30)
    # эпизод, не сделавший ни одного вызова: запись без журнала, неуспех
    collect_mod.collect("lazyB", ctx=ctx)
    rows = {r["episode"]: r for r in collect_mod.load_records(run_dir)}
    silent = rows[eps[1]["episode"]]
    assert silent["calls"] == 0 and silent["cost"] is None and silent["s_h1_success"] == 0 and silent["valid"]


def test_prepare_cli_passes_lazy(monkeypatch):
    seen = {}

    def fake(plan, run_id, **kw):
        seen.update(kw)
        return {"run_id": run_id, "episodes_total": 0, "socket": "s", "prompt_template": "t", "prompt_sha256": "0" * 64}

    monkeypatch.setattr(prepare_mod, "prepare", fake)
    plan = str(ROOT / "experiments" / "salbp" / "plan_pilot_tune_B.yaml")
    assert prepare_mod.main([plan, "--run-id", "x", "--lazy"]) == 0 and seen["lazy"] is True
    assert prepare_mod.main([plan, "--run-id", "x"]) == 0 and seen["lazy"] is False


def test_workflow_script_model_ids(tmp_path):
    ctx = RunContext.default().__class__(None, tmp_path, None)
    run_dir = tmp_path / "experiments" / "salbp" / "m1"
    run_dir.mkdir(parents=True)
    eps = [{"episode": f"ep{i}", "token": f"tok{i}AAAA", "variant": "V3", "agent_model": m, "budget": 30}
           for i, m in enumerate(("haiku", "sonnet"))]
    (run_dir / "episodes.json").write_text(json.dumps({"prompt_template": "agent_shell_b1", "episodes": eps}))
    ids = {"haiku": "claude-haiku-5-5", "sonnet": "claude-sonnet-5-5"}
    path, = wf.generate("m1", tmp_path / "wf", call_prefix=WRAP, ctx=ctx, model_ids=ids)
    js = path.read_text(encoding="utf-8")
    data = json.loads(re.search(r"^const D = (.*)$", js, re.M).group(1))
    assert {e["agent_model"]: e["model_id"] for e in data["episodes"]} == ids
    assert "e.model_id || e.agent_model" in js
    with pytest.raises(ValueError, match="нет моделей"):
        wf.generate("m1", tmp_path / "wf2", call_prefix=WRAP, ctx=ctx, model_ids={"opus": "x"})


def test_audit_matches_token_after_service_message(tmp_path):
    """Перед промптом эпизода среда может поставить служебное сообщение: эпизод сопоставляется."""
    run_dir = tmp_path / "experiments" / "salbp" / "a1"
    run_dir.mkdir(parents=True)
    (run_dir / "episodes.json").write_text(json.dumps({"episodes": [{"episode": "ep0001", "token": TOK}]}))
    tdir = tmp_path / "t"
    tdir.mkdir()
    _write_transcript(tdir / "agent-a.jsonl", "пересланное сообщение основной сессии",
                      [("Bash", {"command": f"{WRAP} {TOK} get_summary '{{}}'"}, ("{}", False))])
    lines = (tdir / "agent-a.jsonl").read_text(encoding="utf-8").splitlines()
    lines.insert(1, json.dumps({"type": "user", "message": {"role": "user", "content": f"Задача {TOK}"}}))
    (tdir / "agent-a.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    report = audit_mod.audit(tdir, "a1", ctx=RunContext(None, tmp_path, None), call_prefix=WRAP)
    assert report["counts"]["episodes_matched"] == 1 and not report["unmatched_transcripts"]
    assert report["counts"]["ok"] == 1


def test_baselines_and_analysis_fail_on_wrong_inputs(ctx_run, monkeypatch, tmp_path, capsys):
    ctx, sock = ctx_run
    plan = parse_plan(PLAN_TEST)
    with pytest.raises(PlanError, match="не подготовлен"):
        baselines_mod.run_baselines(plan, "nope", ctx=ctx)
    assert not (ctx.layout.closed / "runs" / "nope").exists()
    manifest = prepare_mod.prepare(plan, "tB4", ctx=ctx, socket=sock, lazy=True)
    for e in manifest["episodes"]:
        request(sock, {"op": "close", "token": e["token"]}, timeout=30)
    with pytest.raises(PlanError, match="plan_sha256"):
        baselines_mod.run_baselines(parse_plan(PLAN_TEST + "\n# другой\n"), "tB4", ctx=ctx)
    with pytest.raises(ValueError, match="runs.collect"):          # нет записей агентов
        analysis_report.analyze_dir("tB4", ctx)
    collect_mod.collect("tB4", ctx=ctx)
    with pytest.raises(ValueError, match="runs.baselines"):        # нет записей простых методов
        analysis_report.analyze_dir("tB4", ctx)

    # неверная закрытая папка: ненулевой код у CLI
    monkeypatch.setenv("DTLLM_CLOSED_DIR_B", str(tmp_path / "wrong"))
    assert RunContext.default().layout.closed == tmp_path / "wrong"
    path = ROOT / "experiments" / "salbp" / "plan_test_B.yaml"
    assert baselines_mod.main([str(path), "--run-id", "no_such_run_b4"]) == 1
    assert analysis_report.main(["--run-id", "no_such_run_b4"]) == 1
    assert not (tmp_path / "wrong").exists()


def test_subsets_and_refusals():
    infos = infos6()
    for u, i in list(infos.items()):
        orig = i.m_star if i.kind == "original" else i.m_star + 1     # у всех копий m* отличается
        infos[u] = analysis_report.UnitInfo(i.cluster, i.kind, i.n_tasks, i.m_star, i.hard, i.filter_passed,
                                            m_star_original=orig)
    agent, base = synthetic_runs()
    agent.append(row("c0", "agent_V3_haiku", None, repeat=1, calls=0, finished=False))
    res = analysis_report.analyze_run(agent, base, infos, baseline="random_priority")
    assert res["subsets"]["m_star_differs"] == res["subsets"]["m_star_differs"] | {"clusters": 6, "computed": True}
    assert res["subsets"]["m_star_differs"]["methods"]["agent_V3_haiku"]["H1"]["n_clusters"] == 6
    ref = {e["method"]: e for e in res["refusals"]}["agent_V3_haiku"]
    assert ref["no_call"] == 1 and ref["without_no_call"]["H1"]["estimate"] == 1.0
    assert res["confirmatory"]["agent_V3_haiku"]["H1"]["estimate"] < 1.0      # в основном расчёте неуспех
    md = analysis_report.render_markdown(res, "x")
    assert "Чувствительность к памяти" in md and "без единого вызова" in md
    few = analysis_report.analyze_run(*synthetic_runs(), infos6(), baseline="random_priority")
    assert not few["subsets"]["m_star_differs"]["computed"] and "не считается" in analysis_report.render_markdown(few, "x")


def test_diagnostics(world, capsys):
    risk = diagnostics.memory_risk(diagnostics.list_run_units("tune", world.ctx))
    assert risk["copies"] == 4 and 0 <= risk["same_and_above_lb1"] <= risk["same_as_original"] <= 4
    calls = lambda *c: [{"event": "call", "charged": True, "internal_cost": x} for x in c]
    assert diagnostics.bound_stop(calls(6, 5), 5) == {"reached": True, "stopped_at_bound": True,
                                                      "stopped_first_feasible_above": False, "evaluations": 2}
    assert not diagnostics.bound_stop(calls(5, 6), 5)["stopped_at_bound"]
    assert diagnostics.bound_stop(calls(None, 6), 5)["stopped_first_feasible_above"]


@pytest.mark.skipif(not SPLIT_B_YAML.exists(), reason="нет experiments/salbp/split_B.yaml")
def test_memory_prompt_and_prereg_name_no_test_graphs():
    import yaml
    doc = yaml.safe_load(SPLIT_B_YAML.read_text(encoding="utf-8"))
    prompt = diagnostics.memory_prompt()
    assert (ROOT / "experiments" / "salbp" / "memory_check_tune.txt").read_text(encoding="utf-8") == prompt
    assert "m*" not in prompt and len(re.findall(r"^\d+\. ", prompt, re.M)) == 9
    for rel in ("experiments/salbp/memory_check_tune.txt", "experiments/salbp/plan_test_B.yaml",
                "docs/preregistration_B.md"):
        text = (ROOT / rel).read_text(encoding="utf-8").lower()
        for g in doc["parts"]["test"]:
            assert g.lower() not in text, (rel, g)


@pytest.mark.parametrize("family", ["salbp", "gsm"])
def test_audit_without_matched_transcripts_fails(family, monkeypatch, tmp_path, capsys):
    """Пустой или чужой каталог транскриптов: ненулевой код, а не «нарушений нет»."""
    import importlib

    mod = importlib.import_module(f"dtllm.tasks.{family}.runs.audit")
    counts = {"invalid_data_access": 0, "form_only": 0, "ok": 0}
    argv = ["--transcripts", str(tmp_path), "--run-id", "x"]
    for transcripts, unmatched, code in (([], [], 1), ([{}], ["a"], 1), ([{}, {}], ["a"], 0)):
        report = {"counts": counts, "transcripts": transcripts, "unmatched_transcripts": unmatched,
                  "episodes_without_transcript": ["ep0001"], "invalid_tokens": {}, "form_tokens": {}}
        monkeypatch.setattr(mod, "audit", lambda *a, _r=report, **k: _r)
        assert mod.main(argv) == code
    assert "не сопоставлен" in capsys.readouterr().err


def test_decision_requires_copies():
    """Успех только на оригиналах (возможная память) гипотезу не подтверждает."""
    good = {"H1": True, "H2": True, "H3": False}
    res = {"confirmatory": {"m": {"reject_holm": good}}, "global_holm": {"m": good},
           "confirmatory_copies": {"m": {"reject_holm": {"H1": False, "H2": True, "H3": True}}}}
    assert analysis_report.decisions(res) == {"m": {"H1": False, "H2": True, "H3": False}}
    assert analysis_report.decisions(res | {"confirmatory_copies": {}}) == {"m": {"H1": False, "H2": False, "H3": False}}
    full = analysis_report.analyze_run(*synthetic_runs(), infos6(), baseline="random_priority")
    assert set(full["decisions"]) == set(full["confirmatory"])
    md = analysis_report.render_markdown(full, "x")
    assert "только копии" in md and "**Решение**" in md
