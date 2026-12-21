"""Инфраструктура прогонов B (этап B3): промпт, план, единицы, prepare, collect, audit, baselines, workflow, закрытость test."""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from dtllm.core.episodes.protocol import SOCKET_ENV, request
from dtllm.tasks.gsm.runs.variants import VARIANTS
from dtllm.tasks.salbp.model.evaluate import evaluate
from dtllm.tasks.salbp.model.start import common_start
from dtllm.tasks.salbp.runs import audit as audit_mod
from dtllm.tasks.salbp.runs import collect as collect_mod
from dtllm.tasks.salbp.runs import prompt as prompt_mod
from dtllm.tasks.salbp.runs import workflow_script as wf
from dtllm.tasks.salbp.runs.baselines import run_baselines, tuned_params
from dtllm.tasks.salbp.runs.plan import PlanError, RunDirs, parse_plan
from dtllm.tasks.salbp.runs.prepare import plan_grid, prepare, render_grid
from dtllm.tasks.salbp.runs.units import list_run_units

from .world import optimum_assignment

WRAP = "/private/tmp/dtllm-agent/ep"
TOK = "p9guXHB50At8z9zcl1N3FfR2JeP3WDvi"

PLAN_TUNE = """
version: 1
items:
  - name: e2e
    part: tune
    units: all
    variants: [V3, V1]
    agent_models: [stub]
    repeats: 1
    budget_k: 6
    baselines: {methods: [priority_rules, random_priority], seeds: 2}
"""
PLAN_TEST = """
version: 1
items:
  - name: closed_e2e
    part: test
    units: all
    variants: [V3]
    agent_models: [stub]
    repeats: 1
    budget_k: 6
    baselines: {methods: [priority_rules, random_priority], seeds: 2}
"""


# ---------- промпт ----------

def test_prompt_b1_limits_and_no_leaks():
    text = prompt_mod.template_text("agent_shell_b1")
    assert not re.search(r"\d", text) and len(text) <= prompt_mod.MAX_TEMPLATE_CHARS
    for banned in ("/", "tmp", ".venv", "derived", "data/", "canon", "SALBP", "Scholl", "Otto", "jackson", "kilbrid",
                   "gunther", "Willems", "Moncayo", "closed", "reference", "m*", "оптимум"):
        assert banned not in text, banned
    for name, v in VARIANTS.items():
        for k in (30, 7):
            r = prompt_mod.render_agent_prompt("TOK", name, v.budget(k), call_prefix=WRAP)
            assert "{" not in r and "TOK tools" in r and len(r) < 5000
            assert (r.count("Бюджет этого эпизода") == 1) != v.one_shot       # бюджет назван ровно один раз или есть одна попытка
            if v.one_shot:   # противоречий нет: нет призыва продолжать поиск, пока есть бюджет
                assert "одна" in r and "главный ресурс" not in r and "не сдавай его сразу" not in r
                assert "evaluate_patch" in r and "Нижняя граница" not in r
            else:
                assert "главный ресурс" in r and "частями" in r and f"{k} вызовов" in r and "Нижняя граница" in r
            if not v.one_shot and v.feedback == "on":
                assert "источник истины" in r and "может ошибаться" in r
            if v.feedback == "off":
                assert "источник истины" not in r and "станций сам" in r
            assert ("get_instance" in r) == (v.tools == "flat") and ("get_subgraph" in r) == (v.tools == "graph")
    with pytest.raises(ValueError):
        prompt_mod.template_text("agent_shell_b9")
    assert len(prompt_mod.template_sha256()) == 64


def test_prompt_b1_same_command_rules_as_a_v3():
    """Правила и структура те же, что у agent_shell_v3 семейства A (отличается только постановка)."""
    from dtllm.tasks.gsm.runs.prompt import template_text as a_text
    b, a = prompt_mod.template_text("agent_shell_b1"), a_text("agent_shell_v3")
    rules = lambda t: t[t.index("Правила"):]
    assert rules(a) == rules(b)
    assert a.split("Задача.")[0] == b.split("Задача.")[0]


# ---------- план ----------

def test_plan_validation():
    with pytest.raises(PlanError):
        parse_plan("version: 1\nitems: [{part: tune, budget_k: 5, variants: [V9], agent_models: [a]}]")
    with pytest.raises(PlanError):
        parse_plan("version: 1\nitems: [{part: control, budget_k: 5, variants: [V3], agent_models: [a]}]")
    with pytest.raises(PlanError):
        parse_plan("version: 1\nitems: [{part: tune, budget_k: 0, variants: [V3], agent_models: [a]}]")
    with pytest.raises(PlanError):   # test нельзя смешивать с открытыми частями
        parse_plan("version: 1\nitems:\n - {part: tune, budget_k: 5, variants: [V3], agent_models: [a]}\n"
                   " - {part: test, budget_k: 5, variants: [V3], agent_models: [a]}\n")
    with pytest.raises(PlanError):   # явные id единиц test недопустимы
        parse_plan("version: 1\nitems: [{part: test, units: [cpabc], budget_k: 5, variants: [V3], agent_models: [a]}]")
    with pytest.raises(PlanError):
        parse_plan("version: 1\nitems: [{part: tune, budget_k: 5, variants: [V3], agent_models: [a], eval_models: auto}]")
    with pytest.raises(PlanError):
        parse_plan("version: 1\ntemplate: agent_shell_v3\nitems: [{part: tune, budget_k: 5, variants: [V3], agent_models: [a]}]")
    plan = parse_plan(PLAN_TUNE)
    assert plan.template == "agent_shell_b1" and plan.audit_rule == "v3" and not plan.is_test
    assert plan.items[0].baseline_seeds == (0, 1) and plan.items[0].units == "all"
    assert parse_plan(PLAN_TEST).is_test


def test_pilot_plan_file_is_valid():
    from dtllm.tasks.salbp.runs.plan import load_plan
    path = Path(__file__).resolve().parents[3] / "experiments" / "salbp" / "plan_pilot_tune_B.yaml"
    plan = load_plan(path)
    it = plan.items[0]
    assert plan.template == "agent_shell_b1" and plan.audit_rule == "v3" and not plan.is_test
    assert (it.part, it.units, it.variants, it.agent_models, it.repeats, it.budget_k) == (
        "tune", "all", ("V3",), ("haiku", "sonnet"), 1, 30)


# ---------- единицы ----------

def test_units_open_and_closed_parts(world):
    tune = list_run_units("tune", world.ctx)
    assert [(u.kind, u.cluster) for u in tune if u.kind == "original"] == [("original", "jackson"), ("original", "n20_1")]
    assert len([u for u in tune if u.kind == "copy"]) == 4
    for u in tune:
        inst = u.load()
        assert inst.n == u.n_tasks and evaluate(inst, u.reference_assignment()).n_stations == u.m_star
    copies = [u for u in tune if u.kind == "copy"]
    assert {u.cluster for u in copies} == {"jackson", "n20_1"} and all(u.instance in ("jackson_c10", "n20_1") for u in copies)
    assert any(not u.filter_passed for u in copies)            # копии ниже целевого уровня фильтра отмечены
    test = list_run_units("test", world.ctx)
    assert len(test) == 2 + 6 and world.ctx.layout.closed in [p for u in test if u.kind == "copy" for p in u.canon_path.parents]
    assert len(list_run_units("test", world.ctx, kind="copies")) == 6 and len(list_run_units("tune", world.ctx, clusters=["jackson"])) == 3
    with pytest.raises(ValueError):
        list_run_units("control", world.ctx)


# ---------- prepare, dry-run, закрытость test ----------

def test_dry_run_creates_nothing_and_hides_test(world, tmp_path):
    before = sorted(p for p in world.ctx.derived.rglob("*") if p.is_file())
    grid = plan_grid(parse_plan(PLAN_TUNE), world.ctx)
    assert grid["episodes_total"] == 2 * 6 and grid["units_total"] == 6 and grid["clusters_total"] == 2
    assert grid["missing_canon_files"] == 0 and grid["missing_reference_files"] == 0
    assert grid["baseline_runs"] == 6 * (1 + 2)
    tgrid = plan_grid(parse_plan(PLAN_TEST), world.ctx)
    assert tgrid["episodes_total"] == 8 and tgrid["test_canons_outside_closed"] == 0 and tgrid["test"]
    text = render_grid(tgrid)
    assert not re.search(r"cp[0-9a-f]{8}|mitchell|n20_2|_c\d", text) and str(world.ctx.layout.closed) not in text
    assert sorted(p for p in world.ctx.derived.rglob("*") if p.is_file()) == before
    assert not (world.ctx.derived / "experiments").exists()


def _agent_call(sock, token, *args):
    run = subprocess.run([sys.executable, "-m", "dtllm.core.episodes.call", token, *args], capture_output=True,
                         text=True, env={**os.environ, SOCKET_ENV: sock}, timeout=60)
    return run.returncode, json.loads(run.stdout)


def _write_transcript(path, prompt, steps):
    lines = [{"type": "user", "message": {"role": "user", "content": prompt}}]
    for i, (name, inp, result) in enumerate(steps):
        lines.append({"type": "assistant", "message": {"role": "assistant", "content": [
            {"type": "tool_use", "id": f"t{i}", "name": name, "input": inp}]}})
        lines.append({"type": "user", "message": {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": f"t{i}", "content": result[0], "is_error": result[1]}]}})
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in lines) + "\n", encoding="utf-8")


@pytest.fixture
def ctx_run(world, tmp_path, daemon):
    """Свежий derived/ в tmp (раскладка и закрытая папка мира общие, но прогоны пишутся в отдельный derived)."""
    from dtllm.tasks.salbp.runs.units import RunContext
    return RunContext(world.ctx.layout, tmp_path / "derived_run", world.ctx.split_yaml), daemon


def test_prepare_drive_audit_collect_baselines_analysis_end_to_end(ctx_run):
    ctx, sock = ctx_run
    plan = parse_plan(PLAN_TUNE)
    manifest = prepare(plan, "e2eB", ctx=ctx, socket=sock)
    eps = manifest["episodes"]
    assert manifest["family"] == "B" and not manifest["test"] and manifest["prompt_sha256"] == prompt_mod.template_sha256()
    assert [(e["variant"], e["budget"], e["tools"], e["feedback"]) for e in eps[:2]] == [
        ("V3", 6, "graph", "on"), ("V1", 1, "graph", "off")]
    assert len(eps) == 12 and eps[0]["unit"] == "jackson_c10" and eps[0]["cluster"] == "jackson"
    run_dir = ctx.derived / "experiments" / "salbp" / "e2eB"
    assert (run_dir / "episodes.json").exists() and (run_dir / "plan.yaml").exists()
    assert all(Path(e["log"]).parent == run_dir / "logs" for e in eps)
    with pytest.raises(FileExistsError):
        prepare(plan, "e2eB", ctx=ctx, socket=sock)

    units = {u.unit_id: u for u in list_run_units("tune", ctx)}
    u0 = units[eps[0]["unit"]]
    inst, opt = u0.load(), optimum_assignment(u0)
    start = {str(k): v for k, v in common_start(inst).items()}
    ep_v3, ep_v1 = eps[0], eps[1]
    code, tools = _agent_call(sock, ep_v3["token"], "tools")
    assert code == 0 and {"evaluate", "evaluate_patch", "submit", "get_summary"} <= {t["name"] for t in tools}
    code, summ = _agent_call(sock, ep_v3["token"], "get_summary", "{}")
    assert code == 0 and summ["n_tasks"] == inst.n and "jackson" not in json.dumps(summ)
    code, r = _agent_call(sock, ep_v3["token"], "evaluate", json.dumps({"assignment": start}))
    assert code == 0 and r["feasible"] and r["n_stations"] == inst.n
    code, r = _agent_call(sock, ep_v3["token"], "evaluate_patch", json.dumps({"changes": {"1": 10**6}}))
    assert code == 0 and not r["feasible"]                       # недопустимое решение списывает оценку
    code, r = _agent_call(sock, ep_v3["token"], "evaluate", json.dumps({"assignment": opt}))
    assert code == 0 and r["feasible"] and r["n_stations"] == u0.m_star and r["solution_id"] == "sol3"
    code, _ = _agent_call(sock, ep_v3["token"], "submit", '{"solution_id": "sol3"}')
    assert code == 0
    code, r1 = _agent_call(sock, ep_v1["token"], "evaluate", json.dumps({"assignment": start}))     # V1: одна оценка, без сдачи
    assert code == 0 and r1["feasible"] and "n_stations" not in r1
    code, err = _agent_call(sock, ep_v1["token"], "evaluate", json.dumps({"assignment": start}))
    assert code == 1 and "бюджет" in err["error"]
    for e in eps:
        request(sock, {"op": "close", "token": e["token"]}, timeout=30)

    # аудит на синтетических транскриптах: чистый, нарушение формы (цикл), доступ к данным
    tdir = ctx.derived / "transcripts"
    tdir.mkdir()
    t_ok, t_form, t_data = eps[0]["token"], eps[2]["token"], eps[4]["token"]
    _write_transcript(tdir / "agent-ok.jsonl", f"Задача {t_ok}", [
        ("Bash", {"command": f"{WRAP} {t_ok} get_summary '{{}}'"}, ("{}", False))])
    _write_transcript(tdir / "agent-form.jsonl", f"Задача {t_form}", [
        ("Bash", {"command": f"for i in 1 2; do {WRAP} {t_form} get_summary '{{}}'; done"}, ("{}", False))])
    _write_transcript(tdir / "agent-data.jsonl", f"Задача {t_data}", [
        ("Bash", {"command": "cat derived/reference/B/exact_summary.csv"}, ("x", False))])
    report = audit_mod.audit(tdir, "e2eB", ctx=ctx, call_prefix=WRAP)
    assert report["rule"].startswith("v3") and report["family"] == "B"
    assert set(report["invalid_tokens"]) == {t_data} and set(report["form_tokens"]) == {t_form}
    assert report["counts"]["ok"] == 1 and (run_dir / "audit.json").exists()
    assert audit_mod.main(["--transcripts", str(tdir), "--run-id", "e2eB", "--call-prefix", WRAP, "--out", "audit2.json",
                           "--rule", "v2"], ctx=ctx) == 0
    v2 = json.loads((run_dir / "audit2.json").read_text())
    assert v2["rule"].startswith("v2") and set(v2["invalid_tokens"]) == {t_data} and set(v2["form_tokens"]) == {t_form}

    summary = collect_mod.collect("e2eB", ctx=ctx)
    rows = collect_mod.load_records(run_dir)
    by_ep = {r["episode"]: r for r in rows}
    r3, r1row = by_ep[ep_v3["episode"]], by_ep[ep_v1["episode"]]
    assert r3["cost"] == u0.m_star and r3["finished"] and r3["evaluations_used"] == 3 and r3["s_h1_success"] == 1
    assert r3["infeasible_evaluations"] == 1 and r3["audit_category"] == "ok" and r3["s_gap"] == 0
    assert r3["method"] == "agent_V3_stub" and r3["cluster"] == "jackson" and r3["valid"] and r3["score_mismatch"] == 0
    assert r1row["cost"] == inst.n and not r1row["finished"] and r1row["s_gap"] == inst.n - u0.m_star and r1row["s_h1_success"] == 0
    assert by_ep[eps[4]["episode"]]["audit_category"] == "data_access" and not by_ep[eps[4]["episode"]]["valid"]
    assert by_ep[eps[2]["episode"]]["audit_category"] == "form" and by_ep[eps[2]["episode"]]["valid"]
    assert by_ep[eps[3]["episode"]]["cost"] is None and not by_ep[eps[3]["episode"]]["finished"]   # без единой оценки
    assert all(r["score_mismatch"] == 0 for r in rows) and summary["episodes"] == 12 and summary["invalid"] == 1
    assert (run_dir / "summary.md").exists()

    # печать промпта по токену и совпадение с рендером
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert prompt_mod.main(["--run-id", "e2eB", "--token", ep_v1["token"], "--call-prefix", WRAP], ctx=ctx) == 0
    assert buf.getvalue() == prompt_mod.render_agent_prompt(ep_v1["token"], "V1", 1, call_prefix=WRAP) + "\n"
    assert prompt_mod.main(["--run-id", "e2eB", "--token", "nope"], ctx=ctx) == 1
    assert prompt_mod.main(["--run-id", "e2eB", "--token", ep_v1["token"], "--template", "agent_shell_b9"], ctx=ctx) == 1

    # простые методы: настройки для K плана обязательны
    fake = ctx.derived / "tune_k6"
    fake.mkdir()
    (fake / "selected.json").write_text(json.dumps({"selected": {"priority_rules": {"6": {"params": {}}},
                                                                 "random_priority": {"6": {"params": {"noise": 0.3}}},
                                                                 "local_search": {"50": {"params": {}}}}}))
    assert tuned_params(fake, "random_priority", 6) == {"noise": 0.3} and tuned_params(None, "random_priority", 6) == {}
    with pytest.raises(PlanError, match="K = 7"):
        tuned_params(fake, "random_priority", 7)
    other = parse_plan(PLAN_TUNE.replace("budget_k: 6", "budget_k: 30"))
    with pytest.raises(PlanError, match="K = 30"):
        run_baselines(other, "blB30", ctx=ctx, tune_dir=fake)
    assert not (ctx.derived / "experiments" / "salbp" / "blB30").exists()   # ошибка до создания каталогов
    brows = run_baselines(plan, "e2eB", ctx=ctx, tune_dir=fake)
    assert {r["method"] for r in brows} == {"priority_rules", "random_priority"} and len(brows) == 6 * 3
    assert max(r["evaluations_used"] for r in brows) <= 6 and all(r["valid"] and r["k"] == 6 for r in brows)
    assert sum(1 for r in brows if r["method"] == "priority_rules" and r["unit"] == "jackson_c10") == 1
    with pytest.raises(PlanError):
        run_baselines(plan, "e2eB", ctx=ctx, tune_dir=fake)

    # итоговый анализ
    from dtllm.tasks.salbp.analysis_report import analyze_dir
    res, out, is_test = analyze_dir("e2eB", ctx, baseline="random_priority")
    assert not is_test and (out / "analysis.md").exists() and res["composition"]["excluded_invalid"] == 1
    assert res["composition"]["clusters"] == 2 and res["composition"]["copies"] == 4
    assert "agent_V3_stub" in res["confirmatory"] and "agent_V3_stub" in res["sensitivity_strict"]
    md = (out / "analysis.md").read_text(encoding="utf-8")
    assert "Подтверждающие гипотезы" in md and "На память" in md and "random_priority" in md

    # workflow-скрипт из манифеста
    paths = wf.generate("e2eB", ctx.derived / "wf", slices=2, call_prefix=WRAP, ctx=ctx)
    assert [p.name for p in paths] == ["workflow_e2eB_A.js", "workflow_e2eB_B.js"]
    texts = [p.read_text(encoding="utf-8") for p in paths]
    for e in eps:
        assert sum(t.count(e["token"]) for t in texts) == 1
    for js in texts:
        _node_check(js, ctx.derived)
        d = json.loads(re.search(r"^const D = (.*)$", js, re.M).group(1))
        tpl = {t["key"]: t["text"] for t in d["templates"]}
        for e in d["episodes"]:
            ep = next(x for x in eps if x["token"] == e["token"])
            assert tpl[e["template_key"]].replace(wf.PLACEHOLDER, e["token"]) == prompt_mod.render_agent_prompt(
                e["token"], ep["variant"], ep["budget"], call_prefix=WRAP)
    with pytest.raises(ValueError, match="не совпадает"):
        wf.build_data(manifest, template="agent_shell_b9", call_prefix=WRAP)


def _node_check(js: str, tmp: Path) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("нет node")
    body = js.replace("export const meta", "const meta", 1)
    path = tmp / "check.js"
    path.write_text("(async function (args, agent, parallel, phase) {\n" + body + "\n})\n", encoding="utf-8")
    run = subprocess.run([node, "--check", str(path)], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr


def test_test_part_isolation_and_closed_outputs(ctx_run, capsys):
    ctx, sock = ctx_run
    plan = parse_plan(PLAN_TEST)
    manifest = prepare(plan, "tB", ctx=ctx, socket=sock)
    assert manifest["test"] and len(manifest["episodes"]) == 8
    public = ctx.derived / "experiments" / "salbp" / "tB"
    private = ctx.layout.closed / "runs" / "tB"
    assert (private / "episodes_private.json").exists() and oct((private / "episodes_private.json").stat().st_mode & 0o777) == "0o600"
    assert oct(private.stat().st_mode & 0o777) == "0o700"
    # открытая часть: нет единиц, кластеров, путей канонов и журналов, id копий
    texts = {p.name: p.read_text(encoding="utf-8", errors="ignore") for p in public.rglob("*") if p.is_file()}
    blob = "\n".join(texts.values())
    priv = json.loads((private / "episodes_private.json").read_text())["episodes"]
    for e in priv:
        for secret in (e["unit"], e["cluster"], e["canon"], e["log"]):
            assert secret not in blob, secret
    assert str(ctx.layout.closed) not in blob and not re.search(r"cp[0-9a-f]{8}", blob)
    assert all(set(e) == {"episode", "token", "item", "variant", "agent_model", "repeat", "k", "budget", "tools", "feedback",
                          "attempt"} for e in json.loads(texts["episodes.json"])["episodes"])
    # журналы эпизодов только в закрытой папке
    assert all(Path(e["log"]).parent == private / "logs" for e in priv)

    # один эпизод проводим до конца, остальные закрываем
    ep = priv[0]
    unit = {u.unit_id: u for u in list_run_units("test", ctx)}[ep["unit"]]
    tok = manifest["episodes"][0]["token"]
    code, r = _agent_call(sock, tok, "evaluate", json.dumps({"assignment": optimum_assignment(unit)}))
    assert code == 0 and r["feasible"]
    code, _ = _agent_call(sock, tok, "submit", '{"solution_id": "sol1"}')
    for e in manifest["episodes"]:
        request(sock, {"op": "close", "token": e["token"]}, timeout=30)
    summary = collect_mod.collect("tB", ctx=ctx)
    assert summary["episodes"] == 8 and (private / "records.jsonl").exists() and not (public / "records.jsonl").exists()
    info = json.loads((public / "summary_test.json").read_text())
    assert info["episodes"] == 8 and info["submitted"] == 1 and "cost" not in json.dumps(info)
    rows = collect_mod.load_records(private)
    assert next(r for r in rows if r["episode"] == ep["episode"])["s_h1_success"] == 1

    brows = run_baselines(plan, "tB", ctx=ctx)
    assert len(brows) == 8 * 3 and (private / "baseline_records.jsonl").exists() and not (public / "baseline_records.jsonl").exists()
    binfo = json.loads((public / "baselines_test.json").read_text())
    assert binfo["records"] == 24 and "cost" not in json.dumps(binfo)

    from dtllm.tasks.salbp.analysis_report import analyze_dir
    res, out, is_test = analyze_dir("tB", ctx, baseline="random_priority")
    assert is_test and out == private and (private / "analysis.md").exists() and not (public / "analysis.md").exists()
    analyze_dir("tB", ctx, baseline="random_priority", publish=True)
    assert (public / "analysis.md").exists()        # публикация открывает test явным флагом
