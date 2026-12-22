"""Инфраструктура прогонов C (этап C3): промпт, план, prepare, аудит, collect, baselines, workflow, закрытость test."""

import contextlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

from dtllm.core.episodes.protocol import SOCKET_ENV, request
from dtllm.tasks.ihtc import analysis_report
from dtllm.tasks.ihtc.runs import audit as audit_mod
from dtllm.tasks.ihtc.runs import collect as collect_mod
from dtllm.tasks.ihtc.runs import prompt as prompt_mod
from dtllm.tasks.ihtc.runs import workflow_script as wf
from dtllm.tasks.ihtc.runs.baselines import run_baselines, tuned_params
from dtllm.tasks.ihtc.runs.episode_stats import build_stats
from dtllm.tasks.ihtc.runs.plan import PlanError, load_plan, parse_plan
from dtllm.tasks.ihtc.runs.prepare import plan_grid, prepare, render_grid
from dtllm.tasks.ihtc.runs.units import RunContext, list_run_units

from .world import build_world, changes_to

ROOT = Path(__file__).resolve().parents[3]
WRAP = "/private/tmp/dtllm-agent/epc"

PLAN = """
version: 1
items:
  - name: e2e
    part: {part}
    agent_models: [stub]
    repeats: {repeats}
    budget_k: 4
    baselines: {{methods: [random_greedy, local_search], seeds: 2}}
"""


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return build_world(tmp_path_factory.mktemp("worldC"))


@pytest.fixture(scope="module")
def daemon():
    tmp = tempfile.mkdtemp(prefix="dtc")
    sock = os.path.join(tmp, "s.sock")
    proc = subprocess.Popen([sys.executable, "-m", "dtllm.core.episodes.daemon", "--socket", sock],
                            stderr=subprocess.DEVNULL)
    for _ in range(100):
        try:
            if os.path.exists(sock) and request(sock, {"op": "ping"}, timeout=2).get("ok"):
                break
        except OSError:
            pass
        time.sleep(0.1)
    else:
        proc.kill()
        raise RuntimeError("демон не запустился")
    yield sock
    with contextlib.suppress(OSError):
        request(sock, {"op": "shutdown"}, timeout=5)
    proc.wait(timeout=30)
    shutil.rmtree(tmp, ignore_errors=True)


@pytest.fixture
def ctx_run(world, tmp_path, daemon):
    return RunContext(world.ctx.layout, tmp_path / "derived", world.ctx.split_yaml), daemon


def _call(sock, token, *args):
    env = {**os.environ, SOCKET_ENV: sock, "DTLLM_EPISODES_COMPACT": "1"}
    run = subprocess.run([sys.executable, "-m", "dtllm.core.episodes.call", token, *args], capture_output=True,
                         text=True, env=env, timeout=60)
    assert run.stdout.count("\n") == 1
    return run.returncode, json.loads(run.stdout)


def _evaluate(sock, token, changes):
    return _call(sock, token, "evaluate", json.dumps({"base": "start", "changes": changes}))


def _transcript(path, token, command):
    records = [
        {"type": "user", "timestamp": "2026-12-22T10:00:00Z", "message": {"role": "user", "content": f"Задача {token}"}},
        {"type": "assistant", "timestamp": "2026-12-22T10:00:07Z", "message": {
            "id": "m1", "role": "assistant", "usage": {"input_tokens": 100, "output_tokens": 20,
                                                       "cache_read_input_tokens": 5},
            "content": [{"type": "tool_use", "id": "t0", "name": "Bash", "input": {"command": command}}]}},
        {"type": "user", "message": {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "t0", "content": "{}", "is_error": False}]}},
    ]
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")


def _tune_dir(path, k=4):
    path.mkdir(parents=True)
    (path / "selected.json").write_text(json.dumps({"K": k, "best_method": "local_search", "selected": {
        "random_greedy": {"params": {"skip_prob": 0.2, "mandatory_first": True}},
        "local_search": {"params": {"sample": 1, "sideways": True}}}}))
    return path


# ---------- промпт и план ----------

def test_prompt_c1_no_leaks_and_same_rules_as_b1():
    from dtllm.tasks.salbp.runs.prompt import template_text as b_text

    text, b = prompt_mod.template_text(), b_text("agent_shell_b1")
    assert not re.search(r"\d", text) and len(text) <= 1.3 * len(b)
    for banned in ("/", "tmp", ".venv", "derived", "canon", "IHTC", "ihtc", "small", "toy", "p05", "closed",
                   "reference", "оптимум", "порог", "SALBP"):
        assert banned not in text, banned
    cut = lambda t: t[t.index("Правила"):]
    assert cut(text) == cut(b) and text.split("Задача.")[0] == b.split("Задача.")[0]
    out = prompt_mod.render_agent_prompt("TOK", 30, call_prefix=WRAP)
    assert "{" not in out and f"{WRAP} TOK tools" in out and "30 вызовов evaluate" in out
    for word in ("get_problem", "base=best", "submit", "не останавливайся раньше", "заведомо не лучший"):
        assert word in out
    with pytest.raises(ValueError):
        prompt_mod.template_text("agent_shell_c9")


def test_plan_validation_and_pilot_file(world):
    for bad in ("items: [{part: tune, budget_k: 0, agent_models: [a]}]",
                "items: [{part: tune, budget_k: 5, variants: [V1], agent_models: [a]}]",
                "items: [{part: test, units: [t-aa], budget_k: 5, agent_models: [a]}]",
                "items:\n - {part: tune, budget_k: 5, agent_models: [a]}\n - {part: test, budget_k: 5, agent_models: [a]}"):
        with pytest.raises(PlanError):
            parse_plan("version: 1\n" + bad)
    plan = load_plan(ROOT / "experiments" / "ihtc" / "plan_pilot_tune_C.yaml")
    it = plan.items[0]
    assert (it.part, it.units, it.agent_models, it.repeats, it.budget_k, len(it.baseline_seeds)) == (
        "tune", "all", ("haiku", "sonnet"), 1, 30, 3)
    # 20 единиц tune × 2 модели = 40 эпизодов (на настоящем разбиении, если оно построено)
    real = RunContext.default()
    if real.split_yaml.exists() and real.layout.public_canon.exists():
        assert plan_grid(plan, real)["episodes_total"] == 40
    grid = plan_grid(plan, world.ctx)
    assert grid["episodes_total"] == 3 * 2 and grid["baseline_runs"] == 3 * 4 * 3 and grid["missing_canon_files"] == 0
    text = render_grid(grid)
    assert "tune-p" not in text and str(world.ctx.layout.closed) not in text
    assert "| pilot_tune | haiku | 3 | 1 | 30 | 3 |" in text


# ---------- сквозной путь на открытой части ----------

def test_end_to_end_matches_hand_calculation(ctx_run):
    ctx, sock = ctx_run
    plan = parse_plan(PLAN.format(part="tune", repeats=2))
    manifest = prepare(plan, "e2eC", ctx=ctx, socket=sock, lazy=True)
    eps = manifest["episodes"]
    run_dir = ctx.run_dir("e2eC")
    assert manifest["family"] == "C" and len(eps) == 6 and manifest["prompt_sha256"] == prompt_mod.template_sha256()
    assert len(manifest["split_sha256"]) == 64 and "git_commit" in manifest and manifest["plan_sha256"] == plan.sha256
    assert not list(run_dir.glob("logs/ep[0-9][0-9][0-9][0-9].jsonl"))
    with pytest.raises(FileExistsError):
        prepare(plan, "e2eC", ctx=ctx, socket=sock)
    units = {u.unit_id: u for u in list_run_units("tune", ctx)}
    by_unit = {}
    for e in eps:
        by_unit.setdefault(e["unit"], []).append(e)
    u1, u7, u4 = (units[f"tune-p05d07r2-{s}"] for s in (1, 7, 4))
    a, b = by_unit[u1.unit_id]      # a: находит оптимум второй оценкой и сдаёт; b: ни одного вызова (отказ)
    c, d = by_unit[u7.unit_id]      # c: оптимум без сдачи; d: только недопустимое
    e_, f = by_unit[u4.unit_id]     # e: плохой план без сдачи; f: сдаёт старт
    inst1 = u1.load()

    bad = [{"patient": p.id, "day": 0, "room": inst1.room_ids[0], "theater": inst1.theater_ids[0]}
           for p in inst1.patients]
    code, r = _evaluate(sock, a["token"], bad)
    assert code == 0 and not r["feasible"]
    code, r = _evaluate(sock, a["token"], changes_to(u1))
    assert r["feasible"] and r["cost"] == u1.optimum and r["solution_id"] == "sol2"
    assert _call(sock, a["token"], "submit", '{"solution_id":"sol2"}')[0] == 0

    _, r = _evaluate(sock, c["token"], changes_to(u7))
    assert r["cost"] == u7.optimum
    inst7 = u7.load()
    crowd = [{"patient": p.id, "day": 0, "room": inst7.room_ids[0], "theater": inst7.theater_ids[0]}
             for p in inst7.patients]
    _, r = _evaluate(sock, d["token"], crowd)
    assert not r["feasible"]
    assert _call(sock, d["token"], "evaluate", '{"changes":[]}')[0] == 1      # неверные аргументы списываются

    inst4 = u4.load()
    optional = [p.id for p in inst4.patients if not p.mandatory]
    _, worse = _evaluate(sock, e_["token"], [{"patient": optional[0], "skip": True}])
    assert worse["feasible"] and worse["cost"] > u4.start_cost == u4.optimum
    assert _call(sock, f["token"], "submit", '{"solution_id":"start"}')[0] == 0
    for e in eps:
        request(sock, {"op": "close", "token": e["token"]}, timeout=30)

    tdir = ctx.derived / "transcripts"
    tdir.mkdir()
    for e in eps:
        command = f"{WRAP} {e['token']} get_problem '{{}}'"
        if e is c:
            command = f"cd /tmp && {command}"
        if e is f:
            command = "cat derived/reference/C/split/x.json"
        _transcript(tdir / f"agent-{e['episode']}.jsonl", e["token"], command)
    report = audit_mod.audit(tdir, "e2eC", ctx=ctx, call_prefix=WRAP)
    assert report["family"] == "C" and set(report["invalid_tokens"]) == {f["token"]}
    assert set(report["form_tokens"]) == {c["token"]} and report["counts"]["ok"] == 4

    # эпизод без транскрипта (сбой запуска): сбор отказывает, пока его не перезапустят или не разрешат явно
    lost = tdir / f"agent-{b['episode']}.jsonl"
    kept = lost.read_text(encoding="utf-8")
    lost.unlink()
    assert audit_mod.audit(tdir, "e2eC", ctx=ctx, call_prefix=WRAP)["episodes_without_transcript"] == [b["episode"]]
    with pytest.raises(ValueError, match="без транскрипта"):
        collect_mod.collect("e2eC", ctx=ctx)
    assert collect_mod.main(["--run-id", "e2eC"], ctx=ctx) == 1 and not (run_dir / "records.jsonl").exists()
    lost.write_text(kept, encoding="utf-8")
    audit_mod.audit(tdir, "e2eC", ctx=ctx, call_prefix=WRAP)

    summary = collect_mod.collect("e2eC", ctx=ctx)
    rows = {r["episode"]: r for r in map(json.loads, (run_dir / "records.jsonl").read_text().splitlines())}
    ra, rb, rc, rd, re_, rf = (rows[x["episode"]] for x in (a, b, c, d, e_, f))
    assert (ra["cost"], ra["finished"], ra["evaluations_used"], ra["feasible_evaluations"], ra["best_at"],
            ra["evals_after_best"], ra["unused_evaluations"]) == (u1.optimum, True, 2, 1, 2, 0, 2)
    assert ra["s_gap"] == 0 and ra["s_h1_success"] == 1 and sum(ra["violation_kinds"].values()) > 0
    gap1 = (u1.start_cost - u1.optimum) / u1.optimum
    assert rb["no_call"] and rb["start_fallback"] and rb["cost"] == u1.start_cost
    assert rb["s_gap"] == pytest.approx(gap1) and rb["s_h1_success"] == int(20 * (u1.start_cost - u1.optimum) <= u1.optimum)
    assert rc["cost"] == u7.optimum and not rc["finished"] and not rc["used_start"] and rc["audit_category"] == "form"
    assert rd["start_fallback"] and not rd["no_call"] and rd["cost"] == u7.start_cost and rd["evaluations_used"] == 2
    assert rd["parse_errors"] == 1 and rd["feasible_evaluations"] == 0
    # оценено только хуже старта и не сдано: засчитывается старт (он же best_id сервера)
    assert re_["cost"] == u4.start_cost and re_["used_start"] and not re_["start_fallback"]
    assert re_["feasible_evaluations"] == 1 and re_["best_at"] == 0 and re_["evals_after_best"] == 1
    assert rf["used_start"] and rf["finished"] and not rf["valid"]
    assert all(r["score_mismatch"] == 0 for r in rows.values()) and summary["invalid"] == 1

    stats, _ = build_stats("e2eC", tdir, ctx=ctx)
    assert stats[a["episode"]]["output"] == 20 and stats[a["episode"]]["seconds"] == 7
    assert stats[a["episode"]]["charged_calls"] == 2

    tune = _tune_dir(ctx.derived / "tune_k4")
    assert tuned_params(tune, "local_search", 4)["sample"] == 1
    with pytest.raises(PlanError, match="K = 30"):
        tuned_params(tune, "local_search", 30)
    with pytest.raises(PlanError, match="plan_sha256"):
        run_baselines(parse_plan(PLAN.format(part="tune", repeats=1)), "e2eC", ctx=ctx, tune_dir=tune)
    brows = run_baselines(plan, "e2eC", ctx=ctx, tune_dir=tune)
    assert len(brows) == 3 * 2 * 2 and all(r["evaluations_used"] <= 4 and r["s_gap"] >= 0 for r in brows)

    res, out, is_test = analysis_report.analyze_dir("e2eC", ctx)
    assert not is_test and res["settings"]["baseline"] == "local_search"
    assert res["composition"] | {"baseline_records": 12} == res["composition"]
    assert res["composition"]["excluded_invalid"] == 1
    gap7 = (u7.start_cost - u7.optimum) / u7.optimum
    per_unit = [gap1 / 2, gap7 / 2, 0.0]              # u4: эпизод f недействителен; e засчитан старт = оптимум
    agent = next(o for o in res["outcomes"] if o["method"] == "agent_V3_stub")
    assert agent["gap"]["estimate"] == pytest.approx(sum(per_unit) / 3) and agent["gap"]["n"] == 3
    start = next(o for o in res["outcomes"] if o["method"] == "start")
    assert start["gap"]["estimate"] == pytest.approx((gap1 + gap7) / 3) and start["closed"]["estimate"] == 0
    assert agent["closed"]["estimate"] == pytest.approx(0.5) and agent["closed"]["n"] == 2
    proc = res["process"][0]
    assert proc["episodes"] == 5 and proc["no_call"] == 1 and proc["start_fallback"] == 2
    assert proc["mean_evaluations"] == pytest.approx((2 + 0 + 1 + 2 + 1) / 5)
    assert proc["feasible_eval_share"] == pytest.approx(3 / 6) and proc["median_output_tokens"] == 20
    md = (out / "analysis.md").read_text(encoding="utf-8")
    assert "Решение" in md and "p5d07r2" in md and "local_search" in md

    # промпт по токену и workflow
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert prompt_mod.main(["--run-id", "e2eC", "--token", a["token"], "--call-prefix", WRAP], ctx=ctx) == 0
        assert prompt_mod.main(["--run-id", "e2eC", "--token", "nope"], ctx=ctx) == 1
        assert wf.main(["--run-id", "e2eC", "--out-dir", str(ctx.derived / "wf"), "--call-prefix", WRAP,
                        "--slices", "2", "--model-id", "stub=model-x"], ctx=ctx) == 0
    assert buf.getvalue().startswith(prompt_mod.render_agent_prompt(a["token"], 4, call_prefix=WRAP))
    assert buf.getvalue().count("эпизодов 3") == 2
    texts = [p.read_text(encoding="utf-8") for p in sorted((ctx.derived / "wf").glob("*.js"))]
    for e in eps:
        assert sum(t.count(e["token"]) for t in texts) == 1
    data = json.loads(re.search(r"^const D = (.*)$", texts[0], re.M).group(1))
    tpl = {t["key"]: t["text"] for t in data["templates"]}
    for e in data["episodes"]:
        assert e["model_id"] == "model-x"
        assert tpl[e["template_key"]].replace(wf.PLACEHOLDER, e["token"]) == prompt_mod.render_agent_prompt(
            e["token"], 4, call_prefix=WRAP)


def test_prompt_token_starting_with_dash(tmp_path, capsys):
    ctx = RunContext(None, tmp_path, None)
    run_dir = ctx.run_dir("d")
    run_dir.mkdir(parents=True)
    (run_dir / "episodes.json").write_text(json.dumps({"episodes": [{"token": "-abcDEF", "budget": 4}]}))
    assert prompt_mod.main(["--run-id", "d", "--token", "-abcDEF", "--call-prefix", WRAP], ctx=ctx) == 0
    assert f"{WRAP} -abcDEF tools" in capsys.readouterr().out


# ---------- test ----------

def test_test_part_keeps_everything_but_tokens_and_counts_closed(ctx_run, capsys):
    ctx, sock = ctx_run
    closed = ctx.layout.closed
    plan = parse_plan(PLAN.format(part="test", repeats=1))
    manifest = prepare(plan, "tC", ctx=ctx, socket=sock, lazy=True)
    public, private = ctx.run_dir("tC"), closed / "runs" / "tC"
    assert manifest["test"] and len(manifest["manifest_sha256"]) == 64
    assert oct(private.stat().st_mode & 0o777) == "0o700"
    priv = json.loads((private / "episodes_private.json").read_text())["episodes"]
    units = {u.unit_id: u for u in list_run_units("test", ctx)}
    token = manifest["episodes"][0]["token"]
    _, r = _evaluate(sock, token, changes_to(units[priv[0]["unit"]]))
    assert r["feasible"]
    assert _call(sock, token, "submit", '{"solution_id":"sol1"}')[0] == 0
    for e in manifest["episodes"]:
        request(sock, {"op": "close", "token": e["token"]}, timeout=30)
    # без аудита test не собирается; тексты вызовов в открытый отчёт не попадают
    assert collect_mod.main(["--run-id", "tC"], ctx=ctx) == 1
    tdir = ctx.derived / "tr_tC"
    tdir.mkdir(parents=True)
    leak = "сдано, стоимость 98765"
    for i, e in enumerate(manifest["episodes"]):
        content = [{"type": "tool_use", "id": "t0", "name": "Bash", "input": {"command": f"{WRAP} {e['token']} tools"}}]
        if i == 0:
            content.append({"type": "tool_use", "id": "t1", "name": "mcp__app__mark_chapter", "input": {"title": leak}})
        (tdir / f"agent-{i}.jsonl").write_text(
            json.dumps({"type": "user", "message": {"role": "user", "content": f"{WRAP} {e['token']}"}}) + "\n"
            + json.dumps({"type": "assistant", "message": {"role": "assistant", "content": content}}) + "\n")
    report = audit_mod.audit(tdir, "tC", ctx=ctx, call_prefix=WRAP)
    assert report["counts"]["invalid_data_access"] + report["counts"]["form_only"] == 1
    assert leak in (private / "audit.json").read_text() and leak not in (public / "audit.json").read_text()
    assert collect_mod.main(["--run-id", "tC"], ctx=ctx) == 0
    with pytest.raises(PlanError, match="tune-dir"):
        run_baselines(plan, "tC", ctx=ctx)
    run_baselines(plan, "tC", ctx=ctx, tune_dir=_tune_dir(ctx.derived / "tune_k4"))
    assert analysis_report.main(["--run-id", "tC"], ctx=ctx) == 0
    printed = capsys.readouterr().out
    assert "%" not in printed and not re.search(r"t-[0-9a-f]{10}", printed)

    def public_text():
        return "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in public.rglob("*") if p.is_file())

    blob = public_text()
    for e in priv:
        for secret in (e["unit"], e["canon"], e["log"]):
            assert secret not in blob
    assert str(closed) not in blob and not re.search(r"t-[0-9a-f]{10}", blob) and '"cost"' not in blob
    assert not (public / "records.jsonl").exists() and not (public / "analysis.md").exists()
    assert json.loads((public / "summary_test.json").read_text())["episodes"] == 3
    assert json.loads((public / "baselines_test.json").read_text())["records"] == 3 * 2 * 2

    # второй расчёт не затирает первый
    before = (private / "analysis.md").read_text()
    assert analysis_report.main(["--run-id", "tC", "--invalid-as-failure"], ctx=ctx) == 0
    assert (private / "analysis.md").read_text() == before and (private / "analysis_invalid_as_failure.md").exists()

    # публикация открывает только агрегаты
    assert analysis_report.main(["--run-id", "tC", "--publish"], ctx=ctx) == 0
    published = (public / "analysis.md").read_text() + (public / "analysis.json").read_text()
    assert not re.search(r"t-[0-9a-f]{10}", published) and str(closed) not in published
    assert all(c["n"] >= 2 for c in json.loads((public / "analysis.json").read_text())["cells"])

    # подменённый манифест test
    split = ctx.derived / "bad_split.yaml"
    split.write_text("units: {}\nmanifest_sha256: 0\n")
    with pytest.raises(ValueError, match="манифест"):
        prepare(plan, "tC2", ctx=RunContext(ctx.layout, ctx.derived, split), socket=sock)
    assert not (closed / "runs" / "tC2").exists()
