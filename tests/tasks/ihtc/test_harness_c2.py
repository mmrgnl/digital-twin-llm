"""Каркас C2: минимум оценок перед сдачей, пакетная оценка `evaluate_batch`, промпт и план c2; c1 не меняется."""

import asyncio
import hashlib
import json
import random
import shlex
from pathlib import Path

import pytest

from dtllm.core.environment import ToolError
from dtllm.core.episodes.protocol import request
from dtllm.tasks.ihtc import analysis_report
from dtllm.tasks.ihtc.environment import IhtcEnvironment
from dtllm.tasks.ihtc.canon.convert import from_canon, to_canon
from dtllm.tasks.ihtc.mcp_command import server_argv
from dtllm.tasks.ihtc.mcp_server.episode import MAX_BATCH_ANSWER, Episode, load_instance
from dtllm.tasks.ihtc.mcp_server.journal import Journal
from dtllm.tasks.ihtc.mcp_server.server import WardServer
from dtllm.tasks.ihtc.model.instance import Instance
from dtllm.tasks.ihtc.paths import CANON_C_DIR
from dtllm.tasks.ihtc.runs import audit as audit_mod
from dtllm.tasks.ihtc.runs import collect as collect_mod
from dtllm.tasks.ihtc.runs import prompt as prompt_mod
from dtllm.tasks.ihtc.runs import workflow_script as wf
from dtllm.tasks.ihtc.runs.baselines import run_baselines
from dtllm.tasks.ihtc.runs.plan import PlanError, load_plan, parse_plan
from dtllm.tasks.ihtc.runs.prepare import plan_grid, prepare, render_grid
from dtllm.tasks.ihtc.runs.units import RunContext, list_run_units
from dtllm.tasks.ihtc.split import select

from .test_mcp_server import HIDDEN, fail, ok, random_changes
from .test_runs_c3 import WRAP, _call, _transcript, _tune_dir, ctx_run, daemon, world  # noqa: F401 (фикстуры)
from .world import changes_to

ROOT = Path(__file__).resolve().parents[3]
# Снимок ответов, описаний инструментов, журнала и промпта c1, снятый до появления каркаса c2.
C1_SNAPSHOT = "b5e531553568af7b29a33d8b8d2d35f08d38ee10395e5e2cbab3fe934cf9eaf7"


def c1_snapshot(tmp_path):
    out = []
    for name in ("toy", "small01"):
        inst = load_instance(CANON_C_DIR / f"{name}.yaml")
        log = tmp_path / f"{name}.jsonl"
        journal = Journal(log)
        ep = Episode(inst, budget=4, journal=journal)
        first = inst.patients[0].id
        crowd = [{"patient": x.id, "day": 0, "room": inst.room_ids[0], "theater": inst.theater_ids[0]}
                 for x in inst.patients]
        calls = [("get_problem", {}), ("get_nurses", {}), ("get_plan", {}), ("history", {}),
                 ("evaluate", {"changes": [{"patient": first, "skip": True}]}), ("evaluate", {"changes": []}),
                 ("evaluate", {"base": "start", "changes": crowd}), ("evaluate_batch", {"candidates": []}),
                 ("evaluate", {"changes": [{"patient": first, "skip": True}]}), ("evaluate", {}),
                 ("submit", {"solution_id": "sol9"}), ("submit", {"solution_id": "start"}), ("history", {})]
        answers = [ep.call(n, a) for n, a in calls]
        ep.finish("closed")
        journal.close()
        records = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
        for r in records:
            for key in ("ts", "t", "seconds", "eval_seconds"):
                r.pop(key, None)
        tools = [t.model_dump(mode="json", by_alias=True) for t in asyncio.run(WardServer(ep).list_tools())]
        out.append([answers, records, tools])
    out.append(prompt_mod.render_agent_prompt("TOK", 30, call_prefix="/x/epc"))
    return hashlib.sha256(json.dumps(out, ensure_ascii=False).encode("utf-8")).hexdigest()


def big_instance():
    return Instance(from_canon(to_canon(select.generate_data(3, (14, 7, 3)), "u")))


def size(payload):
    return len(json.dumps(payload, ensure_ascii=False))


def crowd_changes(inst):
    return [{"patient": x.id, "day": 0, "room": inst.room_ids[0], "theater": inst.theater_ids[0]}
            for x in inst.patients]


# ---------- c1 без изменений ----------

def test_c1_is_byte_identical_without_new_parameters(tmp_path):
    assert c1_snapshot(tmp_path) == C1_SNAPSHOT
    assert server_argv("x.yaml", budget=3) == server_argv("x.yaml", budget=3, min_evaluations=0, batch=False)
    assert not {"--batch", "--min-evaluations"} & set(server_argv("x.yaml", budget=3))
    assert server_argv("x.yaml", budget=3, min_evaluations=2, batch=True)[-3:] == ["--min-evaluations", "2", "--batch"]


# ---------- минимум оценок ----------

def test_submit_waits_for_minimum(tmp_path):
    inst = load_instance(CANON_C_DIR / "toy.yaml")
    log = tmp_path / "m.jsonl"
    journal = Journal(log)
    ep = Episode(inst, budget=5, min_evaluations=3, journal=journal)
    budget = ok(ep, "get_problem")["budget"]
    assert budget["min_evaluations"] == 3 and "после 3 списанных оценок" in budget["rule"]
    submit = next(t for t in ep.tool_defs if t.name == "submit")
    assert "после 3 списанных оценок" in submit.description
    assert "evaluate_batch" not in {t.name for t in ep.tool_defs}
    error = fail(ep, "submit", solution_id="start")
    start_cost = ok(ep, "history")["rows"][0][2]
    for part in ("потрачено оценок 0", "не меньше 3", "осталось в бюджете 5", f"start, стоимость {start_cost}",
                 "крупнейшим источникам штрафа", "не закрыт"):
        assert part in error, part
    assert ep.remaining == 5 and not ep.closed
    skip = {"changes": [{"patient": "p0", "skip": True}]}
    ok(ep, "evaluate", **skip)
    fail(ep, "evaluate", changes=[])        # неверная оценка тоже списана и считается
    assert "потрачено оценок 2" in fail(ep, "submit", solution_id="sol9")
    ok(ep, "evaluate", **skip)
    assert ok(ep, "submit", solution_id="start")["episode"] == "closed"
    journal.close()
    records = [json.loads(line) for line in log.read_text().splitlines()]
    assert records[0]["min_evaluations"] == 3 and "batch" not in records[0]
    rejected = [r for r in records if r.get("rejected_submit")]
    assert len(rejected) == 2 and all(r["is_error"] and not r["charged"] for r in rejected)
    out = collect_mod.episode_outcome(records, inst, _start(inst))
    assert (out["rejected_submits"], out["parse_errors"], out["evaluations_used"], out["finished"],
            out["batch_calls"]) == (2, 1, 3, True, 0)


def test_submit_after_exhausted_budget_and_bad_minimum():
    inst = load_instance(CANON_C_DIR / "toy.yaml")
    ep = Episode(inst, budget=2, min_evaluations=2, batch=True)
    ok(ep, "evaluate_batch", candidates=[[{"patient": "p0", "skip": True}]] * 5)
    assert ep.remaining == 0 and ok(ep, "submit", solution_id="start")["submitted"] == "start"
    for bad in (3, -1, True):
        with pytest.raises(ValueError):
            Episode(inst, budget=2, min_evaluations=bad)


def _start(inst):
    from dtllm.tasks.ihtc.model.start import start_plan

    return start_plan(inst)


# ---------- пакетная оценка ----------

@pytest.mark.parametrize("source", ["toy", "small02", "big"])
def test_batch_matches_single_evaluations_and_stays_compact(source):
    inst = big_instance() if source == "big" else load_instance(CANON_C_DIR / f"{source}.yaml")
    assert source != "big" or len(inst.patients) == 14
    batch_ep, single = Episode(inst, budget=200, batch=True), Episode(inst, budget=200)
    rng = random.Random(11)
    seen = set()
    for round_no in range(8):
        base = ["best", "start", "current"][round_no % 3]
        candidates = [random_changes(inst, rng, k=rng.choice([1, 1, 2, None])) for _ in range(9)]
        candidates.append(crowd_changes(inst))
        # base фиксируется на начало вызова: отдельным вызовам передаётся тот же id
        base_id = ok(single, "get_plan", which=base)["solution_id"]
        remaining = batch_ep.remaining
        answer = ok(batch_ep, "evaluate_batch", base=base, candidates=candidates)
        assert size(answer) <= MAX_BATCH_ANSWER
        assert answer["base"] == base_id and answer["budget_remaining"] == batch_ep.remaining == remaining - 10
        singles = [ok(single, "evaluate", base=base_id, changes=c) for c in candidates]
        for n, (row, one) in enumerate(zip(answer["results"], singles), 1):
            assert (row["n"], row["solution_id"], row["feasible"]) == (n, one["solution_id"], one["feasible"])
            seen.add(one["feasible"])
            if one["feasible"]:
                assert (row["cost"], row["vs_base"]) == (one["cost"], one["vs_base"])
            else:
                assert "cost" not in row and row["violations_by_kind"] == one["violations_by_kind"]
                shown = row.get("violations", [])
                assert len(shown) <= 3 and shown == one["violations"]["rows"][:len(shown)]
        assert (answer["best_id"], answer["best_cost"]) == (singles[-1]["best_id"], singles[-1]["best_cost"])
        feasible = [s for s in singles if s["feasible"]]
        if feasible:
            top = min(feasible, key=lambda s: s["cost"])
            best = answer["best_candidate"]
            assert best["solution_id"] == top["solution_id"] and best["breakdown"] == top["breakdown"]
            assert sum(r[5] for r in best["sources"]["rows"]) + best["sources_rest_sum"] == top["cost"]
        else:
            assert "best_candidate" not in answer
    assert False in seen and ok(batch_ep, "history") == ok(single, "history")
    all_bad = ok(batch_ep, "evaluate_batch", candidates=[crowd_changes(inst)] * 10)
    assert size(all_bad) <= MAX_BATCH_ANSWER


def test_batch_budget_errors_and_duplicates():
    inst = load_instance(CANON_C_DIR / "toy.yaml")
    ep = Episode(inst, budget=12, batch=True)
    assert [t.name for t in ep.tool_defs][4:6] == ["evaluate", "evaluate_batch"]
    assert "каждый кандидат списывает 1" in ok(ep, "get_problem")["budget"]["rule"]
    skip = [{"patient": "p0", "skip": True}]
    a = ok(ep, "evaluate_batch", candidates=[skip, [{"patient": "zz" * 500, "skip": True}], skip, "x"])
    rows = a["results"]
    assert a["budget_remaining"] == 8 and rows[0]["solution_id"] == "sol1"
    assert "Неизвестный пациент" in rows[1]["error"] and len(rows[1]["error"]) <= 160 and "changes" in rows[3]["error"]
    assert rows[2]["already_evaluated_as"] == "sol1" and rows[2]["solution_id"] == "sol2"
    assert rows[2]["cost"] == rows[0]["cost"]
    again = ok(ep, "evaluate_batch", base="start", candidates=[skip])
    assert again["results"][0]["already_evaluated_as"] == "sol1" and again["budget_remaining"] == 7
    # неверный вызов целиком списывает 1
    for n, args in enumerate(({}, {"candidates": []}, {"candidates": [skip] * 11},
                              {"candidates": [skip], "base": "sol99"}, {"candidates": [skip], "x": 1}), 1):
        assert fail(ep, "evaluate_batch", **args) and ep.remaining == 7 - n
    cut = ok(ep, "evaluate_batch", candidates=[skip] * 4)
    assert [r["n"] for r in cut["results"]] == [1, 2] and cut["not_evaluated"] == [3, 4]
    assert cut["budget_remaining"] == 0 and fail(ep, "evaluate_batch", candidates=[skip]) == "бюджет исчерпан"


def test_environment_passes_harness_options():
    env = IhtcEnvironment(load_instance(CANON_C_DIR / "toy.yaml"), budget=3, min_evaluations=2, batch=True)
    assert "evaluate_batch" in {t.name for t in env.tool_specs()}
    with pytest.raises(ToolError, match="не меньше 2"):
        env.finalize({"solution_id": "start"})
    env.call("evaluate_batch", {"candidates": [[{"patient": "p0", "skip": True}]] * 2})
    env.finalize({"solution_id": "start"})


def test_batch_no_leaks():
    ep = Episode(load_instance(CANON_C_DIR / "small01.yaml"), budget=8, batch=True, min_evaluations=8)
    pid = ep._inst.patients[0].id
    answers = [ep.call(n, a)[0] for n, a in (
        ("get_problem", {}), ("evaluate_batch", {"candidates": [[{"patient": pid, "skip": True}], "x"]}),
        ("evaluate_batch", {"candidates": []}), ("submit", {"solution_id": "start"}))]
    blob = json.dumps([answers, [(t.name, t.description, t.schema) for t in ep.tool_defs]], ensure_ascii=False).lower()
    for needle in (*HIDDEN, "exact", "reference"):
        assert needle not in blob, needle


def test_collect_on_batch_journal_matches_hand_calculation(world, tmp_path):
    unit = next(u for u in list_run_units("tune", world.ctx) if u.unit_id.endswith("-1"))
    inst = unit.load()
    log = tmp_path / "b.jsonl"
    journal = Journal(log)
    ep = Episode(inst, budget=8, batch=True, min_evaluations=8, journal=journal)
    optimal, crowd = changes_to(unit), crowd_changes(inst)
    first = ok(ep, "evaluate_batch", candidates=[crowd, "bad", optimal])      # оценки 1-3, улучшение на 3-й
    assert first["results"][2]["cost"] == unit.optimum
    ok(ep, "evaluate", base="start", changes=crowd)                            # оценка 4
    fail(ep, "submit", solution_id="sol3")
    fail(ep, "evaluate_batch", candidates=[])                                  # оценка 5 (весь вызов неверный)
    ok(ep, "evaluate_batch", candidates=[optimal] * 6)                         # оценки 6-8, остальные не считаются
    journal.close()                                                            # без сдачи
    records = [json.loads(line) for line in log.read_text().splitlines()]
    per_candidate = [r for r in records if r.get("tool") == "evaluate_batch" and "candidate" in r]
    assert len(per_candidate) == 6 and all(r["charged"] for r in per_candidate)
    assert all({"solution", "internal_cost", "solution_id", "nursing_proven"} <= set(r)
               for r in per_candidate if not r["is_error"])
    out = collect_mod.episode_outcome(records, inst, _start(inst))
    expected = {"cost": unit.optimum, "chosen": "sol2", "evaluations_used": 8, "best_at": 3, "evals_after_best": 5,
                "feasible_evaluations": 4, "parse_errors": 2, "batch_calls": 3, "rejected_submits": 1,
                "calls": 5, "score_mismatch": 0, "finished": False, "no_call": False}
    assert {k: out[k] for k in expected} == expected
    assert records[-1]["event"] == "call"


# ---------- промпт и план ----------

def test_prompt_c2():
    text, c1 = prompt_mod.template_text("agent_shell_c2"), prompt_mod.template_text()
    assert len(text) <= 1.4 * len(c1)
    rules = lambda t: t[t.index("Правила ("):]
    assert rules(text) == rules(c1) and text.split("Задача.")[0] == c1.split("Задача.")[0]
    for banned in ("/", "tmp", ".venv", "derived", "canon", "IHTC", "ihtc", "small", "toy", "p05", "closed",
                   "reference", "оптимум", "порог", "эталонн" + "ое значение"):
        assert banned not in text, banned
    assert not any(ch.isdigit() for ch in text)
    out = prompt_mod.render_agent_prompt("TOK", 31, call_prefix=WRAP, template="agent_shell_c2", min_evaluations=29)
    assert "{" not in out and "31 оценок" in out and "после 29 оценок" in out
    for word in ("evaluate_batch", "base=best", "точнее расчёта на бумаге", "минут хирурга и операционной",
                 "исходных файлов она не меняет"):
        assert word in out, word


def test_plan_harness(world):
    base = "version: 1\n{head}items:\n - {{part: tune, budget_k: 5, agent_models: [a]{extra}}}\n"
    plain = parse_plan(base.format(head="", extra="")).items[0]
    assert (plain.min_evaluations, plain.batch) == (0, False)
    full = parse_plan(base.format(head="template: agent_shell_c2\n",
                                  extra=", harness: {min_evaluations: 5, batch: true}")).items[0]
    assert (full.min_evaluations, full.batch) == (5, True)
    for head, extra in (("", ", harness: {min_evaluations: 6}"), ("", ", harness: {batch: 1}"),
                        ("", ", harness: {x: 1}"), ("template: agent_shell_c2\n", ""),
                        ("template: agent_shell_c2\n", ", harness: {batch: true}")):
        with pytest.raises(PlanError):
            parse_plan(base.format(head=head, extra=extra))
    plan = load_plan(ROOT / "experiments" / "ihtc" / "plan_pilot2_tune_C.yaml")
    old = load_plan(ROOT / "experiments" / "ihtc" / "plan_pilot_tune_C.yaml")
    it, was = plan.items[0], old.items[0]
    assert plan.template == "agent_shell_c2" and (it.min_evaluations, it.batch) == (30, True)
    assert (it.part, it.units, it.agent_models, it.repeats, it.budget_k, it.baseline_methods, it.baseline_seeds) == (
        was.part, was.units, was.agent_models, was.repeats, was.budget_k, was.baseline_methods, was.baseline_seeds)
    real = RunContext.default()
    if real.split_yaml.exists() and real.layout.public_canon.exists():
        grid = plan_grid(plan, real)
        assert grid["episodes_total"] == 40 and "min_evaluations 30, batch true" in render_grid(grid)


# ---------- сквозной путь c2 ----------

E2E = """
version: 1
template: agent_shell_c2
items:
  - name: e2e2
    part: tune
    agent_models: [stub]
    budget_k: 6
    harness: {min_evaluations: 4, batch: true}
    baselines: {methods: [local_search], seeds: 1}
"""


def test_end_to_end_c2(ctx_run):  # noqa: F811
    ctx, sock = ctx_run
    manifest = prepare(parse_plan(E2E), "e2eC2", ctx=ctx, socket=sock, lazy=True)
    eps = manifest["episodes"]
    assert manifest["prompt_template"] == "agent_shell_c2"
    assert all((e["min_evaluations"], e["batch"]) == (4, True) for e in eps)
    units = {u.unit_id: u for u in list_run_units("tune", ctx)}
    tdir = ctx.derived / "transcripts"
    tdir.mkdir()
    commands = {}
    for e in eps:
        unit, token = units[e["unit"]], e["token"]
        args = json.dumps({"base": "start", "candidates": [changes_to(unit), crowd_changes(unit.load())]})
        code, early = _call(sock, token, "submit", '{"solution_id":"start"}')
        assert code == 1 and "нужно не меньше 4" in early["error"]
        for _ in range(2):
            code, r = _call(sock, token, "evaluate_batch", args)
            assert code == 0 and r["results"][0]["cost"] == unit.optimum and size(r) <= MAX_BATCH_ANSWER
        assert _call(sock, token, "submit", '{"solution_id":"sol1"}')[0] == 0
        request(sock, {"op": "close", "token": token}, timeout=30)
        commands[e["episode"]] = f"{WRAP} {token} evaluate_batch {shlex.quote(args)}"
        assert commands[e["episode"]].endswith("]]}'")
        _transcript(tdir / f"agent-{e['episode']}.jsonl", token, commands[e["episode"]])
    report = audit_mod.audit(tdir, "e2eC2", ctx=ctx, call_prefix=WRAP)
    assert not report["invalid_tokens"] and not report["form_tokens"] and report["counts"]["ok"] == len(eps)
    summary = collect_mod.collect("e2eC2", ctx=ctx)
    row = summary["rows"][0]
    assert (row["rejected_submits"], row["batch_calls"], row["score_mismatch_episodes"]) == (3, 6, 0)
    assert row["mean_evaluations"] == 4 and row["mean_gap"] == 0
    md = (ctx.run_dir("e2eC2") / "summary.md").read_text(encoding="utf-8")
    assert "вызовов evaluate_batch" in md
    run_baselines(parse_plan(E2E), "e2eC2", ctx=ctx, tune_dir=_tune_dir(ctx.derived / "tune_k6", k=6))
    res, adir, _ = analysis_report.analyze_dir("e2eC2", ctx)
    assert (res["process"][0]["rejected_submits"], res["process"][0]["batch_calls"]) == (3, 6)
    assert "Отклонённых сдач и вызовов evaluate_batch" in (adir / "analysis.md").read_text(encoding="utf-8")
    out = prompt_mod.render_agent_prompt(eps[0]["token"], 6, call_prefix=WRAP, template="agent_shell_c2",
                                         min_evaluations=4)
    paths = wf.generate("e2eC2", ctx.derived / "wf", call_prefix=WRAP, ctx=ctx)
    data = json.loads(next(line for line in paths[0].read_text(encoding="utf-8").splitlines()
                           if line.startswith("const D = "))[len("const D = "):])
    assert data["templates"][0]["text"].replace(wf.PLACEHOLDER, eps[0]["token"]) == out
