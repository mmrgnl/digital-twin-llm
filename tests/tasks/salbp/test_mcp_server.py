"""Контракт инструментов MCP-сервера B (логика эпизода без транспорта)."""

import json
import subprocess
import sys

import pytest

from dtllm.tasks.salbp.exact.cpsat import solve
from dtllm.tasks.salbp.mcp_server.episode import Episode
from dtllm.tasks.salbp.mcp_server.journal import Journal
from dtllm.tasks.salbp.model.evaluate import evaluate
from dtllm.tasks.salbp.model.start import common_start

HIDDEN = ("source", "instance_id", "set", "name", "md5", "parent", "perturbation", "seed_id", "file", "lower_bound",
          "lb1", "optimum", "m_star")


def make(inst, feedback=True, tools="graph", budget=5, journal=None):
    return Episode(inst, feedback=feedback, tools=tools, budget=budget, journal=journal)


def ok(ep, name, **args):
    payload, is_error = ep.call(name, args)
    assert not is_error, payload
    return payload


def fail(ep, name, **args):
    payload, is_error = ep.call(name, args)
    assert is_error
    return payload["error"]


def as_args(assignment):
    return {"assignment": {str(k): v for k, v in assignment.items()}}


def test_tool_sets_by_mode(small_inst):
    graph = {t.name: t.kind for t in make(small_inst, tools="graph").tool_defs}
    flat = {t.name: t.kind for t in make(small_inst, tools="flat").tool_defs}
    common = {"get_summary": "read", "get_current": "read", "reset": "read", "best_so_far": "read",
              "evaluate": "evaluate", "evaluate_patch": "evaluate", "submit": "finish"}
    assert graph == {**common, "list_tasks": "read", "get_task": "read", "get_neighbors": "read", "get_subgraph": "read"}
    assert flat == {**common, "get_instance": "read"}
    assert "Неизвестный инструмент" in fail(make(small_inst, tools="flat"), "get_task", id=1)
    assert "Неизвестный инструмент" in fail(make(small_inst, tools="graph"), "get_instance")


@pytest.mark.parametrize("feedback", [True, False])
def test_summary_no_leaks(small_inst, feedback):
    ep = make(small_inst, feedback=feedback, budget=7)
    s = ok(ep, "get_summary")
    assert (s["n_tasks"], s["n_edges"], s["cycle_time"]) == (small_inst.n, len(small_inst.edges), small_inst.cycle_time)
    assert s["total_task_time"] == small_inst.total_time and s["budget"]["remaining"] == 7
    assert s["feedback"] == ("n_stations" if feedback else "feasibility_only")
    blob = json.dumps(s)
    for key in HIDDEN:
        assert f'"{key}"' not in blob
    assert "jackson" not in blob.lower()


def test_graph_tools_match_instance(medium_inst):
    inst = medium_inst
    ep = make(inst)
    items, offset = [], 0
    while True:
        page = ok(ep, "list_tasks", offset=offset, limit=20)
        items += page["items"]
        offset += page["limit"]
        if offset >= page["total"]:
            break
    assert [i["id"] for i in items] == list(range(1, inst.n + 1))
    assert [i["time"] for i in items] == list(inst.times)
    sinks = ok(ep, "list_tasks", only="sink")["items"]
    assert {i["id"] for i in sinks} == {v for v in range(1, inst.n + 1) if not inst.succs[v - 1]}
    big = ok(ep, "list_tasks", min_time=max(inst.times))["items"]
    assert all(i["time"] == max(inst.times) for i in big)
    for v in (1, inst.n // 2, inst.n):
        t = ok(ep, "get_task", id=v)
        assert t["time"] == inst.times[v - 1] and sorted(t["predecessors"]) == sorted(inst.preds[v - 1])
        assert t["earliest_station"] >= 1 and t["positional_weight"] >= t["time"]
        nb = ok(ep, "get_neighbors", id=v)
        assert nb["successors"] == list(inst.succs[v - 1])
    sg = ok(ep, "get_subgraph", id=1, depth=2, limit=10)
    ids = {n["id"] for n in sg["nodes"]}
    assert 1 in ids and len(ids) <= 10 and all(a in ids and b in ids for a, b in sg["edges"])
    assert "Неизвестная задача" in fail(ep, "get_task", id=inst.n + 1)
    assert fail(ep, "get_task", id="1")
    assert "Лишние" in fail(ep, "get_task", id=1, extra=2)


def test_flat_instance_paging(medium_inst):
    ep = make(medium_inst, tools="flat")
    seen = []
    offset = 0
    while True:
        page = ok(ep, "get_instance", offset=offset, limit=200)
        seen += page["items"]
        offset += page["limit"]
        if offset >= page["total"]:
            break
    assert sum(i["type"] == "task" for i in seen) == medium_inst.n
    assert sorted((i["from"], i["to"]) for i in seen if i["type"] == "edge") == sorted(medium_inst.edges)


def test_evaluate_budget_and_feedback(small_inst):
    inst = small_inst
    start = common_start(inst)
    ep = make(inst, budget=3)
    r = ok(ep, "evaluate", **as_args(start))
    assert r["feasible"] and r["n_stations"] == inst.n and r["solution_id"] == "sol1" and r["budget_remaining"] == 2
    assert r["station_loads"] == list(evaluate(inst, start).loads) and r["idle_time"] == evaluate(inst, start).idle_time
    bad = ok(ep, "evaluate_patch", changes={"1": 10**6})  # неверное назначение: оценено, списано
    assert bad["feasible"] is False and bad["violations"] and "n_stations" not in bad and bad["budget_remaining"] == 1
    assert "ключ id задачи" in fail(ep, "evaluate", assignment={"1": "a"})
    assert ep.remaining == 0  # неверные аргументы тоже списали
    assert fail(ep, "evaluate", **as_args(start)) == "бюджет исчерпан"
    assert ep.remaining == 0
    # чтение работает и после исчерпания
    assert ok(ep, "best_so_far") == {"solution_id": "sol1", "n_stations": inst.n, "basis": "best"}


def test_feedback_off_hides_quality(small_inst):
    inst = small_inst
    ep = make(inst, feedback=False, budget=4)
    opt = solve(inst, 10).assignment
    r1 = ok(ep, "evaluate", **as_args(common_start(inst)))
    r2 = ok(ep, "evaluate", **as_args(opt))
    assert r1 == {"solution_id": "sol1", "feasible": True, "budget_remaining": 3}
    assert "n_stations" not in r2 and "station_loads" not in r2
    bad = ok(ep, "evaluate_patch", changes={"1": 10**6})
    assert bad["feasible"] is False and "violations" not in bad
    assert ok(ep, "best_so_far") == {"solution_id": "sol2", "basis": "last_feasible"}


def test_patch_updates_working_solution(small_inst):
    inst = small_inst
    ep = make(inst, budget=6)
    cur = ok(ep, "get_current", limit=200)
    assert cur["solution_id"] is None and {r["id"]: r["station"] for r in cur["items"]} == common_start(inst)
    sol = solve(inst, 10).assignment
    ok(ep, "evaluate", **as_args(sol))
    cur = ok(ep, "get_current", limit=200)
    assert cur["solution_id"] == "sol1" and {r["id"]: r["station"] for r in cur["items"]} == sol
    t = max(range(1, inst.n + 1), key=lambda v: sol[v])
    patched = ok(ep, "evaluate_patch", changes={str(t): sol[t]})  # без изменений
    assert patched["feasible"] and patched["n_stations"] == evaluate(inst, sol).n_stations
    assert ok(ep, "reset")["reset"] is True
    assert {r["id"]: r["station"] for r in ok(ep, "get_current", limit=200)["items"]} == common_start(inst)
    assert "Неизвестная задача" in fail(ep, "evaluate_patch", changes={"999": 1})


def test_argument_validation_costs_budget(small_inst):
    ep = make(small_inst, budget=6)
    for args in ({"assignment": "x"}, {"assignment": {"a": 1}}, {"assignment": {"1": 1.5}}, {"assignment": {"1": True}},
                 {}):
        before = ep.remaining
        payload, err = ep.call("evaluate", args)
        assert err and ep.remaining == before - 1
    payload, err = ep.call("evaluate", [1, 2])
    assert err and "объект" in payload["error"]


def test_submit_rules_and_journal(small_inst, tmp_path):
    inst = small_inst
    log = tmp_path / "ep.jsonl"
    journal = Journal(log)
    ep = make(inst, budget=4, journal=journal)
    sol = solve(inst, 10).assignment
    ok(ep, "evaluate", **as_args(sol))
    ok(ep, "evaluate_patch", changes={"1": 10**6})
    assert "такого оценённого" in fail(ep, "submit", solution_id="sol9")
    assert "только допустимое" in fail(ep, "submit", solution_id="sol2")
    assert ok(ep, "submit", solution_id="sol1") == {"submitted": "sol1", "episode": "closed"}
    assert "закрыт" in fail(ep, "get_summary")
    assert ep.best_solution() == (evaluate(inst, sol).n_stations, sol)
    journal.close()
    records = [json.loads(line) for line in log.read_text().splitlines()]
    end = [r for r in records if r["event"] == "episode_end"]
    assert records[0]["event"] == "episode_start" and len(end) == 1
    assert end[0]["submitted"] == "sol1" and end[0]["evaluations_used"] == 2
    calls = [r for r in records if r["event"] == "call"]
    assert sum(r["charged"] for r in calls) == 2
    assert calls[0]["internal_cost"] == evaluate(inst, sol).n_stations and calls[0]["solution"]


def test_server_modules_do_not_import_private_layers():
    code = ("import sys; import dtllm.tasks.salbp.mcp_server.episode, dtllm.tasks.salbp.mcp_server.server;"
            "bad=[m for m in sys.modules if m.startswith(('dtllm.tasks.salbp.split','dtllm.tasks.salbp.perturb',"
            "'dtllm.tasks.salbp.exact','dtllm.tasks.salbp.reference','dtllm.tasks.salbp.search','dtllm.tasks.gsm'))];"
            "print(bad); sys.exit(1 if bad else 0)")
    run = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
