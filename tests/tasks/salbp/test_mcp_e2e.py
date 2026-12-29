"""Сквозные эпизоды B: каркас в процессе, каркас через MCP (stdio), демон эпизодов + агентская команда call."""

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

from dtllm.core.budget import Budget
from dtllm.core.environment import ToolError
from dtllm.core.episodes.protocol import SOCKET_ENV, request
from dtllm.core.harness import run_episode
from dtllm.core.llm.base import AgentReply, ScriptedStub
from dtllm.tasks.salbp.environment import SalbpEnvironment
from dtllm.tasks.salbp.exact.cpsat import solve
from dtllm.tasks.salbp.mcp_env import salbp_mcp_environment
from dtllm.tasks.salbp.model.evaluate import evaluate
from dtllm.tasks.salbp.model.start import common_start

from .conftest import SMALL


def assignment_args(a):
    return {"assignment": {str(k): v for k, v in a.items()}}


def read_journal(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def script(inst, tools):
    start, opt = common_start(inst), solve(inst, 10).assignment
    first = AgentReply("get_task", {"id": 1}) if tools == "graph" else AgentReply("get_instance", {"limit": 5})
    return start, opt, ScriptedStub([
        AgentReply("get_summary"), first, AgentReply("get_current"),
        AgentReply("evaluate", assignment_args(start)),
        AgentReply("evaluate", {"assignment": "bad"}),  # неверные аргументы: тоже списывают оценку
        AgentReply("evaluate_patch", {"changes": {"1": 10**6}}),  # недопустимое
        AgentReply("evaluate", assignment_args(opt)),
        AgentReply("finish", {"solution_id": "sol999"}),  # отклонён, эпизод продолжается
        AgentReply("finish", {"solution_id": "sol3"}),
    ])


@pytest.mark.parametrize("tools", ["graph", "flat"])
def test_harness_in_process_environment(small_inst, tools):
    inst = small_inst
    start, opt, model = script(inst, tools)
    env = SalbpEnvironment(inst, tools=tools, budget=6)
    assert {s.kind for s in env.tool_specs()} == {"read", "evaluate", "finish"}
    assert [s.name for s in env.tool_specs() if s.kind == "finish"] == ["finish"]
    result = run_episode(env, model, Budget(max_evaluations=6, max_reads=20, max_model_calls=20))
    assert result.stop_reason == "finished"
    assert result.counters["evaluations"] == 4 and result.counters["reads"] == 3
    assert result.best_score == evaluate(inst, opt).n_stations
    assert result.best_solution["assignment"] == {str(k): v for k, v in sorted(opt.items())}


def test_environment_brief_is_neutral(small_inst):
    env = SalbpEnvironment(small_inst, tools="graph", feedback=False, budget=3)
    blob = json.dumps({"brief": env.brief(), "prompt": env.system_prompt(),
                       "tools": [s.description for s in env.tool_specs()]}, ensure_ascii=False).lower()
    for needle in ("jackson", "scholl", "otto", "n20", "canon", "optimum", "оптимум", "нижняя граница", "lb1",
                   small_inst.instance_id.lower(), small_inst.set):
        assert needle not in blob
    assert env.brief() == {"family": "line_balancing", "tools": "graph", "feedback": "off"}
    assert env.task_id.startswith("salbp-")  # task_id для журнала оркестратора, агенту не показывается
    with pytest.raises(ToolError):
        env.call("get_task", {"id": 10**6})
    assert env.best() == (None, None)


@pytest.mark.parametrize("tools", ["graph", "flat"])
def test_harness_through_mcp_stdio(small_inst, tmp_path, tools):
    inst = small_inst
    start, opt, model = script(inst, tools)
    log = tmp_path / "ep.jsonl"
    with salbp_mcp_environment(SMALL, feedback="on", tools=tools, budget=6, log=log) as env:
        assert {s.name for s in env.tool_specs()} >= {"get_summary", "evaluate", "evaluate_patch", "finish", "best_so_far"}
        result = run_episode(env, model, Budget(max_evaluations=6, max_reads=20, max_model_calls=20))
    assert result.stop_reason == "finished"
    assert result.counters["evaluations"] == 4 and result.counters["reads"] == 3
    assert result.best_score == evaluate(inst, opt).n_stations
    records = read_journal(log)
    calls = [r for r in records if r["event"] == "call"]
    assert [r["tool"] for r in calls][:4] == ["get_summary", "get_task" if tools == "graph" else "get_instance",
                                              "get_current", "evaluate"]
    assert sum(r["charged"] for r in calls) == 4
    end = records[-1]
    assert end["event"] == "episode_end" and end["submitted"] == "sol3" and end["evaluations_used"] == 4
    assert [r["is_error"] for r in calls if r["tool"] == "submit"] == [True, False]


def test_budget_exhausted_over_stdio(small_inst, tmp_path):
    start = common_start(small_inst)
    log = tmp_path / "ep.jsonl"
    with salbp_mcp_environment(SMALL, feedback="off", tools="graph", budget=1, log=log) as env:
        env.tool_specs()
        first = env.call("evaluate", assignment_args(start))
        assert first == {"solution_id": "sol1", "feasible": True, "budget_remaining": 0}
        with pytest.raises(ToolError, match="бюджет исчерпан"):
            env.call("evaluate", assignment_args(start))
        assert env.call("best_so_far", {}) == {"solution_id": "sol1", "basis": "last_feasible"}
    calls = [r for r in read_journal(log) if r["event"] == "call"]
    assert calls[-2]["result"]["error"] == "бюджет исчерпан" and calls[-2]["charged"] is False


@pytest.fixture
def daemon():
    tmp = tempfile.mkdtemp(prefix="dtb")
    sock = os.path.join(tmp, "s.sock")
    proc = subprocess.Popen([sys.executable, "-m", "dtllm.core.episodes.daemon", "--socket", sock],
                            stderr=subprocess.DEVNULL)
    for _ in range(100):
        if os.path.exists(sock):
            try:
                if request(sock, {"op": "ping"}, timeout=2).get("ok"):
                    break
            except OSError:
                pass
        time.sleep(0.1)
    else:
        proc.kill()
        raise RuntimeError("демон не запустился")
    yield sock
    try:
        request(sock, {"op": "shutdown"}, timeout=5)
    except OSError:
        pass
    proc.wait(timeout=20)


def test_episode_through_daemon_and_call(daemon, small_inst, tmp_path):
    sock = daemon
    inst = small_inst
    start, opt = common_start(inst), solve(inst, 10).assignment
    log = tmp_path / "ep.jsonl"
    env = {**os.environ, SOCKET_ENV: sock}
    reg = subprocess.run(
        [sys.executable, "-m", "dtllm.tasks.salbp.episode_register", "--canon", str(SMALL), "--feedback", "on",
         "--tools", "graph", "--budget", "4", "--log", str(log), "--socket", sock],
        capture_output=True, text=True, env=env, timeout=60, check=True,
    )
    token = reg.stdout.strip()
    assert token and " " not in token

    def agent(*args):
        run = subprocess.run([sys.executable, "-m", "dtllm.core.episodes.call", token, *args],
                             capture_output=True, text=True, env=env, timeout=60)
        return run.returncode, json.loads(run.stdout)

    code, tools = agent("tools")
    assert code == 0 and {"get_summary", "list_tasks", "evaluate", "evaluate_patch", "submit"} <= {t["name"] for t in tools}
    code, summary = agent("get_summary")
    assert summary["budget"]["remaining"] == 4 and summary["n_tasks"] == inst.n
    code, task = agent("get_task", '{"id": 1}')
    assert code == 0 and task["time"] == inst.times[0]
    code, res = agent("evaluate", json.dumps(assignment_args(start)))
    assert code == 0 and res["feasible"] and res["solution_id"] == "sol1" and res["n_stations"] == inst.n
    code, res = agent("evaluate", json.dumps(assignment_args(opt)))
    assert code == 0 and res["feasible"] and res["n_stations"] == evaluate(inst, opt).n_stations
    code, res = agent("evaluate_patch", json.dumps({"changes": {"1": 10**6}}))
    assert code == 0 and res["feasible"] is False and res["violations"]
    code, err = agent("submit", '{"solution_id": "sol3"}')
    assert code == 1 and "error" in err
    code, res = agent("submit", '{"solution_id": "sol2"}')
    assert code == 0 and res == {"submitted": "sol2", "episode": "closed"}
    code, err = agent("get_summary")
    assert code == 1 and "закрыт" in err["error"]
    blob = json.dumps([tools, summary, task, res])  # агент через call видит только токен
    for needle in (str(SMALL), "jackson", str(log), str(tmp_path), '"source":', "perturbation", "seed_id", "md5"):
        assert needle not in blob
    assert request(sock, {"op": "close", "token": token})["ok"]
    records = read_journal(log)
    end = [r for r in records if r["event"] == "episode_end"]
    assert len(end) == 1 and end[0]["submitted"] == "sol2"
    driver = read_journal(log.with_suffix(".driver.jsonl"))
    assert driver[0]["event"] == "register" and driver[-1]["event"] == "close"
    assert token not in log.with_suffix(".driver.jsonl").read_text(encoding="utf-8")
