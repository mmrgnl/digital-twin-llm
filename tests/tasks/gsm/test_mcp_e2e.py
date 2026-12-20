"""Сквозные эпизоды на цепи 01: каркас → McpEnvironment → процесс сервера; демон + call."""

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

from dtllm.core.budget import Budget
from dtllm.core.episodes.protocol import SOCKET_ENV, request
from dtllm.core.harness import run_episode
from dtllm.core.llm.base import AgentReply, ScriptedStub
from dtllm.core.paths import REPO_ROOT
from dtllm.tasks.gsm.baselines import common_start
from dtllm.tasks.gsm.canon.load import load_chain
from dtllm.tasks.gsm.mcp_env import gsm_mcp_environment
from dtllm.tasks.gsm.model.evaluate import evaluate

CANON = REPO_ROOT / "canon" / "A" / "chain_01.yaml"


def read_journal(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize("tools", ["graph", "flat"])
def test_harness_through_mcp_environment(tmp_path, tools):
    chain = load_chain("01")
    start = common_start(chain, "moncayo")
    log = tmp_path / "ep.jsonl"
    stage = chain.stages[0].id
    first = (
        AgentReply("get_stage", {"id": stage}) if tools == "graph" else AgentReply("get_instance", {"limit": 5})
    )
    model = ScriptedStub([
        AgentReply("get_summary"), first, AgentReply("get_current"),
        AgentReply("evaluate", start),
        AgentReply("evaluate", {"S": "bad", "SI": {}}),  # неверные аргументы: тоже списывают оценку
        AgentReply("evaluate_patch", {"changes": {stage: {"S": 10**6}}}),  # недопустимое
        AgentReply("finish", {"solution_id": "sol999"}),  # отклонён сервером, эпизод продолжается
        AgentReply("finish", {"solution_id": "sol1"}),
    ])
    with gsm_mcp_environment(CANON, model="moncayo", feedback="on", tools=tools, budget=5, log=log) as env:
        assert {s.name for s in env.tool_specs()} >= {"get_summary", "evaluate", "evaluate_patch", "finish", "best_so_far"}
        result = run_episode(env, model, Budget(max_evaluations=5, max_reads=20, max_model_calls=20))
    assert result.stop_reason == "finished"
    assert result.counters["evaluations"] == 3 and result.counters["reads"] == 3
    assert result.best_score == pytest.approx(evaluate(chain, start, "moncayo").cost)
    records = read_journal(log)
    calls = [r for r in records if r["event"] == "call"]
    assert [r["tool"] for r in calls][:4] == ["get_summary", "get_stage" if tools == "graph" else "get_instance",
                                              "get_current", "evaluate"]
    assert sum(r["charged"] for r in calls) == 3
    assert records[-1]["event"] == "episode_end" and records[-1]["submitted"] == "sol1"
    assert records[-1]["evaluations_used"] == 3
    assert [r["is_error"] for r in calls if r["tool"] == "finish" or r["tool"] == "submit"] == [True, False]


def test_budget_exhausted_over_stdio(tmp_path):
    chain = load_chain("01")
    start = common_start(chain, "corrected")
    log = tmp_path / "ep.jsonl"
    with gsm_mcp_environment(CANON, model="corrected", feedback="off", tools="graph", budget=1, log=log) as env:
        env.tool_specs()
        first = env.call("evaluate", start)
        assert first == {"solution_id": "sol1", "feasible": True, "budget_remaining": 0}
        from dtllm.core.environment import ToolError

        with pytest.raises(ToolError, match="бюджет исчерпан"):
            env.call("evaluate", start)
        assert env.call("best_so_far", {}) == {"solution_id": "sol1", "basis": "last_feasible"}
    calls = [r for r in read_journal(log) if r["event"] == "call"]
    assert calls[-2]["result"]["error"] == "бюджет исчерпан" and calls[-2]["charged"] is False


@pytest.fixture
def daemon():
    tmp = tempfile.mkdtemp(prefix="dtl")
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
    yield sock, tmp
    try:
        request(sock, {"op": "shutdown"}, timeout=5)
    except OSError:
        pass
    proc.wait(timeout=20)


def test_episode_through_daemon_and_call(daemon, tmp_path):
    sock, _ = daemon
    chain = load_chain("01")
    start = common_start(chain, "moncayo")
    log = tmp_path / "ep.jsonl"
    env = {**os.environ, SOCKET_ENV: sock}
    reg = subprocess.run(
        [sys.executable, "-m", "dtllm.tasks.gsm.episode_register", "--canon", str(CANON), "--model", "moncayo",
         "--feedback", "on", "--tools", "graph", "--budget", "4", "--log", str(log), "--socket", sock],
        capture_output=True, text=True, env=env, timeout=60, check=True,
    )
    token = reg.stdout.strip()
    assert token and " " not in token

    def agent(*args):
        run = subprocess.run([sys.executable, "-m", "dtllm.core.episodes.call", token, *args],
                             capture_output=True, text=True, env=env, timeout=60)
        return run.returncode, json.loads(run.stdout)

    code, tools = agent("tools")
    names = {t["name"] for t in tools}
    assert code == 0 and {"get_summary", "list_stages", "evaluate", "evaluate_patch", "submit"} <= names
    code, summary = agent("get_summary")
    assert summary["budget"]["remaining"] == 4 and summary["n_stages"] == 8
    code, res = agent("evaluate", json.dumps(start))
    assert code == 0 and res["feasible"] and res["solution_id"] == "sol1" and "cost" in res
    code, res = agent("evaluate_patch", json.dumps({"changes": {chain.stages[0].id: {"S": 10**6}}}))
    assert code == 0 and res["feasible"] is False and res["violations"]
    code, err = agent("submit", '{"solution_id": "sol2"}')
    assert code == 1 and "error" in err
    code, res = agent("submit", '{"solution_id": "sol1"}')
    assert code == 0 and res == {"submitted": "sol1", "episode": "closed"}
    code, err = agent("get_summary")
    assert code == 1 and "закрыт" in err["error"]
    # агент через call видит только токен: в выводе нет путей, имён файла и журнала
    blob = json.dumps([tools, summary, res])
    for needle in (str(CANON), "chain_01", str(log), str(tmp_path), "MSOM", '"source":', "parent_chain", "seed_id"):
        assert needle not in blob
    assert request(sock, {"op": "close", "token": token})["ok"]
    records = read_journal(log)
    end = [r for r in records if r["event"] == "episode_end"]
    assert len(end) == 1 and end[0]["submitted"] == "sol1"
    driver = read_journal(log.with_suffix(".driver.jsonl"))
    assert driver[0]["event"] == "register" and driver[-1]["event"] == "close"
    assert token not in log.with_suffix(".driver.jsonl").read_text(encoding="utf-8")
