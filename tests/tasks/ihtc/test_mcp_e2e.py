"""Сквозные эпизоды C: каркас через MCP (stdio), демон эпизодов + агентская команда call."""

import json
import os
import subprocess
import sys
import tempfile
import time

import pytest

from dtllm.core.budget import Budget
from dtllm.core.environment import ToolError
from dtllm.core.episodes.protocol import SOCKET_ENV, request
from dtllm.core.harness import run_episode
from dtllm.core.llm.base import AgentReply, ScriptedStub
from dtllm.tasks.ihtc.mcp_env import ihtc_mcp_environment
from dtllm.tasks.ihtc.paths import CANON_C_DIR

TOY = CANON_C_DIR / "toy.yaml"
SKIP = {"changes": [{"patient": "p0", "skip": True}]}


def read_journal(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_harness_through_mcp_stdio(tmp_path):
    log = tmp_path / "ep.jsonl"
    model = ScriptedStub([
        AgentReply("get_problem"), AgentReply("evaluate", SKIP), AgentReply("finish", {"solution_id": "start"}),
    ])
    with ihtc_mcp_environment(TOY, budget=2, log=log) as env:
        result = run_episode(env, model, Budget(max_evaluations=2, max_reads=5, max_model_calls=10))
    assert result.stop_reason == "finished" and result.best_score is not None
    records = read_journal(log)
    assert records[-1]["event"] == "episode_end" and records[-1]["submitted"] == "start"
    assert records[-1]["best_internal_cost"] == result.best_score


def test_same_bytes_and_budget_over_stdio(tmp_path):
    def run(log):
        with ihtc_mcp_environment(TOY, budget=1, log=log) as env:
            env.tool_specs()
            out = [env.call("get_problem", {}), env.call("evaluate", SKIP)]
            with pytest.raises(ToolError, match="бюджет исчерпан"):
                env.call("evaluate", SKIP)
            out.append(env.call("get_plan", {"which": "current"}))
        return json.dumps(out, ensure_ascii=False).encode()

    assert run(tmp_path / "a.jsonl") == run(tmp_path / "b.jsonl")


@pytest.fixture
def daemon():
    tmp = tempfile.mkdtemp(prefix="dtc")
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


def test_episode_through_daemon_and_call(daemon, tmp_path):
    log = tmp_path / "ep.jsonl"
    env = {**os.environ, SOCKET_ENV: daemon}
    reg = subprocess.run(
        [sys.executable, "-m", "dtllm.tasks.ihtc.episode_register", "--canon", str(TOY), "--budget", "3",
         "--log", str(log), "--socket", daemon],
        capture_output=True, text=True, env=env, timeout=60, check=True,
    )
    token = reg.stdout.strip()

    def agent(*args):
        run = subprocess.run([sys.executable, "-m", "dtllm.core.episodes.call", token, *args],
                             capture_output=True, text=True, env=env, timeout=60)
        return run.returncode, json.loads(run.stdout)

    code, tools = agent("tools")
    assert code == 0 and {t["name"] for t in tools} == {"get_problem", "get_nurses", "get_plan", "history",
                                                       "evaluate", "submit"}
    code, problem = agent("get_problem")
    assert code == 0 and problem["budget"]["remaining"] == 3
    code, res = agent("evaluate", json.dumps(SKIP))
    assert code == 0 and res["feasible"] and res["budget_remaining"] == 2
    code, err = agent("submit", '{"solution_id": "sol9"}')
    assert code == 1 and "error" in err
    code, done = agent("submit", '{"solution_id": "start"}')
    assert code == 0 and done["episode"] == "closed"
    code, err = agent("get_problem")
    assert code == 1 and "закрыт" in err["error"]
    blob = json.dumps([tools, problem, res, done, err], ensure_ascii=False).lower()
    for needle in ("toy", str(tmp_path).lower(), "canon", "proven", "instance_id"):
        assert needle not in blob
    assert request(daemon, {"op": "close", "token": token})["ok"]
    end = [r for r in read_journal(log) if r["event"] == "episode_end"]
    assert len(end) == 1 and end[0]["submitted"] == "start"
