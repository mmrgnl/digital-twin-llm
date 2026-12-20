"""Демон эпизодов, ctl и call на игрушечном сервере."""

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

from dtllm.core.episodes.ctl import register
from dtllm.core.episodes.protocol import SOCKET_ENV, request

TOY = str(Path(__file__).with_name("toy_server.py"))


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


def agent_call(sock: str, *args: str) -> tuple[int, object]:
    env = {**os.environ, SOCKET_ENV: sock}
    run = subprocess.run([sys.executable, "-m", "dtllm.core.episodes.call", *args], capture_output=True,
                         text=True, env=env, timeout=60)
    return run.returncode, json.loads(run.stdout)


def test_full_episode_through_daemon_and_call(daemon):
    sock, tmp = daemon
    log = Path(tmp) / "driver.jsonl"
    token = register(sock, f"{sys.executable} {TOY}", log)
    assert len(token) >= 24
    code, tools = agent_call(sock, token, "tools")
    assert code == 0 and {t["name"] for t in tools} == {"look", "guess", "best_so_far", "submit"}
    assert all(t["kind"] in ("read", "evaluate", "finish") and "input_schema" in t for t in tools)
    assert agent_call(sock, token, "look") == (0, {"hint": "число от 0 до 10"})
    assert agent_call(sock, token, "guess", '{"x": 7}') == (0, {"score": 4})
    assert agent_call(sock, token, "guess", '{"x": 3}') == (0, {"score": 0})
    code, out = agent_call(sock, token, "guess", '{"x": "oops"}')
    assert code == 1 and "error" in out
    assert agent_call(sock, token, "submit", '{"note": "fin"}') == (0, {"submitted": True, "note": "fin"})
    status = request(sock, {"op": "status"})
    assert status["sessions"][0]["calls"] >= 5 and token not in json.dumps(status)
    assert request(sock, {"op": "close", "token": token})["ok"]
    assert request(sock, {"op": "status"})["sessions"] == []
    records = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert [r["event"] for r in records][0] == "register" and records[-1]["event"] == "close"
    assert token not in log.read_text(encoding="utf-8")
    assert any(r.get("tool") == "guess" and r.get("is_error") for r in records)


def test_unknown_token_and_bad_input(daemon):
    sock, _ = daemon
    code, out = agent_call(sock, "no-such-token", "look")
    assert code == 1 and out["error"]
    code, out = agent_call(sock, "no-such-token", "tools")
    assert code == 1
    token = register(sock, [sys.executable, TOY])
    code, out = agent_call(sock, token, "guess", "not json")
    assert code == 2
    code, out = agent_call(sock, token, "no_such_tool", "{}")
    assert code == 1


def test_register_failure_and_two_sessions(daemon):
    sock, tmp = daemon
    with pytest.raises(RuntimeError):
        register(sock, [sys.executable, "-c", "import sys; sys.exit(3)"])
    t1, t2 = register(sock, [sys.executable, TOY]), register(sock, [sys.executable, TOY])
    assert t1 != t2
    assert agent_call(sock, t1, "guess", '{"x": 1}')[1] == {"score": 2}
    assert agent_call(sock, t2, "best_so_far")[1] == {"cost": None}  # сессии независимы
    request(sock, {"op": "close", "token": t1})
    assert agent_call(sock, t2, "look")[0] == 0


def test_register_log_file_not_overwritten(daemon):
    sock, tmp = daemon
    log = Path(tmp) / "x.jsonl"
    log.write_text("keep", encoding="utf-8")
    with pytest.raises(RuntimeError):
        register(sock, [sys.executable, TOY], log)
    assert log.read_text(encoding="utf-8") == "keep"
