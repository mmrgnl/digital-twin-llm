"""McpEnvironment и каркас на игрушечном MCP-сервере (без предметной области)."""

import sys
from pathlib import Path

import pytest

from dtllm.core.budget import Budget
from dtllm.core.environment import ToolError
from dtllm.core.harness import run_episode
from dtllm.core.llm.base import AgentReply, ScriptedStub
from dtllm.core.mcp import McpEnvironment, ServerCommand, SyncMcpClient, ToolInfo, tool_kind

TOY = str(Path(__file__).with_name("toy_server.py"))


def make_env(**kwargs) -> McpEnvironment:
    return McpEnvironment(
        [sys.executable, TOY], task_id="toy", prompt_version="toy-v1", system_prompt="Угадай число.",
        brief={"family": "toy"}, best_tool="best_so_far", **kwargs,
    )


def test_tool_kind_from_meta_config_and_hint():
    info = ToolInfo("a", "", {}, {"dtllm/kind": "evaluate"})
    assert tool_kind(info) == "evaluate"
    assert tool_kind(ToolInfo("b", "", {}), {"b": "read"}) == "read"
    assert tool_kind(ToolInfo("c", "", {}, read_only_hint=True)) == "read"
    with pytest.raises(ValueError):
        tool_kind(ToolInfo("d", "", {}))


def test_specs_kinds_and_finish_renamed():
    with make_env() as env:
        kinds = {s.name: s.kind for s in env.tool_specs()}
        assert kinds == {"look": "read", "guess": "evaluate", "best_so_far": "read", "finish": "finish"}
        assert env.call("guess", {"x": 5}) == {"score": 2}


def test_server_error_becomes_tool_error():
    with make_env() as env:
        env.tool_specs()
        with pytest.raises(ToolError):
            env.call("guess", {"x": "abc"})  # стандартная проверка схемы сервера
        with pytest.raises(ToolError):
            env.call("nope", {})


def test_harness_episode_through_mcp():
    model = ScriptedStub([
        AgentReply("look"), AgentReply("guess", {"x": 9}), AgentReply("guess", {"x": "bad"}),
        AgentReply("guess", {"x": 3}), AgentReply("finish", {"note": "ok"}),
    ])
    with make_env() as env:
        result = run_episode(env, model, Budget(max_evaluations=5, max_reads=5, max_model_calls=10))
        assert result.stop_reason == "finished"
        assert result.counters["evaluations"] == 3  # неверные аргументы тоже списывают оценку
        assert result.counters["reads"] == 1
        assert result.best_score == 0.0


def test_finish_rejected_by_server_keeps_episode_going():
    model = ScriptedStub([AgentReply("finish"), AgentReply("guess", {"x": 3}), AgentReply("finish")])
    with make_env() as env:
        result = run_episode(env, model, Budget(max_evaluations=5, max_reads=5, max_model_calls=10))
        assert result.stop_reason == "finished"
        assert result.counters["evaluations"] == 1
        assert result.counters["model_calls"] == 3  # первый finish отклонён сервером (нечего сдавать)


def test_sync_client_list_and_call():
    with SyncMcpClient(ServerCommand((sys.executable, TOY))) as client:
        assert {t.name for t in client.list_tools()} == {"look", "guess", "best_so_far", "submit"}
        assert client.call("look").data == {"hint": "число от 0 до 10"}
