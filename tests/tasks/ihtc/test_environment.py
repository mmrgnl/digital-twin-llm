"""Среда семейства C в процессе: эпизод каркаса на подставной модели."""

import json

import pytest

from dtllm.core.budget import Budget
from dtllm.core.environment import ToolError
from dtllm.core.harness import run_episode
from dtllm.core.llm.base import AgentReply, ScriptedStub
from dtllm.tasks.ihtc.environment import IhtcEnvironment
from dtllm.tasks.ihtc.mcp_server.episode import load_instance
from dtllm.tasks.ihtc.paths import CANON_C_DIR

TOY = CANON_C_DIR / "toy.yaml"


def test_harness_episode():
    env = IhtcEnvironment(load_instance(TOY), task_name="toy", budget=3)
    assert [s.name for s in env.tool_specs() if s.kind == "finish"] == ["finish"]
    model = ScriptedStub([
        AgentReply("get_problem"),
        AgentReply("evaluate", {"changes": [{"patient": "p0", "skip": True}]}),
        AgentReply("evaluate", {"changes": "bad"}),
        AgentReply("finish", {"solution_id": "sol999"}),
        AgentReply("finish", {"solution_id": "start"}),
    ])
    result = run_episode(env, model, Budget(max_evaluations=3, max_reads=5, max_model_calls=10))
    assert result.stop_reason == "finished"
    assert result.counters["evaluations"] == 2 and result.counters["reads"] == 1
    assert result.best_score == env.best()[0] and env.best()[1]["patients"]


def test_brief_and_prompt_are_neutral():
    env = IhtcEnvironment(load_instance(TOY), task_name="toy", budget=3)
    assert env.brief() == {"family": "hospital_scheduling"}
    blob = json.dumps([env.brief(), env.system_prompt(), [s.description for s in env.tool_specs()]],
                      ensure_ascii=False).lower()
    for needle in ("toy", "small", "canon", "оптимум", "эталон", "seed", "proven"):
        assert needle not in blob
    with pytest.raises(ToolError):
        env.call("get_plan", {"which": "sol9"})
