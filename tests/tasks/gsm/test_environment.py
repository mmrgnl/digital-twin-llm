"""Среда GSM: протокол core, обе модели оценки, сквозные эпизоды ScriptedStub на цепях 01 и 07."""

import json

import pytest

from dtllm.core.budget import Budget
from dtllm.core.environment import ToolError
from dtllm.core.harness import run_episode
from dtllm.core.llm.base import AgentReply, ScriptedStub
from dtllm.tasks.gsm.baselines import common_start
from dtllm.tasks.gsm.canon.load import load_chain
from dtllm.tasks.gsm.environment import PROMPT_VERSION, GsmEnvironment, to_plan
from dtllm.tasks.gsm.model.evaluate import evaluate

from .toy import warehouse_shop

MODELS = ("moncayo", "corrected")
ZERO = {"warehouse": {"si": 0, "s": 0}, "shop": {"si": 0, "s": 0}}
DELAYED = {"warehouse": {"si": 0, "s": 4}, "shop": {"si": 4, "s": 0}}
INVALID = {"warehouse": {"si": 0, "s": 4}, "shop": {"si": 0, "s": 0}}


def toy_env(model="corrected"):
    return GsmEnvironment(warehouse_shop(), model)


def test_tool_specs_and_kinds():
    specs = {s.name: s.kind for s in toy_env().tool_specs()}
    assert specs == {"get_case_summary": "read", "get_stage_neighborhood": "read",
                     "get_current_solution": "read", "propose_solution": "evaluate", "finish": "finish"}
    assert toy_env().prompt_version == PROMPT_VERSION
    assert "Willems" not in toy_env().system_prompt() and "Moncayo" not in toy_env().system_prompt()


def test_summary_has_no_reference_and_model_specific_bounds():
    s = toy_env("corrected").summary()
    assert s["stages"] == 2 and s["edge_list"] == [["warehouse", "shop"]]
    assert "optimal" not in json.dumps(s)
    by_id = {x["id"]: x for x in s["stage_list"]}
    assert by_id["shop"]["max_outbound_service_time"] == 0.0
    assert by_id["warehouse"]["max_outbound_service_time"] is None
    assert by_id["shop"]["max_net_lead_time"] is None
    sm = toy_env("moncayo").summary()
    assert {x["id"]: x for x in sm["stage_list"]}["shop"]["max_net_lead_time"] == 4.0


def test_neighborhood_and_errors():
    env = toy_env()
    assert env.call("get_stage_neighborhood", {"stage_id": "warehouse"})["successors"] == ["shop"]
    with pytest.raises(ToolError, match="Неизвестная стадия"):
        env.call("get_stage_neighborhood", {"stage_id": "nobody"})
    with pytest.raises(ToolError, match="строкой"):
        env.call("get_stage_neighborhood", {"stage_id": 1})
    with pytest.raises(ToolError, match="stages"):
        env.call("propose_solution", {"stages": {"warehouse": {"si": "x", "s": 0}}})
    with pytest.raises(ToolError):
        env.call("unknown", {})


def test_propose_updates_current_only_when_feasible_and_hides_cost_of_infeasible():
    env = toy_env()
    start_cost = env.call("get_current_solution", {})["cost"]
    rejected = env.call("propose_solution", {"stages": INVALID})
    assert rejected["feasible"] is False and rejected["cost"] is None
    assert rejected["violations"][0]["constraint"] == "arc"
    assert env.call("get_current_solution", {})["cost"] == start_cost
    accepted = env.call("propose_solution", {"stages": ZERO})
    assert accepted["feasible"] and accepted["best_cost"] == pytest.approx(5.0)


def test_models_differ_on_delayed_plan():
    assert toy_env("corrected").call("propose_solution", {"stages": DELAYED})["feasible"]
    r = toy_env("moncayo").call("propose_solution", {"stages": DELAYED})
    assert not r["feasible"] and r["violations"][0]["constraint"] == "hidden_bound"


def test_unknown_model():
    with pytest.raises(ValueError):
        GsmEnvironment(warehouse_shop(), "x")


def test_toy_episode_budget_best_and_telemetry(tmp_path):
    model = ScriptedStub([
        AgentReply("get_case_summary"),
        AgentReply("propose_solution", {"stages": INVALID}),
        AgentReply("propose_solution", {"stages": DELAYED}),
        AgentReply("propose_solution", {"stages": {"warehouse": {"si": "x", "s": 0}}}),
        AgentReply("propose_solution", {"stages": ZERO}),
        AgentReply("finish"),
    ])
    log = tmp_path / "e.jsonl"
    result = run_episode(toy_env("corrected"), model, Budget(), telemetry=log)
    assert result.stop_reason == "finished"
    # evaluate-инструмент списывает и недопустимое решение, и неверные аргументы
    assert result.counters == {"evaluations": 4, "reads": 1, "model_calls": 6, "tokens": 0}
    assert result.best_score == pytest.approx(5.0)
    assert result.best_solution == ZERO
    events = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert events[0]["event"] == "start" and events[-1]["event"] == "stop"
    assert sum(e["event"] == "tool_call" and e["kind"] == "evaluate" for e in events) == 4
    assert sum(e["event"] == "tool_call" and not e["ok"] for e in events) == 1


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("chain_id", ["01", "07"])
def test_stub_episode_on_real_chains(chain_id, model, tmp_path):
    chain = load_chain(chain_id)
    env = GsmEnvironment(chain, model)
    start_plan = env.call("get_current_solution", {})["stages"]
    some = chain.stages[0].id
    bad_stage = {**start_plan, some: {"si": 10 ** 6, "s": 0}}  # вне границ
    script = [
        AgentReply("get_case_summary"),
        AgentReply("get_stage_neighborhood", {"stage_id": some}),
        AgentReply("propose_solution", {"stages": bad_stage}),
        AgentReply("propose_solution", {"stages": {"x": {"si": "a"}}}),
        AgentReply("propose_solution", {"stages": start_plan}),
        AgentReply("finish"),
    ]
    log = tmp_path / "e.jsonl"
    result = run_episode(GsmEnvironment(chain, model), ScriptedStub(script), Budget(), telemetry=log)
    assert result.stop_reason == "finished"
    assert result.counters["evaluations"] == 3 and result.counters["reads"] == 2
    start_sol = common_start(chain, model)
    expected = evaluate(chain, start_sol, model).cost
    assert result.best_score == pytest.approx(expected)
    assert to_plan(start_sol) == result.best_solution
    assert log.read_text(encoding="utf-8").count("\n") >= 8

    # бюджет оценок: недопустимые вызовы тоже его тратят
    stub = ScriptedStub([AgentReply("propose_solution", {"stages": bad_stage})] * 5)
    out = run_episode(GsmEnvironment(chain, model), stub, Budget(max_evaluations=2))
    assert out.stop_reason == "budget_exhausted" and out.counters["evaluations"] == 2
