import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from digital_twin_llm.core.harness import PROMPT_VERSION, run_episode
from digital_twin_llm.core.model import AgentReply, ScriptedStub
from digital_twin_llm.core.task import Budget
from digital_twin_llm.tasks.gsm.canon import load_case
from digital_twin_llm.tasks.gsm.environment import GsmEnvironment

TOY = Path(__file__).resolve().parents[2] / "canon" / "toy"
ZERO = {"warehouse": {"si": 0, "s": 0}, "shop": {"si": 0, "s": 0}}
DELAYED = {"warehouse": {"si": 0, "s": 4}, "shop": {"si": 4, "s": 0}}
INVALID = {"warehouse": {"si": 0, "s": 4}, "shop": {"si": 0, "s": 0}}


def _env() -> GsmEnvironment:
    return GsmEnvironment(load_case(TOY / "warehouse-shop.yaml"))


class EnvironmentTests(unittest.TestCase):
    def test_summary_and_neighborhood_without_reference(self) -> None:
        env = _env()
        summary = env.summary()
        self.assertEqual(summary["stages"], 2)
        self.assertEqual(summary["edge_list"], [["warehouse", "shop"]])
        self.assertNotIn("optimal", summary)
        self.assertEqual(env.neighborhood("warehouse")["successors"], ["shop"])
        with self.assertRaisesRegex(ValueError, "Неизвестная стадия"):
            env.neighborhood("nobody")

    def test_propose_updates_current_only_when_feasible(self) -> None:
        env = _env()
        start_cost = env.current_solution()["cost"]
        rejected = env.propose(INVALID)
        self.assertFalse(rejected["feasible"])
        self.assertEqual(env.current_solution()["cost"], start_cost)
        self.assertEqual(rejected["violations"][0]["code"], "edge_service_time")
        accepted = env.propose(ZERO)
        self.assertTrue(accepted["feasible"])
        self.assertEqual(accepted["best_cost"], 5.0)


class HarnessTests(unittest.TestCase):
    def test_successful_episode_shows_violation_improvement_and_finish(self) -> None:
        model = ScriptedStub([
            AgentReply("get_case_summary"),
            AgentReply("propose_solution", {"stages": INVALID}),
            AgentReply("propose_solution", {"stages": DELAYED}),
            AgentReply("propose_solution", {"stages": ZERO}),
            AgentReply("finish"),
        ])
        result = run_episode(_env(), model, Budget())
        self.assertEqual(result.stop_reason, "finished")
        self.assertEqual(result.prompt_version, PROMPT_VERSION)
        self.assertEqual(result.counters, {
            "evaluations": 3, "graph_reads": 1, "model_calls": 5, "tokens": 0,
        })
        self.assertEqual(result.best_cost, 5.0)
        self.assertEqual(result.best_candidate, ZERO)

    def test_unknown_tool_and_bad_argument_are_recoverable_errors(self) -> None:
        model = ScriptedStub([
            AgentReply("nonsense"),
            AgentReply("get_stage_neighborhood", {"stage_id": 42}),
            AgentReply("get_stage_neighborhood", {"stage_id": "nobody"}),
        ])
        result = run_episode(_env(), model, Budget())
        self.assertEqual(result.stop_reason, "finished")  # сценарий исчерпан → finish
        self.assertEqual(result.counters["model_calls"], 4)
        self.assertEqual(result.counters["evaluations"], 0)

    def test_malformed_candidate_is_not_counted_as_evaluation(self) -> None:
        model = ScriptedStub([
            AgentReply("propose_solution", {"stages": {"warehouse": {"si": "x", "s": 0}}}),
        ])
        result = run_episode(_env(), model, Budget())
        self.assertEqual(result.counters["evaluations"], 0)

    def test_evaluation_budget_stops_episode(self) -> None:
        model = ScriptedStub([AgentReply("propose_solution", {"stages": ZERO})] * 3)
        result = run_episode(_env(), model, Budget(max_evaluations=1))
        self.assertEqual(result.stop_reason, "budget_exhausted")
        self.assertEqual(result.counters["evaluations"], 1)

    def test_model_call_budget_stops_episode(self) -> None:
        model = ScriptedStub([AgentReply("get_case_summary")] * 5)
        result = run_episode(_env(), model, Budget(max_model_calls=2))
        self.assertEqual(result.stop_reason, "budget_exhausted")
        self.assertEqual(result.counters["model_calls"], 2)

    def test_timeout_stops_before_first_model_call(self) -> None:
        result = run_episode(_env(), ScriptedStub([]), Budget(max_seconds=0))
        self.assertEqual(result.stop_reason, "timeout")
        self.assertEqual(result.counters["model_calls"], 0)

    def test_telemetry_is_jsonl_with_start_and_stop(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "episode.jsonl"
            run_episode(_env(), ScriptedStub([AgentReply("get_case_summary")]),
                        Budget(), telemetry=path)
            events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(events[0]["event"], "start")
        self.assertEqual(events[-1]["event"], "stop")
        self.assertIn("tool_call", {event["event"] for event in events})


if __name__ == "__main__":
    unittest.main()
