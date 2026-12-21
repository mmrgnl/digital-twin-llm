"""Тесты каркаса на игрушечной среде, не связанной ни с одним семейством задач."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from dtllm.core.budget import Budget
from dtllm.core.environment import ToolError, ToolSpec
from dtllm.core.harness import run_episode
from dtllm.core.llm.base import AgentReply, ScriptedStub

_NO_ARGS = {"type": "object", "properties": {}, "additionalProperties": False}


class NumberEnv:
    """Угадать число: оценка |x - 3|, меньше лучше; x < 0 даёт ошибку аргументов."""

    task_id = "number"
    prompt_version = "number-v1"

    def __init__(self) -> None:
        self._best: tuple[float, dict[str, Any]] | None = None

    def system_prompt(self) -> str:
        return "Найди число."

    def brief(self) -> dict[str, Any]:
        return {"family": "number"}

    def tool_specs(self) -> list[ToolSpec]:
        return [
            ToolSpec("look", "Читает условие.", _NO_ARGS, "read"),
            ToolSpec("guess", "Оценить число x.", {
                "type": "object", "properties": {"x": {"type": "integer"}},
                "required": ["x"], "additionalProperties": False,
            }, "evaluate"),
            ToolSpec("finish", "Завершить.", _NO_ARGS, "finish"),
        ]

    def call(self, name: str, arguments: Any) -> dict[str, Any]:
        if name == "look":
            return {"hint": "число от 0 до 10"}
        x = arguments.get("x")
        if type(x) is not int or x < 0:
            raise ToolError("x: ожидается целое >= 0.")
        score = float(abs(x - 3))
        if self._best is None or score < self._best[0]:
            self._best = (score, {"x": x})
        return {"score": score}

    def best(self) -> tuple[float | None, dict[str, Any] | None]:
        return self._best if self._best is not None else (None, None)


class HarnessTests(unittest.TestCase):
    def test_episode_counts_by_kind_and_returns_best(self) -> None:
        model = ScriptedStub([
            AgentReply("look"),
            AgentReply("guess", {"x": 9}),
            AgentReply("guess", {"x": 4}),
            AgentReply("finish"),
        ])
        result = run_episode(NumberEnv(), model, Budget())
        self.assertEqual(result.stop_reason, "finished")
        self.assertEqual(result.task_id, "number")
        self.assertEqual(result.prompt_version, "number-v1")
        self.assertEqual(result.counters, {"evaluations": 2, "reads": 1, "model_calls": 4, "tokens": 0})
        self.assertEqual((result.best_score, result.best_solution), (1.0, {"x": 4}))

    def test_bad_arguments_of_evaluate_tool_still_spend_evaluation_budget(self) -> None:
        model = ScriptedStub([
            AgentReply("guess", {"x": "abc"}),
            AgentReply("guess", {"x": -1}),
            AgentReply("guess", {"__raw__": "{битый json"}),
        ])
        result = run_episode(NumberEnv(), model, Budget())
        self.assertEqual(result.counters["evaluations"], 3)
        self.assertEqual(result.stop_reason, "finished")  # сценарий исчерпан -> finish
        self.assertEqual((result.best_score, result.best_solution), (None, None))

    def test_unknown_tool_is_recoverable_and_spends_only_model_call(self) -> None:
        model = ScriptedStub([AgentReply("nonsense"), AgentReply(None, raw="текст без вызова")])
        result = run_episode(NumberEnv(), model, Budget())
        self.assertEqual(result.counters["model_calls"], 3)
        self.assertEqual((result.counters["evaluations"], result.counters["reads"]), (0, 0))

    def test_evaluation_budget_stops_episode(self) -> None:
        model = ScriptedStub([AgentReply("guess", {"x": 1})] * 3)
        result = run_episode(NumberEnv(), model, Budget(max_evaluations=1))
        self.assertEqual(result.stop_reason, "budget_exhausted")
        self.assertEqual(result.counters["evaluations"], 1)
        self.assertEqual(result.best_score, 2.0)  # без finish засчитывается лучшее решение

    def test_read_and_model_call_budgets_stop_episode(self) -> None:
        result = run_episode(NumberEnv(), ScriptedStub([AgentReply("look")] * 5), Budget(max_reads=2))
        self.assertEqual((result.stop_reason, result.counters["reads"]), ("budget_exhausted", 2))
        result = run_episode(NumberEnv(), ScriptedStub([AgentReply("look")] * 5), Budget(max_model_calls=2))
        self.assertEqual((result.stop_reason, result.counters["model_calls"]), ("budget_exhausted", 2))

    def test_token_budget_stops_episode(self) -> None:
        model = ScriptedStub([AgentReply("look", tokens=60)] * 5)
        result = run_episode(NumberEnv(), model, Budget(max_tokens=100))
        self.assertEqual(result.stop_reason, "budget_exhausted")
        self.assertEqual(result.counters["tokens"], 120)

    def test_timeout_stops_before_first_model_call(self) -> None:
        result = run_episode(NumberEnv(), ScriptedStub([]), Budget(max_seconds=0))
        self.assertEqual((result.stop_reason, result.counters["model_calls"]), ("timeout", 0))

    def test_tools_are_passed_to_model(self) -> None:
        seen = {}

        class Spy:
            def respond(self, history, tools=None):
                seen["tools"] = [t["function"]["name"] for t in tools]
                seen["system"] = history[0]["content"]
                return AgentReply("finish")

        run_episode(NumberEnv(), Spy(), Budget())
        self.assertEqual(seen["tools"], ["look", "guess", "finish"])
        self.assertEqual(seen["system"], "Найди число.")

    def test_environment_without_finish_is_rejected(self) -> None:
        class NoFinish(NumberEnv):
            def tool_specs(self):
                return super().tool_specs()[:2]

        with self.assertRaisesRegex(ValueError, "finish"):
            run_episode(NoFinish(), ScriptedStub([]), Budget())

    def test_telemetry_is_jsonl_and_new_file_only(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "sub" / "episode.jsonl"
            run_episode(NumberEnv(), ScriptedStub([AgentReply("look")]), Budget(), telemetry=path)
            events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(events[0]["event"], "start")
            self.assertEqual(events[-1]["event"], "stop")
            self.assertEqual(events[-1]["reason"], "finished")
            self.assertIn("tool_call", {event["event"] for event in events})
            with self.assertRaises(FileExistsError):
                run_episode(NumberEnv(), ScriptedStub([]), Budget(), telemetry=path)


class BudgetTests(unittest.TestCase):
    def test_validation(self) -> None:
        for kwargs in ({"max_evaluations": 0}, {"max_reads": -1}, {"max_model_calls": True},
                       {"max_seconds": float("inf")}, {"max_tokens": 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Budget(**kwargs)


class FinalizingEnv(NumberEnv):
    """Среда с методом finalize: первый finish отклоняется (ToolError), второй принимается."""

    def __init__(self) -> None:
        super().__init__()
        self.finalize_calls: list[Any] = []

    def finalize(self, arguments: Any) -> None:
        self.finalize_calls.append(dict(arguments))
        if len(self.finalize_calls) == 1:
            raise ToolError("пока нельзя")


class FinalizeTests(unittest.TestCase):
    def test_finish_calls_finalize_and_error_keeps_episode_going(self) -> None:
        env = FinalizingEnv()
        model = ScriptedStub([AgentReply("finish", {"a": 1}), AgentReply("guess", {"x": 3}), AgentReply("finish", {"a": 2})])
        result = run_episode(env, model, Budget(max_evaluations=3, max_reads=3, max_model_calls=10))
        self.assertEqual(result.stop_reason, "finished")
        self.assertEqual(env.finalize_calls, [{"a": 1}, {"a": 2}])
        self.assertEqual(result.counters["model_calls"], 3)
        self.assertEqual(result.counters["evaluations"], 1)


if __name__ == "__main__":
    unittest.main()
