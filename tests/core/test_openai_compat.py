import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.error import HTTPError

from dtllm.core.llm.openai_compat import OpenAICompatModel, _parse_reply, _to_openai_messages, load_dotenv

HISTORY = [
    {"role": "system", "content": "sys"},
    {"role": "user", "content": "usr"},
    {"role": "assistant", "tool_call": {"id": "call_1", "name": "get_case_summary", "arguments": {}}},
    {"role": "tool", "tool_call_id": "call_1", "content": "{}"},
]


class ConversionTests(unittest.TestCase):
    def test_history_maps_to_openai_tool_calling_format(self) -> None:
        messages = _to_openai_messages(HISTORY)
        self.assertEqual(messages[0], {"role": "system", "content": "sys"})
        call = messages[2]["tool_calls"][0]
        self.assertEqual(call["function"]["name"], "get_case_summary")
        self.assertEqual(call["function"]["arguments"], "{}")
        self.assertEqual(messages[3], {"role": "tool", "tool_call_id": "call_1", "content": "{}"})

    def test_parse_tool_call_and_text_answer(self) -> None:
        tool_reply = _parse_reply({
            "choices": [{"message": {"content": None, "tool_calls": [
                {"function": {"name": "propose_solution", "arguments": '{"stages": {}}'}},
            ]}}],
            "usage": {"total_tokens": 17},
        })
        self.assertEqual((tool_reply.tool, tool_reply.arguments, tool_reply.tokens),
                         ("propose_solution", {"stages": {}}, 17))
        text_reply = _parse_reply({"choices": [{"message": {"content": "не знаю"}}]})
        self.assertEqual((text_reply.tool, text_reply.raw, text_reply.tokens), (None, "не знаю", 0))

    def test_parse_broken_arguments_keeps_tool_name_for_error_path(self) -> None:
        reply = _parse_reply({"choices": [{"message": {"tool_calls": [
            {"function": {"name": "propose_solution", "arguments": "{битый json"}},
        ]}}]})
        self.assertEqual(reply.tool, "propose_solution")
        self.assertIn("__raw__", reply.arguments)


class DotenvTests(unittest.TestCase):
    def test_loads_nearest_env_without_overriding(self) -> None:
        with TemporaryDirectory() as directory:
            nested = Path(directory) / "a" / "b"
            nested.mkdir(parents=True)
            (Path(directory) / ".env").write_text(
                "# комментарий\nTEST_DOTENV_KEY=value-1\nTEST_DOTENV_KEPT=new\n", encoding="utf-8",
            )
            os.environ["TEST_DOTENV_KEPT"] = "old"
            try:
                found = load_dotenv(nested)
                self.assertEqual(found, (Path(directory) / ".env").resolve())
                self.assertEqual(os.environ["TEST_DOTENV_KEY"], "value-1")
                self.assertEqual(os.environ["TEST_DOTENV_KEPT"], "old")
            finally:
                os.environ.pop("TEST_DOTENV_KEY", None)
                os.environ.pop("TEST_DOTENV_KEPT", None)

    def test_missing_env_returns_none(self) -> None:
        with TemporaryDirectory() as directory:
            self.assertIsNone(load_dotenv(Path(directory)))


class RetryTests(unittest.TestCase):
    def _model(self) -> OpenAICompatModel:
        return OpenAICompatModel("test/model:free", api_key="test-key", retry_delay=0)

    def test_retries_on_429_then_succeeds(self) -> None:
        payload = b'{"choices": [{"message": {"content": "ok"}}], "usage": {"total_tokens": 3}}'

        class FakeResponse:
            def __enter__(self): return self
            def __exit__(self, *args): return False
            def read(self): return payload

        calls = []

        def fake_urlopen(req, timeout):
            calls.append(req.full_url)
            if len(calls) == 1:
                raise HTTPError(req.full_url, 429, "Too Many Requests", {}, None)
            return FakeResponse()

        with patch("dtllm.core.llm.openai_compat.request.urlopen", fake_urlopen):
            reply = self._model().respond(HISTORY)
        self.assertEqual((reply.tool, reply.raw, reply.tokens), (None, "ok", 3))
        self.assertEqual(len(calls), 2)

    def test_retries_on_network_timeout(self) -> None:
        from urllib.error import URLError

        class FakeResponse:
            def __enter__(self): return self
            def __exit__(self, *args): return False
            def read(self): return b'{"choices": [{"message": {"content": "ok"}}]}'

        calls = []

        def flaky(req, timeout):
            calls.append(1)
            if len(calls) == 1:
                raise URLError(TimeoutError("timed out"))
            return FakeResponse()

        with patch("dtllm.core.llm.openai_compat.request.urlopen", flaky):
            reply = self._model().respond(HISTORY)
        self.assertEqual(reply.raw, "ok")
        self.assertEqual(len(calls), 2)

    def test_gives_up_after_max_retries(self) -> None:
        def always_limited(req, timeout):
            raise HTTPError(req.full_url, 429, "Too Many Requests", {}, None)

        with patch("dtllm.core.llm.openai_compat.request.urlopen", always_limited):
            with self.assertRaisesRegex(RuntimeError, "HTTP 429"):
                OpenAICompatModel("test/model:free", api_key="k", retry_delay=0, max_retries=1).respond(HISTORY)

    def test_missing_key_is_clear_error(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, "OPENROUTER_API_KEY"):
                OpenAICompatModel("test/model:free")

    def test_user_agent_header_is_sent_when_set(self) -> None:
        seen = {}

        class FakeResponse:
            def __enter__(self): return self
            def __exit__(self, *args): return False
            def read(self): return b'{"choices": [{"message": {"content": "ok"}}]}'

        def fake_urlopen(req, timeout):
            seen["ua"] = req.headers.get("User-agent")
            return FakeResponse()

        model = OpenAICompatModel("m", api_key="k", user_agent="opencode/1.0")
        with patch("dtllm.core.llm.openai_compat.request.urlopen", fake_urlopen):
            model.respond(HISTORY)
        self.assertEqual(seen["ua"], "opencode/1.0")

    def test_tools_are_passed_per_call_and_key_is_not_in_body(self) -> None:
        seen = {}

        class FakeResponse:
            def __enter__(self): return self
            def __exit__(self, *args): return False
            def read(self): return b'{"choices": [{"message": {"content": "ok"}}]}'

        def fake_urlopen(req, timeout):
            seen["body"] = req.data.decode("utf-8")
            seen["auth"] = req.headers.get("Authorization")
            return FakeResponse()

        tools = [{"type": "function", "function": {"name": "t", "parameters": {"type": "object"}}}]
        with patch("dtllm.core.llm.openai_compat.request.urlopen", fake_urlopen):
            self._model().respond(HISTORY, tools)
        self.assertIn('"tool_choice": "auto"', seen["body"])
        self.assertNotIn("test-key", seen["body"])
        self.assertEqual(seen["auth"], "Bearer test-key")

    def test_request_timeout_is_forwarded(self) -> None:
        seen = {}

        class FakeResponse:
            def __enter__(self): return self
            def __exit__(self, *args): return False
            def read(self): return b'{"choices": [{"message": {"content": "ok"}}]}'

        def fake_urlopen(req, timeout):
            seen["timeout"] = timeout
            return FakeResponse()

        model = OpenAICompatModel("m", api_key="k", timeout=7.5)
        with patch("dtllm.core.llm.openai_compat.request.urlopen", fake_urlopen):
            model.respond(HISTORY)
        self.assertEqual(seen["timeout"], 7.5)

    def test_local_server_needs_no_key(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            model = OpenAICompatModel("qwen-local", url="http://127.0.0.1:8080/v1/chat/completions")
        self.assertEqual(model._key, "no-auth")


if __name__ == "__main__":
    unittest.main()
