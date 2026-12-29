"""Подставной сервер API (оба формата) для тестов и проверки инструкции без ключей и сети.

    .venv/bin/python tests/runs_api/fake_api.py --port 8765    # OpenAI: http://127.0.0.1:8765/v1

«Модель» читает команду из промпта, смотрит список инструментов, оценивает одно решение и сдаёт его.
"""

from __future__ import annotations

import argparse
import json
import re
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def default_agent(prompt: str, results: list[str]) -> list[tuple[str, dict]] | str:
    call = re.search(r"^(.+) <имя_инструмента>", prompt, re.M).group(1)

    def shell(tool: str, args: dict | None = None):
        tail = "" if args is None else f" '{json.dumps(args, ensure_ascii=False)}'"
        return [("shell", {"command": f"{call} {tool}{tail}"})]

    n = len(results)
    if n == 0:
        return shell("tools")
    names = {t["name"] for t in json.loads(results[0])}
    if "get_problem" in names:                      # расписание: сдать старт
        steps = [lambda: shell("get_problem", {}), lambda: shell("submit", {"solution_id": "start"})]
    else:
        def evaluate():
            data = json.loads(results[1])
            if "list_stages" in names:              # запасы: S = 0 у одной стадии всегда допустимо
                stages = data.get("stages") or data.get("items")
                return shell("evaluate_patch", {"changes": {stages[0]["id"]: {"S": 0}}})
            item = data["items"][0]                  # вернуть задачу на её же станцию
            return shell("evaluate_patch", {"changes": {str(item["id"]): item["station"]}})

        def submit():
            sid = json.loads(results[2].partition("\n")[2] if results[2].startswith("Exit") else results[2])
            return shell("submit", {"solution_id": sid.get("solution_id", "sol1")})

        first = "list_stages" if "list_stages" in names else "get_current"
        steps = [lambda: shell(first, {}), evaluate, submit]
    return steps[n - 1]() if n - 1 < len(steps) else "Решение сдано."


class FakeApi:
    def __init__(self, agent=default_agent, port: int = 0) -> None:
        self.agent = agent
        self.faults: list[int] = []        # коды ответов для ближайших запросов
        self.requests: list[dict] = []
        api = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, code: int, body: dict, headers: dict | None = None):
                data = json.dumps(body, ensure_ascii=False).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                api.requests.append({"path": self.path, "headers": dict(self.headers), "body": body})
                if api.faults:
                    code = api.faults.pop(0)
                    return self._send(code, {"type": "error", "error": {"type": "x", "message": "сбой"}},
                                      {"Retry-After": "0"})
                anthropic = self.path.endswith("/messages")
                messages = body["messages"]
                prompt = messages[0]["content"]
                if anthropic:
                    results = [b["content"] for m in messages[1:] if m["role"] == "user" for b in m["content"]]
                else:
                    results = [m["content"] for m in messages if m["role"] == "tool"]
                reply = api.agent(prompt, results)
                text, calls = (reply, []) if isinstance(reply, str) else ("", reply)
                if anthropic:
                    content = [{"type": "text", "text": text}] if text else []
                    content += [{"type": "tool_use", "id": "toolu_" + uuid.uuid4().hex, "name": n, "input": a}
                                for n, a in calls]
                    return self._send(200, {
                        "id": "msg_" + uuid.uuid4().hex, "type": "message", "role": "assistant",
                        "model": body["model"] + "-v1", "content": content,
                        "stop_reason": "tool_use" if calls else "end_turn", "stop_sequence": None,
                        "usage": {"input_tokens": 10, "output_tokens": 5, "cache_creation_input_tokens": 2,
                                  "cache_read_input_tokens": 3}})
                message = {"role": "assistant", "content": text or None}
                if calls:
                    message["tool_calls"] = [{"id": "call_" + uuid.uuid4().hex, "type": "function",
                                              "function": {"name": n, "arguments": json.dumps(a)}} for n, a in calls]
                return self._send(200, {
                    "id": "cmpl-" + uuid.uuid4().hex, "model": body["model"] + "-v1",
                    "choices": [{"message": message, "finish_reason": "tool_calls" if calls else "stop"}],
                    "usage": {"prompt_tokens": 13, "completion_tokens": 5,
                              "prompt_tokens_details": {"cached_tokens": 3}}})

        self.server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def __enter__(self):
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765)
    api = FakeApi(port=ap.parse_args().port)
    print(f"подставной API: {api.url}/v1 (Ctrl+C для остановки)", flush=True)
    api.server.serve_forever()
