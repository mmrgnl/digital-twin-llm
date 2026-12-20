"""Живая модель через OpenRouter (OpenAI-совместимый chat/completions).

Ключ читается из OPENROUTER_API_KEY; ближайший `.env` вверх по дереву каталогов
подхватывается автоматически и не перезаписывает уже заданное окружение.
Ключ не пишется ни в историю, ни в телеметрию, ни в логи.
"""

import json
import os
import time
from pathlib import Path
from typing import Any
from urllib import error, request

from .harness import tool_schemas
from .model import AgentReply

_DEFAULT_URL = "https://openrouter.ai/api/v1/chat/completions"


def load_dotenv(start: Path | None = None) -> Path | None:
    """Подхватывает KEY=VALUE из ближайшего .env вверх по дереву; без перезаписи."""
    directory = (start or Path.cwd()).resolve()
    for candidate in (directory, *directory.parents):
        path = candidate / ".env"
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value
        return path
    return None


def _to_openai_messages(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    messages = []
    for entry in history:
        if "tool_call" in entry:
            call = entry["tool_call"]
            messages.append({"role": "assistant", "content": None, "tool_calls": [{
                "id": call["id"], "type": "function",
                "function": {"name": call["name"], "arguments": json.dumps(call["arguments"])},
            }]})
        else:
            messages.append(entry)
    return messages


def _parse_reply(payload: dict[str, Any]) -> AgentReply:
    choice = payload["choices"][0]["message"]
    tokens = int((payload.get("usage") or {}).get("total_tokens") or 0)
    tool_calls = choice.get("tool_calls") or []
    if not tool_calls:
        return AgentReply(None, raw=choice.get("content") or "", tokens=tokens)
    function = tool_calls[0]["function"]
    try:
        arguments = json.loads(function.get("arguments") or "{}")
        if type(arguments) is not dict:
            arguments = {"__raw__": arguments}
    except json.JSONDecodeError:
        arguments = {"__raw__": function.get("arguments")}
    return AgentReply(function["name"], arguments, raw=choice.get("content") or "", tokens=tokens)


class OpenRouterModel:
    """AgentModel поверх OpenRouter; один вызов API на один respond."""

    def __init__(
        self, model: str, *, api_key: str | None = None, url: str = _DEFAULT_URL,
        tools: list[dict[str, Any]] | None = None, user_agent: str | None = None,
        timeout: float = 60.0, max_retries: int = 4, retry_delay: float = 4.0,
    ) -> None:
        self._model = model
        self._key = api_key or os.environ.get("OPENROUTER_API_KEY")
        if not self._key:
            if url == _DEFAULT_URL:
                raise ValueError("Нет OPENROUTER_API_KEY: заполните .env по образцу .env.example.")
            self._key = "no-auth"  # Локальный OpenAI-совместимый сервер (llama.cpp и т.п.).
        if max_retries < 0 or retry_delay < 0:
            raise ValueError("Параметры повторов должны быть неотрицательными.")
        self._url = url
        self._tools = tools if tools is not None else tool_schemas()
        self._user_agent = user_agent
        self._timeout = timeout
        self._max_retries = max_retries
        self._retry_delay = retry_delay

    def _post(self, body: dict[str, Any]) -> dict[str, Any]:
        data = json.dumps(body).encode("utf-8")
        headers = {"Authorization": f"Bearer {self._key}", "Content-Type": "application/json"}
        if self._user_agent is not None:
            headers["User-Agent"] = self._user_agent
        attempt = 0
        while True:
            req = request.Request(self._url, data=data, headers=headers, method="POST")
            try:
                with request.urlopen(req, timeout=self._timeout) as response:
                    return json.loads(response.read().decode("utf-8"))
            except error.HTTPError as http_error:
                retriable = http_error.code == 429 or 500 <= http_error.code < 600
                if not retriable or attempt >= self._max_retries:
                    raise RuntimeError(f"OpenRouter: HTTP {http_error.code} после {attempt + 1} попыток.") from http_error
                attempt += 1
                time.sleep(self._retry_delay * attempt)
            except (error.URLError, TimeoutError) as net_error:
                if attempt >= self._max_retries:
                    raise RuntimeError(f"Endpoint недоступен после {attempt + 1} попыток: {net_error}.") from net_error
                attempt += 1
                time.sleep(self._retry_delay * attempt)

    def respond(self, history: list[dict[str, Any]]) -> AgentReply:
        payload = self._post({
            "model": self._model,
            "messages": _to_openai_messages(history),
            "tools": self._tools,
            "tool_choice": "auto",
        })
        return _parse_reply(payload)
