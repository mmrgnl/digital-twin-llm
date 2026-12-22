"""Два вида API с одним интерфейсом: OpenAI-совместимый chat/completions и Anthropic Messages.

`Chat.step()` делает один запрос и возвращает ход модели; `Chat.add_results()` добавляет ответы инструмента.
Ответ модели возвращается в историю как есть (вместе с блоками рассуждений). Повторы при 429, 5xx и сетевых
ошибках с паузой; 401, 403, 404 — ошибка настройки (`ConfigError`), прогон останавливается.
"""

from __future__ import annotations

import http.client
import json
import time
import uuid
from dataclasses import dataclass, field
from urllib import error, request

TOOL_NAME = "shell"
TOOL_DESCRIPTION = "Выполняет одну команду оболочки (shell) и возвращает её вывод."
TOOL_SCHEMA = {"type": "object", "properties": {"command": {"type": "string", "description": "Команда."}},
               "required": ["command"], "additionalProperties": False}
RETRY_STATUS = {408, 409, 425, 429}
FATAL_STATUS = {401, 403, 404}
ANTHROPIC_MAX_TOKENS = 16000


class ApiError(RuntimeError):
    """Запрос не удался (после повторов или неповторяемая ошибка)."""


class ConfigError(ApiError):
    """Неверный ключ, адрес или id модели: продолжать прогон бессмысленно."""


@dataclass
class ToolCall:
    id: str
    name: str
    input: dict


@dataclass
class Turn:
    text: str
    tool_calls: list[ToolCall]
    usage: dict                  # ключи как у Anthropic: input_tokens, output_tokens, cache_*
    model: str
    stop: str = ""
    message_id: str = ""


@dataclass
class Retry:
    attempts: int = 8
    delay: float = 4.0           # пауза: delay * 2^n, не больше 60 с; Retry-After важнее
    timeout: float = 600.0
    sleep: object = field(default=time.sleep, repr=False)

    def pause(self, n: int, retry_after: str | None) -> None:
        try:
            wait = float(retry_after)
        except (TypeError, ValueError):
            wait = self.delay * 2 ** n
        self.sleep(min(max(wait, 0.0), 60.0))


def _parse(build) -> Turn:
    """Разбор ответа: неверная структура (не те типы, нет полей) — ошибка API, а не падение прогона."""
    try:
        return build()
    except (AttributeError, TypeError, KeyError, IndexError, ValueError) as exc:
        raise ApiError(f"неожиданный ответ сервиса: {type(exc).__name__}: {str(exc)[:300]}") from None


def _usage(inp=0, out=0, cache_create=0, cache_read=0) -> dict:
    return {"input_tokens": int(inp or 0), "output_tokens": int(out or 0),
            "cache_creation_input_tokens": int(cache_create or 0), "cache_read_input_tokens": int(cache_read or 0)}


class OpenAIChat:
    def __init__(self, model: str, base_url: str, key: str, *, retry: Retry | None = None,
                 max_tokens: int | None = None, extra_body: dict | None = None) -> None:
        base = base_url.rstrip("/")
        self.url = base if base.endswith("/chat/completions") else base + "/chat/completions"
        self.model, self.key = model, key
        self.retry = retry or Retry()
        self.max_tokens = max_tokens
        self.extra_body = extra_body or {}
        self.messages: list[dict] = []

    def start(self, prompt: str) -> None:
        self.messages = [{"role": "user", "content": prompt}]

    def _post(self, body: dict) -> dict:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8", "replace")
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.key}",
                   "User-Agent": "dtllm-runs-api/0.1"}
        for n in range(self.retry.attempts):
            retry_after = None
            try:
                req = request.Request(self.url, data=data, headers=headers, method="POST")
                with request.urlopen(req, timeout=self.retry.timeout) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                if payload.get("choices"):
                    return payload
                err = payload.get("error") or {}          # часть сервисов отдаёт ошибку с кодом 200
                code = err.get("code") if isinstance(err, dict) else None
                if code in FATAL_STATUS:
                    raise ConfigError(f"API: {code}: {str(err)[:300]}")
                last = f"ответ без choices: {str(payload)[:300]}"
            except error.HTTPError as exc:
                detail = exc.read()[:300].decode("utf-8", "replace")
                if exc.code in FATAL_STATUS:
                    raise ConfigError(f"HTTP {exc.code}: {detail}") from None
                if exc.code not in RETRY_STATUS and exc.code < 500:
                    raise ApiError(f"HTTP {exc.code}: {detail}") from None
                retry_after = exc.headers.get("Retry-After")
                last = f"HTTP {exc.code}: {detail}"
            except (error.URLError, TimeoutError, OSError, http.client.HTTPException, ValueError) as exc:
                last = f"{type(exc).__name__}: {exc}"
            if n + 1 < self.retry.attempts:
                self.retry.pause(n, retry_after)
        raise ApiError(f"после {self.retry.attempts} попыток: {last}")

    def step(self) -> Turn:
        return _parse(self._step)

    def _step(self) -> Turn:
        body = {"model": self.model, "messages": self.messages,
                "tools": [{"type": "function", "function": {
                    "name": TOOL_NAME, "description": TOOL_DESCRIPTION, "parameters": TOOL_SCHEMA}}]}
        if self.max_tokens:
            body["max_tokens"] = self.max_tokens
        body.update(self.extra_body)
        payload = self._post(body)
        choice = payload["choices"][0]
        message = choice.get("message") or {}
        calls, raw_calls = [], []
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            call_id = call.get("id") or "call_" + uuid.uuid4().hex[:20]
            arguments = function.get("arguments")
            try:
                parsed = json.loads(arguments) if isinstance(arguments, str) else arguments or {}
                if not isinstance(parsed, dict):
                    raise ValueError
            except ValueError:
                parsed = {"__raw__": arguments}
                arguments = "{}"                     # в историю уходит разборчивый JSON
            calls.append(ToolCall(call_id, str(function.get("name") or ""), parsed))
            raw_calls.append({**call, "id": call_id, "type": "function", "function": {
                **function, "arguments": arguments if isinstance(arguments, str) else json.dumps(arguments or {})}})
        kept = {k: v for k, v in message.items() if v is not None and k != "tool_calls"}
        kept.setdefault("role", "assistant")
        kept.setdefault("content", "")
        if raw_calls:
            kept["tool_calls"] = raw_calls
        self.messages.append(kept)
        u = payload.get("usage") or {}
        cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        content = message.get("content")
        return Turn(content if isinstance(content, str) else "", calls,
                    _usage((u.get("prompt_tokens") or 0) - cached, u.get("completion_tokens"), 0, cached),
                    payload.get("model") or self.model, choice.get("finish_reason") or "", payload.get("id") or "")

    def add_results(self, results: list[tuple[str, str, bool]]) -> None:
        for call_id, text, _ in results:
            self.messages.append({"role": "tool", "tool_call_id": call_id, "content": text})


class AnthropicChat:
    def __init__(self, model: str, base_url: str | None, key: str, *, retry: Retry | None = None,
                 max_tokens: int | None = None, extra_body: dict | None = None) -> None:
        import anthropic
        self._sdk = anthropic
        self.retry = retry or Retry()
        kwargs = {"api_key": key, "max_retries": 0, "timeout": self.retry.timeout}
        if base_url:
            kwargs["base_url"] = base_url.rstrip("/").removesuffix("/v1")
        self.client = anthropic.Anthropic(**kwargs)
        self.model = model
        self.max_tokens = max_tokens or ANTHROPIC_MAX_TOKENS
        self.extra_body = extra_body or {}
        self.messages: list[dict] = []

    def start(self, prompt: str) -> None:
        self.messages = [{"role": "user", "content": prompt}]

    def _create(self):
        for n in range(self.retry.attempts):
            retry_after = None
            try:
                return self.client.messages.create(
                    model=self.model, max_tokens=self.max_tokens, messages=self.messages,
                    tools=[{"name": TOOL_NAME, "description": TOOL_DESCRIPTION, "input_schema": TOOL_SCHEMA}],
                    cache_control={"type": "ephemeral"}, extra_body=self.extra_body or None)
            except self._sdk.APIStatusError as exc:
                code = exc.status_code
                if code in FATAL_STATUS:
                    raise ConfigError(f"HTTP {code}: {str(exc.message)[:300]}") from None
                if code not in RETRY_STATUS and code < 500:
                    raise ApiError(f"HTTP {code}: {str(exc.message)[:300]}") from None
                retry_after = exc.response.headers.get("retry-after")
                last = f"HTTP {code}"
            except self._sdk.APIConnectionError as exc:
                last = f"{type(exc).__name__}: {exc}"
            if n + 1 < self.retry.attempts:
                self.retry.pause(n, retry_after)
        raise ApiError(f"после {self.retry.attempts} попыток: {last}")

    def step(self) -> Turn:
        return _parse(self._step)

    def _step(self) -> Turn:
        resp = self._create()
        blocks = [b.model_dump(mode="json", exclude_none=True) for b in resp.content]
        if blocks:
            self.messages.append({"role": "assistant", "content": blocks})
        calls = [ToolCall(b["id"], b["name"], b.get("input") if isinstance(b.get("input"), dict)
                          else {"__raw__": b.get("input")}) for b in blocks if b.get("type") == "tool_use"]
        u = resp.usage
        return Turn("".join(b.get("text", "") for b in blocks if b.get("type") == "text"), calls,
                    _usage(u.input_tokens, u.output_tokens, u.cache_creation_input_tokens, u.cache_read_input_tokens),
                    resp.model, resp.stop_reason or "", resp.id)

    def add_results(self, results: list[tuple[str, str, bool]]) -> None:
        self.messages.append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": i, "content": text or "(нет вывода)", "is_error": err}
            for i, text, err in results]})


class ScriptedChat:
    """Подставная модель без сети (проверка установки): выполняет заданные команды по очереди и заканчивает."""

    model = "scripted-stub"

    def __init__(self, commands: list[str]) -> None:
        self.commands = list(commands)
        self.results: list[tuple[str, str, bool]] = []

    def start(self, prompt: str) -> None:
        self._left = list(self.commands)

    def step(self) -> Turn:
        calls = [ToolCall("stub_" + uuid.uuid4().hex[:12], TOOL_NAME, {"command": self._left.pop(0)})] \
            if self._left else []
        return Turn("" if calls else "Готово.", calls, _usage(), self.model)

    def add_results(self, results: list[tuple[str, str, bool]]) -> None:
        self.results += results
