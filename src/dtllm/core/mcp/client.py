"""Клиент MCP по stdio: асинхронное соединение и синхронная обёртка.

Команда запуска сервера передаётся снаружи (`ServerCommand`). Соединение живёт в собственной
задаче asyncio: контексты stdio и сессии входят и выходят в одной задаче, как требует anyio.
Окружение дочернего процесса — безопасный минимум MCP (PATH, HOME и т. п.), переменные
родителя не наследуются.
"""

import asyncio
import json
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from .kinds import KIND_META_KEY

_KINDS = ("read", "evaluate", "finish")


@dataclass(frozen=True)
class ServerCommand:
    argv: tuple[str, ...]
    env: Mapping[str, str] | None = None
    cwd: str | None = None

    def __post_init__(self) -> None:
        if not self.argv or not all(type(a) is str for a in self.argv):
            raise ValueError("argv: непустой список строк.")


@dataclass(frozen=True)
class ToolInfo:
    name: str
    description: str
    input_schema: Mapping[str, Any]
    meta: Mapping[str, Any] = field(default_factory=dict)
    read_only_hint: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name, "description": self.description, "input_schema": dict(self.input_schema),
        }
        kind = self.meta.get(KIND_META_KEY)
        if kind is not None:
            out["kind"] = kind
        return out


@dataclass(frozen=True)
class ToolResult:
    is_error: bool
    text: str
    data: Any  # разобранный JSON текста ответа (или сам текст, если это не JSON)


def tool_kind(info: ToolInfo, kinds: Mapping[str, str] | None = None) -> str:
    """Вид инструмента: метаданные сервера, затем конфигурация задачи, затем аннотация read-only."""
    kind = info.meta.get(KIND_META_KEY)
    if kind is None and kinds is not None:
        kind = kinds.get(info.name)
    if kind is None and info.read_only_hint:
        kind = "read"
    if kind not in _KINDS:
        raise ValueError(f"Не определён вид инструмента {info.name!r} (ожидается один из {_KINDS}).")
    return kind


def _to_info(tool: Any) -> ToolInfo:
    annotations = tool.annotations
    return ToolInfo(
        name=tool.name, description=tool.description or "", input_schema=tool.input_schema,
        meta=dict(tool.meta or {}), read_only_hint=getattr(annotations, "read_only_hint", None),
    )


def _to_result(result: Any) -> ToolResult:
    text = "\n".join(c.text for c in result.content if getattr(c, "type", None) == "text")
    try:
        data: Any = json.loads(text)
    except ValueError:
        data = text
    return ToolResult(bool(result.is_error), text, data)


class McpConnection:
    """Открытая сессия с сервером по stdio (asyncio)."""

    def __init__(self, command: ServerCommand) -> None:
        self._command = command
        self._session: ClientSession | None = None
        self._ready = asyncio.Event()
        self._closing = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._error: BaseException | None = None

    @property
    def command(self) -> ServerCommand:
        return self._command

    async def _run(self) -> None:
        params = StdioServerParameters(
            command=self._command.argv[0], args=list(self._command.argv[1:]),
            env=dict(self._command.env) if self._command.env is not None else None,
            cwd=self._command.cwd,
        )
        try:
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    self._session = session
                    self._ready.set()
                    await self._closing.wait()
        except BaseException as exc:  # noqa: BLE001 - причина старта или обрыва уходит вызывающему
            self._error = exc
        finally:
            self._session = None
            self._ready.set()

    async def open(self) -> None:
        self._task = asyncio.create_task(self._run())
        await self._ready.wait()
        if self._session is None:
            raise ConnectionError(f"Не удалось подключиться к серверу: {self._error!r}")

    @property
    def alive(self) -> bool:
        return self._session is not None and self._task is not None and not self._task.done()

    def _need_session(self) -> ClientSession:
        if self._session is None:
            raise ConnectionError("Соединение с сервером закрыто.")
        return self._session

    async def list_tools(self) -> list[ToolInfo]:
        return [_to_info(t) for t in (await self._need_session().list_tools()).tools]

    async def call_tool(self, name: str, arguments: Mapping[str, Any] | None = None) -> ToolResult:
        result = await self._need_session().call_tool(name, dict(arguments or {}))
        return _to_result(result)

    async def close(self) -> None:
        self._closing.set()
        if self._task is not None:
            await self._task
            self._task = None


class SyncMcpClient:
    """Синхронная обёртка: цикл asyncio работает в фоновом потоке."""

    def __init__(self, command: ServerCommand) -> None:
        self._command = command
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._conn: McpConnection | None = None

    def _run(self, coro: Any) -> Any:
        assert self._loop is not None
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result()

    def start(self) -> None:
        if self._loop is not None:
            return
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, name="mcp-client", daemon=True)
        self._thread.start()
        self._conn = McpConnection(self._command)
        try:
            self._run(self._conn.open())
        except BaseException:
            self._stop_loop()
            raise

    def _stop_loop(self) -> None:
        loop, thread = self._loop, self._thread
        self._loop = self._thread = self._conn = None
        if loop is not None:
            loop.call_soon_threadsafe(loop.stop)
            if thread is not None:
                thread.join(timeout=10)
            loop.close()

    def list_tools(self) -> list[ToolInfo]:
        assert self._conn is not None
        return self._run(self._conn.list_tools())

    def call(self, name: str, arguments: Mapping[str, Any] | None = None) -> ToolResult:
        assert self._conn is not None
        return self._run(self._conn.call_tool(name, arguments))

    def close(self) -> None:
        if self._conn is None:
            return
        try:
            self._run(self._conn.close())
        finally:
            self._stop_loop()

    def __enter__(self) -> "SyncMcpClient":
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
