"""Демон эпизодов: держит открытые MCP-сессии, отвечает по unix-сокету.

Запуск: `python -m dtllm.core.episodes.daemon --socket PATH`. Токен случайный
(`secrets.token_urlsafe`), в журнал и статус не попадает (там короткий необоротимый id).
Дочерние серверы получают безопасный минимум окружения, пути и переменные демона им не
передаются. Предметных терминов нет: что за сервер, знает только команда запуска.
"""

import argparse
import asyncio
import hashlib
import json
import os
import secrets
import shlex
import signal
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dtllm.core.mcp.client import McpConnection, ServerCommand, ToolInfo

from .protocol import MAX_LINE, socket_path


def parse_command(text: str) -> list[str]:
    """Разобрать строку команды по правилам shell (без обращения к самому shell)."""
    lex = shlex.shlex(text, posix=True)
    lex.whitespace_split = True
    lex.commenters = ""
    return list(lex)


@dataclass
class Session:
    conn: McpConnection
    tools: list[ToolInfo]
    public_id: str
    created: str
    log_path: str | None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    calls: int = 0
    log_file: Any = None


def _short_id(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()[:10]


class Daemon:
    def __init__(self) -> None:
        self.sessions: dict[str, Session] = {}
        self.stop = asyncio.Event()

    # --- журнал драйвера ---
    @staticmethod
    def _log(session: Session, **record: Any) -> None:
        if session.log_file is None:
            return
        entry = {"ts": datetime.now(UTC).isoformat(timespec="milliseconds"), **record}
        session.log_file.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
        session.log_file.flush()

    # --- операции ---
    async def op_register(self, req: dict[str, Any]) -> dict[str, Any]:
        argv = req.get("server_cmd")
        if isinstance(argv, str):
            argv = parse_command(argv)
        if not isinstance(argv, list) or not argv or not all(type(a) is str for a in argv):
            return {"ok": False, "error": "server_cmd: ожидается строка или непустой список строк."}
        log_path = req.get("log")
        log_file = None
        if log_path is not None:
            path = Path(str(log_path))
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                log_file = path.open("x", encoding="utf-8", newline="\n")
            except FileExistsError:
                return {"ok": False, "error": f"Журнал уже существует: {path}."}
        conn = McpConnection(ServerCommand(tuple(argv)))
        try:
            await conn.open()
            tools = await conn.list_tools()
        except Exception as exc:  # noqa: BLE001
            await conn.close()
            if log_file is not None:
                log_file.close()
            return {"ok": False, "error": f"Не удалось запустить сервер: {exc}"}
        token = secrets.token_urlsafe(24)
        session = Session(
            conn, tools, _short_id(token), datetime.now(UTC).isoformat(timespec="seconds"),
            str(log_path) if log_path is not None else None, log_file=log_file,
        )
        self.sessions[token] = session
        self._log(session, event="register", tools=[t.name for t in tools])
        return {"ok": True, "token": token}

    def _session(self, req: dict[str, Any]) -> Session | None:
        token = req.get("token")
        return self.sessions.get(token) if type(token) is str else None

    async def op_tools(self, req: dict[str, Any]) -> dict[str, Any]:
        session = self._session(req)
        if session is None:
            return {"ok": False, "error": "Неизвестный токен."}
        return {"ok": True, "tools": [t.to_dict() for t in session.tools]}

    async def op_call(self, req: dict[str, Any]) -> dict[str, Any]:
        session = self._session(req)
        if session is None:
            return {"ok": False, "error": "Неизвестный токен."}
        tool, arguments = req.get("tool"), req.get("arguments", {})
        if type(tool) is not str or not isinstance(arguments, dict):
            return {"ok": False, "error": "call: нужны tool (строка) и arguments (объект)."}
        async with session.lock:
            if not session.conn.alive:
                return {"ok": False, "error": "Сервер эпизода уже завершил работу."}
            try:
                result = await session.conn.call_tool(tool, arguments)
            except Exception as exc:  # noqa: BLE001
                self._log(session, event="call", tool=tool, arguments=arguments, error=str(exc))
                return {"ok": False, "error": f"Сбой вызова: {exc}"}
            session.calls += 1
        self._log(session, event="call", tool=tool, arguments=arguments,
                  is_error=result.is_error, result=result.data)
        return {"ok": True, "is_error": result.is_error, "result": result.data}

    async def _close_session(self, token: str) -> bool:
        session = self.sessions.pop(token, None)
        if session is None:
            return False
        self._log(session, event="close", calls=session.calls)
        await session.conn.close()
        if session.log_file is not None:
            session.log_file.close()
        return True

    async def op_close(self, req: dict[str, Any]) -> dict[str, Any]:
        token = req.get("token")
        if type(token) is not str or not await self._close_session(token):
            return {"ok": False, "error": "Неизвестный токен."}
        return {"ok": True}

    async def op_status(self, req: dict[str, Any]) -> dict[str, Any]:
        return {"ok": True, "sessions": [
            {"id": s.public_id, "created": s.created, "calls": s.calls,
             "alive": s.conn.alive, "log": s.log_path}
            for s in self.sessions.values()
        ]}

    async def op_ping(self, req: dict[str, Any]) -> dict[str, Any]:
        return {"ok": True, "pid": os.getpid()}

    async def op_shutdown(self, req: dict[str, Any]) -> dict[str, Any]:
        self.stop.set()
        return {"ok": True}

    async def handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            line = await reader.readline()
            try:
                req = json.loads(line.decode("utf-8"))
                op = req["op"] if isinstance(req, dict) else None
                handler = getattr(self, f"op_{op}", None) if type(op) is str else None
                resp = await handler(req) if handler else {"ok": False, "error": f"Неизвестная операция: {op!r}."}
            except (ValueError, KeyError, UnicodeDecodeError) as exc:
                resp = {"ok": False, "error": f"Неверный запрос: {exc}"}
            writer.write((json.dumps(resp, ensure_ascii=False, default=str) + "\n").encode("utf-8"))
            await writer.drain()
        except ConnectionError:
            pass
        finally:
            writer.close()

    async def shutdown_sessions(self) -> None:
        for token in list(self.sessions):
            await self._close_session(token)


async def serve(path: str) -> None:
    sock = Path(path)
    if sock.exists():
        try:  # живой демон на этом сокете: не перехватываем
            _, w = await asyncio.open_unix_connection(path)
            w.close()
            raise SystemExit(f"Сокет {path} уже занят работающим демоном.")
        except (ConnectionError, FileNotFoundError):
            sock.unlink()
    daemon = Daemon()
    server = await asyncio.start_unix_server(daemon.handle, path=path, limit=MAX_LINE)
    os.chmod(path, 0o600)
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, daemon.stop.set)
    print(f"dtllm-episodes: слушаю {path}, pid {os.getpid()}", file=sys.stderr, flush=True)
    try:
        await daemon.stop.wait()
    finally:
        server.close()
        await daemon.shutdown_sessions()
        await server.wait_closed()
        if sock.exists():
            sock.unlink()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Демон эпизодов: держит MCP-сессии для агентов с shell.")
    parser.add_argument("--socket", default=None, help="Путь unix-сокета (по умолчанию из окружения или /tmp).")
    args = parser.parse_args(argv)
    asyncio.run(serve(socket_path(args.socket)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
