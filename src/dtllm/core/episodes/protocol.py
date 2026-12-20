"""Протокол демона эпизодов: один JSON на строку по unix-сокету.

Запрос: `{"op": ..., ...}`. Ответ: `{"ok": true, ...}` либо `{"ok": false, "error": "..."}`.
Операции: `ping`, `register`, `tools`, `call`, `close`, `status`, `shutdown`.
"""

import json
import os
import socket
from pathlib import Path
from typing import Any

SOCKET_ENV = "DTLLM_EPISODES_SOCKET"
DEFAULT_SOCKET = "/tmp/dtllm-episodes.sock"
MAX_LINE = 256 * 1024 * 1024


def socket_path(explicit: str | Path | None = None) -> str:
    """Путь сокета: явный аргумент, затем переменная окружения, затем путь по умолчанию."""
    return str(explicit) if explicit else os.environ.get(SOCKET_ENV) or DEFAULT_SOCKET


def request(path: str | Path, payload: dict[str, Any], timeout: float | None = None) -> dict[str, Any]:
    """Отправить запрос демону и дождаться ответа."""
    data = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        sock.connect(str(path))
        sock.sendall(data)
        chunks: list[bytes] = []
        while True:
            chunk = sock.recv(1 << 20)
            if not chunk:
                break
            chunks.append(chunk)
            if chunk.endswith(b"\n"):
                break
    line = b"".join(chunks).decode("utf-8")
    if not line.strip():
        raise ConnectionError("Демон закрыл соединение без ответа.")
    return json.loads(line)
