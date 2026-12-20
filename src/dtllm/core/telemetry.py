"""Журнал эпизода в JSONL: одно событие на строку, новый файл на каждый эпизод.

Ключи API и заголовки авторизации в журнал не попадают: поля с такими именами
заменяются на `***`, а адаптеры моделей ключи в события не передают.
"""

import json
from pathlib import Path
from time import perf_counter
from typing import Any

_SECRET_FIELDS = frozenset({"api_key", "apikey", "key", "authorization", "token", "password", "secret"})


def _scrub(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            k: ("***" if str(k).lower() in _SECRET_FIELDS else _scrub(v)) for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_scrub(v) for v in value]
    return value


class Telemetry:
    """События эпизода; при заданном пути пишутся сразу (режим `x`: существующий файл не трогается)."""

    def __init__(self, path: Path | None = None) -> None:
        self.events: list[dict[str, Any]] = []
        self._started = perf_counter()
        self._file = None
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._file = path.open("x", encoding="utf-8", newline="\n")

    def log(self, event: str, **data: Any) -> None:
        record = {"t": round(perf_counter() - self._started, 6), "event": event, **_scrub(data)}
        self.events.append(record)
        if self._file is not None:
            self._file.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            self._file.flush()

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None
