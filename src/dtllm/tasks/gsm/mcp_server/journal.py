"""Журнал эпизода сервера в JSONL: одна запись на вызов плюс начало и итог эпизода.

Журнал читает оркестратор, агент пути к нему не знает. В записях есть полное оценённое решение
и стоимость в модели сервера (даже при `feedback off`): стоимость в обеих моделях потом
считает оркестратор по решению.
"""

import json
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any


def normalize(value: Any) -> Any:
    """Нормализованный вид аргументов: ключи отсортированы, только типы JSON."""
    return json.loads(json.dumps(value, sort_keys=True, ensure_ascii=False, default=str))


class Journal:
    def __init__(self, path: Path | None) -> None:
        self._started = perf_counter()
        self._file = None
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._file = path.open("x", encoding="utf-8", newline="\n")

    def write(self, event: str, **data: Any) -> None:
        if self._file is None:
            return
        record = {
            "event": event, "ts": datetime.now(UTC).isoformat(timespec="milliseconds"),
            "t": round(perf_counter() - self._started, 6), **data,
        }
        self._file.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        self._file.flush()

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None
