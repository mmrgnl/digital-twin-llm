"""«Оболочка» агента. Настоящая оболочка не запускается никогда.

Строка модели разбирается здесь же. Исполняется только одна форма, заданная в промпте:

    <команда из промпта> <свой токен> <инструмент> ['<JSON>']

Она передаётся модулю `dtllm.core.episodes.call` (отдельный процесс Python со списком аргументов, без shell, с
пустым окружением без ключей). Всё остальное получает отказ текстом; вызов всё равно записывается в транскрипт и
оценивается обычным аудитом. Два ответа повторяют то, что модель увидела бы в прежней настройке: незакрытая
кавычка (ошибка оболочки) и чужой или искажённый токен («Неизвестный токен», как отвечает драйвер).
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import sys

from dtllm.core.episodes.call import COMPACT_ENV
from dtllm.core.episodes.protocol import SOCKET_ENV

MAX_OUTPUT_CHARS = 30_000          # как предел вывода инструмента Bash у прежних агентов
CALL_TIMEOUT = 900.0
MAX_COMMAND_CHARS = 100_000        # длиннее не передать аргументом процесса
DAEMON_DOWN = "Демон эпизодов недоступен"


class DaemonDown(RuntimeError):
    """Сбой инфраструктуры: эпизод прерывается, это не ответ модели."""


def _encodable(text: str) -> bool:
    """Нет одиночных суррогатов (такую строку нельзя передать процессу и записать в UTF-8)."""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


class Shell:
    def __init__(self, token: str, call_prefix: str, socket: str, *, compact: bool = False) -> None:
        self.token = token
        self.call_prefix = call_prefix
        self.socket = socket
        self.compact = compact
        self._strict = re.compile(re.escape(call_prefix) + r" (\S+) ([A-Za-z_][A-Za-z0-9_]*)(?: '([^']*)')?")

    def run(self, command: str) -> tuple[str, bool]:
        """Вернуть (текст ответа, is_error)."""
        if "\x00" in command or len(command) > MAX_COMMAND_CHARS or not _encodable(command):
            return ("Отказано: команда содержит недопустимые символы или слишком длинная. "
                    "Ничего не выполнено."), True
        stripped = command.strip()
        m = self._strict.fullmatch(stripped)
        if m:
            token, tool, raw = m.groups()
            if token != self.token:
                return 'Exit code 1\n{"error": "Неизвестный токен."}', True
            return self._call(tool, raw)
        if stripped.startswith(self.call_prefix + " ") and "\n" not in stripped:
            try:
                shlex.split(stripped)
            except ValueError:
                return "Exit code 1\n(eval):1: unmatched quote", True
        return ("Отказано: выполняется только одна простая команда ровно в форме из задания "
                "(команда с вашим токеном, имя инструмента, один JSON-объект в одинарных кавычках). "
                "Ничего не выполнено."), True

    def _call(self, tool: str, raw: str | None) -> tuple[str, bool]:
        argv = [sys.executable, "-m", "dtllm.core.episodes.call", self.token, tool]
        if raw is not None:
            argv.append(raw)
        env = {"PATH": os.environ.get("PATH", ""), "PYTHONIOENCODING": "utf-8", SOCKET_ENV: self.socket}
        if self.compact:
            env[COMPACT_ENV] = "1"
        try:
            proc = subprocess.run(argv, env=env, capture_output=True, text=True, encoding="utf-8",
                                  timeout=CALL_TIMEOUT, check=False)
        except subprocess.TimeoutExpired as exc:
            raise DaemonDown(f"вызов инструмента не ответил за {CALL_TIMEOUT:.0f} с") from exc
        out = proc.stdout.rstrip("\n")
        if proc.returncode and DAEMON_DOWN in out:
            raise DaemonDown(out[:300])
        if len(out) > MAX_OUTPUT_CHARS:
            out = out[:MAX_OUTPUT_CHARS] + f"\n... [вывод обрезан: всего {len(out)} символов]"
        if proc.returncode:
            return f"Exit code {proc.returncode}\n{out or proc.stderr[-500:]}", True
        return out, False
