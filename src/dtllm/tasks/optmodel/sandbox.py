"""Запуск программы агента: отдельный процесс, sandbox-exec (macOS), без сети и без чтения файлов пользователя.

Разрешены чтение системы, интерпретатора и пакетов .venv, запись только во временный каталог запуска.
Сам пакет dtllm, data/, закрытые папки и /private/tmp программе недоступны.
"""

from __future__ import annotations

import os
import re
import signal
import subprocess
import sys
import sysconfig
import tempfile
import time
from pathlib import Path

TIME_LIMIT = 60.0
MAX_OUTPUT = 6000
_OBJECTIVE = re.compile(r"^\s*OBJECTIVE:\s*(\S+)\s*$", re.MULTILINE)


def _profile(work: Path) -> str:
    venv = Path(sys.prefix).resolve()
    site = Path(sysconfig.get_paths()["purelib"]).resolve()
    return f"""(version 1)
(allow default)
(deny network*)
(deny file-write*)
(deny file-read-data (subpath "/Users") (subpath "/private/tmp") (subpath "/private/var/folders") (subpath "/Volumes"))
(allow file-read-data (subpath "{site}") (literal "{venv}/pyvenv.cfg") (subpath "{venv}/bin") (subpath "{work}"))
(allow file-write* (subpath "{work}") (literal "/dev/null"))
"""


def _clip(text: str) -> str:
    if len(text) <= MAX_OUTPUT:
        return text
    half = MAX_OUTPUT // 2
    return f"{text[:half]}\n... [{len(text) - MAX_OUTPUT} characters omitted] ...\n{text[-half:]}"


def objective(stdout: str) -> str | None:
    """Последняя строка вида `OBJECTIVE: <значение>`."""
    found = _OBJECTIVE.findall(stdout)
    return found[-1] if found else None


def run_code(code: str, time_limit: float = TIME_LIMIT) -> dict:
    with tempfile.TemporaryDirectory(prefix="om_") as tmp:
        work = Path(tmp).resolve()
        (work / "main.py").write_text(code, encoding="utf-8")
        env = {"PATH": "/usr/bin:/bin", "HOME": str(work), "TMPDIR": str(work), "LANG": "en_US.UTF-8",
               "OMP_NUM_THREADS": "2", "PYTHONDONTWRITEBYTECODE": "1"}
        t0 = time.monotonic()
        proc = subprocess.Popen(["/usr/bin/sandbox-exec", "-p", _profile(work), sys.executable, "-I", "main.py"],
                                cwd=work, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True, errors="replace", start_new_session=True)
        timed_out = False
        try:
            out, err = proc.communicate(timeout=time_limit)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(proc.pid, signal.SIGKILL)
            out, err = proc.communicate()
    return {"exit_code": proc.returncode, "timed_out": timed_out, "seconds": round(time.monotonic() - t0, 2),
            "stdout": _clip(out), "stderr": _clip(err), "objective": objective(out)}
