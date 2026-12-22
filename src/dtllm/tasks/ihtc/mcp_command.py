"""Команда запуска MCP-сервера IHTC (общая для обёртки регистрации и `McpEnvironment`)."""

import sys
from pathlib import Path


def server_argv(canon: Path | str, *, budget: int, log: Path | str | None = None) -> list[str]:
    argv = [sys.executable, "-m", "dtllm.tasks.ihtc.mcp_server", "--canon", str(Path(canon).resolve()),
            "--budget", str(budget)]
    if log is not None:
        argv += ["--log", str(Path(log).resolve())]
    return argv
