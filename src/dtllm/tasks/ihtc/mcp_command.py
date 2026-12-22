"""Команда запуска MCP-сервера IHTC (общая для обёртки регистрации и `McpEnvironment`)."""

import sys
from pathlib import Path


def server_argv(canon: Path | str, *, budget: int, log: Path | str | None = None, min_evaluations: int = 0,
                batch: bool = False) -> list[str]:
    argv = [sys.executable, "-m", "dtllm.tasks.ihtc.mcp_server", "--canon", str(Path(canon).resolve()),
            "--budget", str(budget)]
    if log is not None:
        argv += ["--log", str(Path(log).resolve())]
    if min_evaluations:
        argv += ["--min-evaluations", str(min_evaluations)]
    if batch:
        argv += ["--batch"]
    return argv
