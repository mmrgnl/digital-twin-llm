"""Команда запуска MCP-сервера SALBP-1 (общая для обёртки регистрации и `McpEnvironment`)."""

import sys
from pathlib import Path


def server_argv(
    canon: Path | str, *, feedback: str = "on", tools: str = "graph", budget: int, log: Path | str | None = None,
) -> list[str]:
    argv = [
        sys.executable, "-m", "dtllm.tasks.salbp.mcp_server", "--canon", str(Path(canon).resolve()),
        "--feedback", feedback, "--tools", tools, "--budget", str(budget),
    ]
    if log is not None:
        argv += ["--log", str(Path(log).resolve())]
    return argv
