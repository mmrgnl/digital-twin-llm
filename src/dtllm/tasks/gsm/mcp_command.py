"""Команда запуска MCP-сервера цепей (общая для обёртки регистрации и `McpEnvironment`)."""

import sys
from pathlib import Path


def server_argv(
    canon: Path | str, *, model: str = "moncayo", feedback: str = "on", tools: str = "graph",
    budget: int, log: Path | str | None = None, cost_info: str = "full",
) -> list[str]:
    argv = [
        sys.executable, "-m", "dtllm.tasks.gsm.mcp_server", "--canon", str(Path(canon).resolve()),
        "--model", model, "--feedback", feedback, "--tools", tools, "--budget", str(budget),
    ]
    if cost_info != "full":   # по умолчанию команда A-v1 не меняется
        argv += ["--cost-info", cost_info]
    if log is not None:
        argv += ["--log", str(Path(log).resolve())]
    return argv
