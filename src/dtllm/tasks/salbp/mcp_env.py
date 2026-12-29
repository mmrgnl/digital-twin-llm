"""`McpEnvironment` для SALBP-1: каркас и модели работают с MCP-сервером через stdio."""

from importlib.resources import files
from pathlib import Path

from dtllm.core.mcp import McpEnvironment

from .mcp_command import server_argv

MCP_PROMPT_VERSION = "salbp-mcp-system-v1"


def load_mcp_prompt() -> str:
    return files("dtllm.tasks.salbp").joinpath("prompts/system_mcp_v1.txt").read_text(encoding="utf-8")


def salbp_mcp_environment(
    canon: Path | str, *, feedback: str = "on", tools: str = "graph", budget: int, log: Path | str | None = None,
) -> McpEnvironment:
    """Среда на отдельном процессе сервера; использовать как контекстный менеджер."""
    argv = server_argv(canon, feedback=feedback, tools=tools, budget=budget, log=log)
    return McpEnvironment(
        argv, task_id=f"salbp-mcp-{tools}-fb{feedback}", prompt_version=MCP_PROMPT_VERSION,
        system_prompt=load_mcp_prompt(), brief={"family": "line_balancing", "tools": tools, "feedback": feedback},
        best_tool="best_so_far", best_score_key="n_stations",
    )
