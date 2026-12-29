"""`McpEnvironment` для цепей: каркас и модели работают с MCP-сервером цепей через stdio."""

from importlib.resources import files
from pathlib import Path

from dtllm.core.mcp import McpEnvironment

from .mcp_command import server_argv

MCP_PROMPT_VERSION = "gsm-mcp-system-v1"


def load_mcp_prompt() -> str:
    return files("dtllm.tasks.gsm").joinpath("prompts/system_mcp_v1.txt").read_text(encoding="utf-8")


def gsm_mcp_environment(
    canon: Path | str, *, model: str = "moncayo", feedback: str = "on", tools: str = "graph",
    budget: int, log: Path | str | None = None, cost_info: str = "full",
) -> McpEnvironment:
    """Среда на отдельном процессе сервера; использовать как контекстный менеджер."""
    argv = server_argv(canon, model=model, feedback=feedback, tools=tools, budget=budget, log=log, cost_info=cost_info)
    return McpEnvironment(
        argv, task_id=f"gsm-mcp-{model}-{tools}-fb{feedback}", prompt_version=MCP_PROMPT_VERSION,
        system_prompt=load_mcp_prompt(), brief={"family": "gsm", "tools": tools, "feedback": feedback},
        best_tool="best_so_far",
    )
