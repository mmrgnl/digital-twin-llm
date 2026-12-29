"""`McpEnvironment` для IHTC: каркас и модели работают с MCP-сервером через stdio."""

from pathlib import Path

from dtllm.core.mcp import McpEnvironment

from .environment import BRIEF, PROMPT_VERSION, load_prompt
from .mcp_command import server_argv


def ihtc_mcp_environment(canon: Path | str, *, budget: int, log: Path | str | None = None,
                         min_evaluations: int = 0, batch: bool = False) -> McpEnvironment:
    """Среда на отдельном процессе сервера; использовать как контекстный менеджер."""
    return McpEnvironment(
        server_argv(canon, budget=budget, log=log, min_evaluations=min_evaluations, batch=batch), task_id="ihtc-mcp", prompt_version=PROMPT_VERSION,
        system_prompt=load_prompt(), brief=dict(BRIEF), best_tool="get_plan", best_score_key="cost",
    )
