"""Цикл агента: промпт → ответ модели → инструмент → бюджет → телеметрия.

Системный промпт и инструменты приходят от среды (`Environment`). Каркас знает только виды
инструментов: `evaluate` списывает бюджет оценок (каждый вызов, в том числе с неверными
аргументами и недопустимым решением), `read` списывает бюджет чтений, `finish` завершает
эпизод (если у среды есть метод `finalize`, он вызывается первым, и его `ToolError`
возвращается агенту без остановки). Если агент закончил без `finish` (бюджет, время),
засчитывается лучшее решение среды.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

from .budget import Budget, Counters
from .environment import Environment, ToolError, ToolSpec, openai_tools
from .llm.base import AgentModel
from .telemetry import Telemetry

FINISH_TOOL = "finish"


@dataclass(frozen=True)
class EpisodeResult:
    task_id: str
    prompt_version: str
    stop_reason: str
    counters: dict[str, int]
    best_score: float | None
    best_solution: dict[str, Any] | None
    seconds: float


def _check_specs(specs: list[ToolSpec]) -> dict[str, ToolSpec]:
    by_name = {spec.name: spec for spec in specs}
    if len(by_name) != len(specs):
        raise ValueError("Имена инструментов должны быть уникальны.")
    finish = [spec for spec in specs if spec.kind == "finish"]
    if len(finish) != 1 or finish[0].name != FINISH_TOOL:
        raise ValueError(f"Нужен ровно один инструмент вида finish с именем {FINISH_TOOL!r}.")
    return by_name


def run_episode(
    env: Environment, model: AgentModel, budget: Budget, telemetry: Path | None = None,
) -> EpisodeResult:
    """Один эпизод агента. Останавливается по finish, бюджету или таймауту."""
    started = perf_counter()
    counters = Counters()
    specs = env.tool_specs()
    by_name = _check_specs(specs)
    tools = openai_tools(specs)
    log = Telemetry(telemetry)
    try:
        history: list[dict[str, Any]] = [
            {"role": "system", "content": env.system_prompt()},
            {"role": "user", "content": json.dumps(
                {"task": env.brief(), "budget": asdict(budget)}, ensure_ascii=False,
            )},
        ]
        log.log("start", task_id=env.task_id, prompt_version=env.prompt_version, budget=asdict(budget))
        stop = None
        while stop is None:
            if perf_counter() - started > budget.max_seconds:
                stop = "timeout"
                break
            if (
                counters.model_calls >= budget.max_model_calls
                or counters.evaluations >= budget.max_evaluations
                or counters.reads >= budget.max_reads
                or (budget.max_tokens is not None and counters.tokens >= budget.max_tokens)
            ):
                stop = "budget_exhausted"
                break
            counters.model_calls += 1
            reply = model.respond(history, tools)
            counters.tokens += reply.tokens
            log.log("model_reply", tool=reply.tool, tokens=reply.tokens)
            spec = by_name.get(reply.tool) if reply.tool is not None else None
            if spec is None:
                history.append({"role": "assistant", "content": reply.raw})
                message = f"Неизвестный инструмент: {reply.tool!r}. Доступны: {sorted(by_name)}."
                history.append({"role": "user", "content": message})
                log.log("tool_error", error=message)
                continue
            call_id = f"call_{counters.model_calls}"
            history.append({"role": "assistant", "tool_call": {
                "id": call_id, "name": spec.name, "arguments": dict(reply.arguments),
            }})
            if spec.kind == "finish":
                # Среда может принять завершение сама (например, MCP-сервер с отправкой решения).
                finalize = getattr(env, "finalize", None)
                if callable(finalize):
                    try:
                        finalize(reply.arguments)
                    except ToolError as tool_error:
                        history.append({"role": "tool", "tool_call_id": call_id, "content": json.dumps(
                            {"error": str(tool_error)}, ensure_ascii=False,
                        )})
                        log.log("tool_call", tool=spec.name, kind=spec.kind, ok=False, error=str(tool_error))
                        continue
                stop = "finished"
                break
            if spec.kind == "evaluate":
                counters.evaluations += 1
            else:
                counters.reads += 1
            error = None
            payload: dict[str, Any] | None = None
            try:
                payload = env.call(spec.name, reply.arguments)
            except ToolError as tool_error:
                error = str(tool_error)
            history.append({"role": "tool", "tool_call_id": call_id, "content": json.dumps(
                payload if error is None else {"error": error}, ensure_ascii=False, default=str,
            )})
            log.log("tool_call", tool=spec.name, kind=spec.kind, ok=error is None, error=error)

        best_score, best_solution = env.best()
        result = EpisodeResult(
            env.task_id, env.prompt_version, stop, asdict(counters),
            best_score, best_solution, perf_counter() - started,
        )
        log.log("stop", reason=stop, counters=asdict(counters), best_score=best_score)
        return result
    finally:
        log.close()
