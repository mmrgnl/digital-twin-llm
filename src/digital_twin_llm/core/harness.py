"""Цикл агента: промпт → ответ модели → инструмент → бюджет → телеметрия."""

import json
from dataclasses import asdict, dataclass
from importlib.resources import files
from pathlib import Path
from time import perf_counter
from typing import Any

from .model import AgentModel, AgentReply
from .task import Budget, Counters, Environment

PROMPT_VERSION = "gsm-system-v1"

_TOOLS = frozenset({
    "get_case_summary", "get_stage_neighborhood", "get_current_solution",
    "propose_solution", "finish",
})


def _load_prompt() -> str:
    return (
        files("digital_twin_llm.core")
        .joinpath("prompts/gsm_system_v1.txt")
        .read_text(encoding="utf-8")
    )


def tool_schemas() -> list[dict[str, Any]]:
    """Описания инструментов для API с function calling (OpenAI-совместимые)."""
    return [
        {"type": "function", "function": {
            "name": "get_case_summary",
            "description": "Полное описание экземпляра: стадии с параметрами и рёбра графа.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        }},
        {"type": "function", "function": {
            "name": "get_stage_neighborhood",
            "description": "Предшественники и последователи одной стадии.",
            "parameters": {"type": "object", "properties": {
                "stage_id": {"type": "string", "description": "ID стадии из описания экземпляра."},
            }, "required": ["stage_id"], "additionalProperties": False},
        }},
        {"type": "function", "function": {
            "name": "get_current_solution",
            "description": "Текущий допустимый план (сроки всех стадий) и его стоимость.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        }},
        {"type": "function", "function": {
            "name": "propose_solution",
            "description": "Оценить кандидата: сроки SI и S для КАЖДОЙ стадии, целые >= 0.",
            "parameters": {"type": "object", "properties": {"stages": {
                "type": "object",
                "additionalProperties": {"type": "object", "properties": {
                    "si": {"type": "integer", "minimum": 0},
                    "s": {"type": "integer", "minimum": 0},
                }, "required": ["si", "s"], "additionalProperties": False},
            }}, "required": ["stages"], "additionalProperties": False},
        }},
        {"type": "function", "function": {
            "name": "finish",
            "description": "Завершить эпизод, когда улучшений нет или бюджет исчерпан.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        }},
    ]


@dataclass(frozen=True)
class EpisodeResult:
    case_id: str
    prompt_version: str
    stop_reason: str
    counters: dict[str, int]
    best_cost: float | None
    best_candidate: dict[str, Any] | None
    seconds: float


def _valid_times(value: Any) -> bool:
    return type(value) is dict and all(
        type(stage) is str
        and type(times) is dict
        and set(times) == {"si", "s"}
        and type(times["si"]) is int
        and type(times["s"]) is int
        for stage, times in value.items()
    )


def _dispatch(
    env: Environment, reply: AgentReply, counters: Counters,
) -> tuple[str | None, dict[str, Any] | None]:
    """Выполняет инструмент; возвращает (ошибка, результат). Считает бюджет."""
    name, args = reply.tool, reply.arguments
    if name == "propose_solution":
        stages = args.get("stages")
        if not _valid_times(stages):
            return "Аргумент stages: ожидается {стадия: {si: int, s: int}}.", None
        counters.evaluations += 1
        return None, env.propose(stages)
    if name == "get_stage_neighborhood":
        stage_id = args.get("stage_id")
        if type(stage_id) is not str:
            return "Аргумент stage_id должен быть строкой.", None
        counters.graph_reads += 1
        try:
            return None, env.neighborhood(stage_id)
        except ValueError as error:
            return str(error), None
    if name == "get_case_summary":
        counters.graph_reads += 1
        return None, env.summary()
    if name == "get_current_solution":
        counters.graph_reads += 1
        return None, env.current_solution()
    return f"Неизвестный инструмент: {name}.", None


def run_episode(
    env: Environment, model: AgentModel, budget: Budget,
    telemetry: Path | None = None,
) -> EpisodeResult:
    """Один эпизод агента. Останавливается по finish, бюджету или таймауту."""
    started = perf_counter()
    counters = Counters()
    events: list[dict[str, Any]] = []

    def log(event: str, **data: Any) -> None:
        events.append({"t": round(perf_counter() - started, 6), "event": event, **data})

    history = [
        {"role": "system", "content": _load_prompt()},
        {"role": "user", "content": json.dumps(
            {"task": env.brief(), "budget": asdict(budget)}, ensure_ascii=False,
        )},
    ]
    log("start", case_id=env.case_id, prompt_version=PROMPT_VERSION)
    stop = None
    while stop is None:
        if perf_counter() - started > budget.max_seconds:
            stop = "timeout"
            break
        if (
            counters.model_calls >= budget.max_model_calls
            or counters.evaluations >= budget.max_evaluations
            or counters.graph_reads >= budget.max_graph_reads
            or (budget.max_tokens is not None and counters.tokens >= budget.max_tokens)
        ):
            stop = "budget_exhausted"
            break
        counters.model_calls += 1
        reply = model.respond(history)
        counters.tokens += reply.tokens
        log("model_reply", tool=reply.tool, tokens=reply.tokens)
        if reply.tool is None or reply.tool not in _TOOLS:
            history.append({"role": "assistant", "content": reply.raw})
            message = f"Неизвестный инструмент: {reply.tool!r}. Доступны: {sorted(_TOOLS)}."
            history.append({"role": "user", "content": message})
            log("tool_error", error=message)
            continue
        call_id = f"call_{counters.model_calls}"
        history.append({"role": "assistant", "tool_call": {
            "id": call_id, "name": reply.tool, "arguments": dict(reply.arguments),
        }})
        if reply.tool == "finish":
            stop = "finished"
            break
        error, payload = _dispatch(env, reply, counters)
        history.append({"role": "tool", "tool_call_id": call_id, "content": json.dumps(
            payload if error is None else {"error": error},
            ensure_ascii=False, default=str,
        )})
        log("tool_call", tool=reply.tool, ok=error is None, error=error)

    best_cost, best_candidate = env.best()
    result = EpisodeResult(
        env.case_id, PROMPT_VERSION, stop, asdict(counters),
        best_cost, best_candidate, perf_counter() - started,
    )
    log("stop", reason=stop, counters=asdict(counters))
    if telemetry is not None:
        telemetry.parent.mkdir(parents=True, exist_ok=True)
        with telemetry.open("x", encoding="utf-8", newline="\n") as file:
            for event in events:
                file.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
    return result
