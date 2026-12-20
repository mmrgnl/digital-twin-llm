"""Среда семейства A для каркаса: граф цепи, текущее решение и оценка решений.

Реализует протокол `dtllm.core.environment.Environment` поверх канона `Chain` и оценщика
`model.evaluate` в одной из двух моделей (`moncayo` | `corrected`). Эталон и разбиение среде
недоступны: агент видит только цепь, текущее решение и вердикты оценщика.

Решение в инструментах: `stages: {id: {si, s}}` (целые >= 0); внутри переводится в формат
оценщика `{"S": {...}, "SI": {...}}`.
"""

from collections.abc import Mapping
from importlib.resources import files
from typing import Any

from dtllm.core.environment import ToolError, ToolSpec

from .baselines import common_start
from .canon.load import Chain
from .model.derived import Derived, compute_derived
from .model.evaluate import MODELS, evaluate

PROMPT_VERSION = "gsm-system-v1"


def load_prompt() -> str:
    return files("dtllm.tasks.gsm").joinpath("prompts/system_v1.txt").read_text(encoding="utf-8")


def to_plan(solution: Mapping[str, Mapping[str, int]]) -> dict[str, dict[str, int]]:
    """Формат оценщика `{"S", "SI"}` → формат агента `{id: {si, s}}`."""
    ids = list(solution["S"])
    return {i: {"si": int(solution["SI"].get(i, 0)), "s": int(solution["S"][i])} for i in ids}


def to_solution(stages: Mapping[str, Mapping[str, int]]) -> dict[str, dict[str, int]]:
    """Формат агента `{id: {si, s}}` → формат оценщика `{"S", "SI"}`."""
    return {
        "S": {i: t["s"] for i, t in stages.items()},
        "SI": {i: t["si"] for i, t in stages.items()},
    }


def _valid_stages(value: Any) -> bool:
    return type(value) is dict and all(
        type(stage) is str
        and type(times) is dict
        and set(times) == {"si", "s"}
        and type(times["si"]) is int
        and type(times["s"]) is int
        for stage, times in value.items()
    )


_NO_ARGS = {"type": "object", "properties": {}, "additionalProperties": False}

TOOL_SPECS: tuple[ToolSpec, ...] = (
    ToolSpec("get_case_summary", "Полное описание экземпляра: стадии с параметрами и рёбра графа.",
             _NO_ARGS, "read"),
    ToolSpec("get_stage_neighborhood", "Предшественники и последователи одной стадии.", {
        "type": "object",
        "properties": {"stage_id": {"type": "string", "description": "ID стадии из описания экземпляра."}},
        "required": ["stage_id"], "additionalProperties": False,
    }, "read"),
    ToolSpec("get_current_solution", "Текущий допустимый план (сроки всех стадий) и его стоимость.",
             _NO_ARGS, "read"),
    ToolSpec("propose_solution", "Оценить решение: сроки SI и S для КАЖДОЙ стадии, целые >= 0.", {
        "type": "object",
        "properties": {"stages": {
            "type": "object",
            "additionalProperties": {"type": "object", "properties": {
                "si": {"type": "integer", "minimum": 0},
                "s": {"type": "integer", "minimum": 0},
            }, "required": ["si", "s"], "additionalProperties": False},
        }},
        "required": ["stages"], "additionalProperties": False,
    }, "evaluate"),
    ToolSpec("finish", "Завершить эпизод, когда улучшений нет или бюджет исчерпан.", _NO_ARGS, "finish"),
)


class GsmEnvironment:
    def __init__(self, chain: Chain, model: str = "moncayo", start: dict | None = None) -> None:
        if model not in MODELS:
            raise ValueError(f"неизвестная модель оценки: {model!r}")
        self._chain = chain
        self._model = model
        self._derived: Derived = compute_derived(chain, MODELS[model])
        start = start if start is not None else common_start(chain, model)
        result = evaluate(chain, start, model, self._derived)
        if not result.feasible:
            raise ValueError(f"цепь {chain.chain_id}: стартовое решение не прошло оценщик.")
        self._current = to_plan(start)
        self._current_cost = result.cost
        self._best = self._current
        self._best_cost = result.cost

    @property
    def task_id(self) -> str:
        return f"gsm-chain-{self._chain.chain_id}-{self._model}"

    @property
    def prompt_version(self) -> str:
        return PROMPT_VERSION

    def system_prompt(self) -> str:
        return load_prompt()

    def tool_specs(self) -> list[ToolSpec]:
        return list(TOOL_SPECS)

    def brief(self) -> dict[str, Any]:
        return {
            "family": "gsm",
            "case_id": self._chain.chain_id,
            "evaluation_model": self._model,
            "stages": len(self._chain.stages),
            "edges": len(self._chain.arcs),
        }

    def summary(self) -> dict[str, Any]:
        has_pred = {b for _, b in self._chain.arcs}
        has_succ = {a for a, _ in self._chain.arcs}
        stage_list = []
        for st in self._chain.stages:
            max_time = self._derived.max_time[st.id]
            stage_list.append({
                "id": st.id,
                "processing_time": st.stage_time,
                "inventory_cost_coefficient": self._derived.coef[st.id],
                "max_outbound_service_time": (
                    st.max_service_time if st.id not in has_succ else None
                ),
                "max_net_lead_time": (
                    max_time - st.stage_time if self._model == "moncayo" and st.id in has_pred else None
                ),
                "max_path_time": max_time,
            })
        return {**self.brief(), "stage_list": stage_list,
                "edge_list": [[a, b] for a, b in self._chain.arcs]}

    def neighborhood(self, stage_id: str) -> dict[str, Any]:
        if stage_id not in self._chain.index:
            raise ToolError(f"Неизвестная стадия: {stage_id!r}.")
        return {
            "stage_id": stage_id,
            "predecessors": self._chain.predecessors(stage_id),
            "successors": self._chain.successors(stage_id),
        }

    def current_solution(self) -> dict[str, Any]:
        return {"stages": self._current, "cost": self._current_cost}

    def propose(self, stages: Mapping[str, Mapping[str, int]]) -> dict[str, Any]:
        result = evaluate(self._chain, to_solution(stages), self._model, self._derived)
        payload: dict[str, Any] = {
            "feasible": result.feasible,
            "cost": result.cost if result.feasible else None,
            "violations": result.violations,
            "best_cost": self._best_cost,
        }
        if result.feasible:
            self._current = {i: dict(t) for i, t in stages.items()}
            self._current_cost = result.cost
            if result.cost < self._best_cost:
                self._best = self._current
                self._best_cost = result.cost
                payload["best_cost"] = result.cost
        return payload

    def call(self, name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        if name == "get_case_summary":
            return self.summary()
        if name == "get_current_solution":
            return self.current_solution()
        if name == "get_stage_neighborhood":
            stage_id = arguments.get("stage_id")
            if type(stage_id) is not str:
                raise ToolError("Аргумент stage_id должен быть строкой.")
            return self.neighborhood(stage_id)
        if name == "propose_solution":
            stages = arguments.get("stages")
            if not _valid_stages(stages):
                raise ToolError("Аргумент stages: ожидается {стадия: {si: int, s: int}}.")
            return self.propose(stages)
        raise ToolError(f"Неизвестный инструмент: {name}.")

    def best(self) -> tuple[float | None, dict[str, Any] | None]:
        return self._best_cost, self._best
