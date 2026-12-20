"""Среда семейства A для каркаса: граф, текущее решение и оценка кандидатов.

Эталон и параметры разбиения среде недоступны: агент видит только экземпляр,
текущий план и вердикты независимого оценщика.
"""

from collections.abc import Mapping
from typing import Any

from .gsm import Candidate, Case, ServiceTimes, evaluate
from .search import common_start


class GsmEnvironment:
    def __init__(self, case: Case, start: Candidate | None = None) -> None:
        self._case = case
        start = start if start is not None else common_start(case)
        evaluation = evaluate(case, start)
        if not evaluation.feasible:
            raise ValueError(f"{case.id}: стартовый кандидат не прошёл оценщик.")
        self._current = start
        self._current_cost = evaluation.cost
        self._best = start
        self._best_cost = evaluation.cost
        successors: dict[str, list[str]] = {stage.id: [] for stage in case.stages}
        for source, target in case.edges:
            successors[source].append(target)
        self._successors = {stage: tuple(items) for stage, items in successors.items()}

    @property
    def case_id(self) -> str:
        return self._case.id

    @staticmethod
    def _times(candidate: Candidate) -> dict[str, dict[str, int]]:
        return {
            stage: {"si": times.si, "s": times.s}
            for stage, times in candidate.stages.items()
        }

    def brief(self) -> dict[str, Any]:
        return {
            "family": "gsm",
            "case_id": self._case.id,
            "time_unit": self._case.time_unit,
            "stages": len(self._case.stages),
            "edges": len(self._case.edges),
        }

    def summary(self) -> dict[str, Any]:
        return {
            **self.brief(),
            "stage_list": [
                {
                    "id": stage.id,
                    "processing_time": float(stage.processing_time),
                    "inventory_cost_coefficient": stage.inventory_cost_coefficient,
                    "max_outbound_service_time": (
                        None if stage.max_outbound_service_time is None
                        else float(stage.max_outbound_service_time)
                    ),
                    "max_net_lead_time": (
                        None if stage.max_net_lead_time is None
                        else float(stage.max_net_lead_time)
                    ),
                }
                for stage in self._case.stages
            ],
            "edge_list": [[source, target] for source, target in self._case.edges],
        }

    def neighborhood(self, stage_id: str) -> dict[str, Any]:
        if stage_id not in self._successors:
            raise ValueError(f"Неизвестная стадия: {stage_id!r}.")
        return {
            "stage_id": stage_id,
            "predecessors": list(self._case.graph.predecessors[stage_id]),
            "successors": list(self._successors[stage_id]),
        }

    def current_solution(self) -> dict[str, Any]:
        return {"stages": self._times(self._current), "cost": self._current_cost}

    def propose(self, stages: Mapping[str, Mapping[str, int]]) -> dict[str, Any]:
        candidate = Candidate(self._case.id, {
            stage: ServiceTimes(times["si"], times["s"])
            for stage, times in stages.items()
        })
        result = evaluate(self._case, candidate)
        payload: dict[str, Any] = {
            "feasible": result.feasible,
            "cost": result.cost,
            "violations": [
                {"code": violation.code, "stages": list(violation.stages)}
                for violation in result.violations
            ],
            "best_cost": self._best_cost,
        }
        if result.feasible:
            self._current = candidate
            self._current_cost = result.cost
            if result.cost < self._best_cost:
                self._best = candidate
                self._best_cost = result.cost
                payload["best_cost"] = result.cost
        return payload

    def best(self) -> tuple[float | None, dict[str, Any] | None]:
        return self._best_cost, self._times(self._best)
