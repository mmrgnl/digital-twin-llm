"""Оценка сроков обслуживания по неизменяемому экземпляру GSM."""

from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from graphlib import CycleError, TopologicalSorter
from math import fsum, isfinite, sqrt
from types import MappingProxyType

type Edge = tuple[str, str]
type Duration = int | Fraction


@dataclass(frozen=True)
class Stage:
    id: str
    processing_time: Duration
    inventory_cost_coefficient: float
    max_outbound_service_time: Duration | None
    max_net_lead_time: Duration | None


@dataclass(frozen=True)
class Graph:
    order: tuple[str, ...]
    predecessors: Mapping[str, tuple[str, ...]]
    max_path_time: Mapping[str, Duration]


@dataclass(frozen=True)
class Case:
    id: str
    time_unit: str
    stages: tuple[Stage, ...]
    edges: tuple[Edge, ...]
    graph: Graph


@dataclass(frozen=True)
class ServiceTimes:
    si: int
    s: int


@dataclass(frozen=True)
class Candidate:
    case_id: str
    stages: Mapping[str, ServiceTimes]


@dataclass(frozen=True)
class Violation:
    code: str
    message: str
    stages: tuple[str, ...] = ()


@dataclass(frozen=True)
class Evaluation:
    feasible: bool
    cost: float | None
    violations: tuple[Violation, ...]


def build_graph(durations: Mapping[str, Duration], edges: tuple[Edge, ...]) -> Graph:
    predecessors: dict[str, list[str]] = {stage_id: [] for stage_id in durations}
    seen: set[Edge] = set()
    for source, target in edges:
        if source not in predecessors or target not in predecessors:
            raise ValueError(f"Ребро {source} → {target} ссылается на неизвестную стадию.")
        if (source, target) in seen:
            raise ValueError(f"Повтор ребра {source} → {target}.")
        seen.add((source, target))
        predecessors[target].append(source)

    try:
        order = tuple(TopologicalSorter(predecessors).static_order())
    except CycleError as error:
        raise ValueError("В графе есть цикл: " + " → ".join(error.args[1])) from error

    max_path_time: dict[str, Duration] = {}
    for stage_id in order:
        arrival = max((max_path_time[p] for p in predecessors[stage_id]), default=0)
        max_path_time[stage_id] = arrival + durations[stage_id]
    return Graph(
        order,
        MappingProxyType({stage: tuple(parents) for stage, parents in predecessors.items()}),
        MappingProxyType(max_path_time),
    )


def evaluate(case: Case, candidate: Candidate) -> Evaluation:
    if candidate.case_id != case.id:
        return Evaluation(False, None, (
            Violation("wrong_case", "Кандидат относится к другому экземпляру."),
        ))

    expected_ids = {stage.id for stage in case.stages}
    missing = tuple(sorted(expected_ids - candidate.stages.keys()))
    extra = tuple(sorted(candidate.stages.keys() - expected_ids))
    violations: list[Violation] = []
    if missing:
        violations.append(Violation("missing_stages", "Не заданы сроки для стадий.", missing))
    if extra:
        violations.append(Violation("extra_stages", "Есть сроки для неизвестных стадий.", extra))

    net_times: dict[str, Duration] = {}
    for stage in case.stages:
        times = candidate.stages.get(stage.id)
        if times is None:
            continue
        if type(times.si) is not int or type(times.s) is not int or min(times.si, times.s) < 0:
            violations.append(Violation(
                "invalid_time", "SI и S должны быть целыми неотрицательными числами.", (stage.id,),
            ))
            continue

        si, s = times.si, times.s
        longest = case.graph.max_path_time[stage.id]
        if si > longest - stage.processing_time:
            code = "root_si" if not case.graph.predecessors[stage.id] else "si_bound"
            violations.append(Violation(code, "Превышена верхняя граница SI.", (stage.id,)))
        if s > longest:
            violations.append(Violation("s_bound", "Превышена верхняя граница S.", (stage.id,)))
        if stage.max_outbound_service_time is not None and s > stage.max_outbound_service_time:
            violations.append(Violation(
                "customer_limit", "Превышен допустимый срок обслуживания.", (stage.id,),
            ))

        net = si + stage.processing_time - s
        net_times[stage.id] = net
        if net < 0:
            violations.append(Violation("negative_net_time", "SI + T − S меньше нуля.", (stage.id,)))
        if stage.max_net_lead_time is not None and net > stage.max_net_lead_time:
            violations.append(Violation(
                "net_time_bound", "Превышена заданная граница SI + T − S.", (stage.id,),
            ))

    for source, target in case.edges:
        if source not in net_times or target not in net_times:
            continue
        promised = candidate.stages[source].s
        incoming = candidate.stages[target].si
        if promised > incoming:
            violations.append(Violation(
                "edge_service_time",
                f"{source} → {target}: обещанный срок {promised} больше входящего {incoming}.",
                (source, target),
            ))

    if violations:
        return Evaluation(False, None, tuple(violations))

    try:
        cost = fsum(
            stage.inventory_cost_coefficient * sqrt(net_times[stage.id])
            for stage in case.stages
            if stage.inventory_cost_coefficient
        )
    except OverflowError as error:
        raise ValueError("Стоимость выходит за числовой диапазон оценщика.") from error
    if not isfinite(cost):
        raise ValueError("Стоимость выходит за числовой диапазон оценщика.")
    return Evaluation(True, cost, ())
