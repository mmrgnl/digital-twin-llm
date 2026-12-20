"""Независимый эталон GSM: MILP по всем допустимым целочисленным SI и S."""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from math import ceil, floor, inf, isclose, isfinite, sqrt
from time import perf_counter
from typing import Literal

from scipy import __version__ as scipy_version
from scipy.optimize import Bounds, LinearConstraint, OptimizeResult, milp
from scipy.sparse import coo_array

from .gsm import Candidate, Case, ServiceTimes, evaluate

_REL_COST_TOLERANCE = 1e-9
_ABS_COST_TOLERANCE = 1e-8
_SI_S_TOLERANCE = 1e-6
type ReferenceStatus = Literal["OPTIMAL", "BKS", "NO_SOLUTION", "INFEASIBLE", "NOT_SOLVED", "FAILED"]


@dataclass(frozen=True)
class ReferenceLimits:
    time_limit_seconds: float = 30.0
    max_choices: int = 200_000

    def __post_init__(self) -> None:
        if not isfinite(self.time_limit_seconds) or self.time_limit_seconds < 0:
            raise ValueError("Лимит времени должен быть конечным и неотрицательным.")
        if type(self.max_choices) is not int or self.max_choices <= 0:
            raise ValueError("Лимит числа вариантов должен быть положительным целым.")


@dataclass(frozen=True)
class ReferenceResult:
    case_id: str
    status: ReferenceStatus
    candidate: Candidate | None
    cost: float | None
    lower_bound: float | None
    relative_gap: float | None
    solver_status: int | None
    message: str
    limits: ReferenceLimits
    choice_count: int
    elapsed_seconds: float
    timestamp_utc: str
    solver: str = "SciPy milp / HiGHS"
    scipy_version: str = scipy_version
    formulation: str = "gsm-v1-integer-offset"
    solver_relative_gap_target: float = 0.0
    cost_relative_tolerance: float = _REL_COST_TOLERANCE
    cost_absolute_tolerance: float = _ABS_COST_TOLERANCE
    integrality_tolerance: float = _SI_S_TOLERANCE


@dataclass(frozen=True)
class _StageRange:
    si_max: int
    s_max: int
    offsets: range


@dataclass(frozen=True)
class _Solution:
    status: ReferenceStatus
    message: str
    solver_status: int | None = None
    candidate: Candidate | None = None
    cost: float | None = None
    lower_bound: float | None = None
    relative_gap: float | None = None


def _stage_ranges(case: Case) -> list[_StageRange]:
    result = []
    for stage in case.stages:
        longest = case.graph.max_path_time[stage.id]
        si_max = floor(longest - stage.processing_time)
        s_max = floor(longest)
        if stage.max_outbound_service_time is not None:
            s_max = min(s_max, floor(stage.max_outbound_service_time))
        if max(si_max, s_max) >= 2**53:
            raise ValueError("Сроки выходят за диапазон точных целых для MILP в double.")

        # k = SI − S: целый k независимо от дробной части T.
        lower = max(-s_max, ceil(-stage.processing_time))
        upper = si_max
        if stage.max_net_lead_time is not None:
            upper = min(upper, floor(stage.max_net_lead_time - stage.processing_time))
        result.append(_StageRange(si_max, s_max, range(lower, upper + 1)))
    return result


def _optimize(case: Case, ranges: list[_StageRange], limits: ReferenceLimits) -> OptimizeResult:
    count = len(case.stages)
    objective = [0.0] * (2 * count)
    upper = [domain.si_max for domain in ranges] + [domain.s_max for domain in ranges]
    rows: list[int] = []
    columns: list[int] = []
    values: list[int] = []
    row_lower: list[float] = []
    row_upper: list[float] = []

    def add_row(terms: Iterable[tuple[int, int]], lb: float, ub: float) -> None:
        for column, value in terms:
            rows.append(len(row_lower))
            columns.append(column)
            values.append(value)
        row_lower.append(lb)
        row_upper.append(ub)

    for i, (stage, domain) in enumerate(zip(case.stages, ranges, strict=True)):
        first = len(objective)
        weights = [
            stage.inventory_cost_coefficient * sqrt(stage.processing_time + k)
            for k in domain.offsets
        ]
        if not all(map(isfinite, weights)):
            raise ValueError(f"{stage.id}: стоимость выходит за числовой диапазон MILP.")
        objective.extend(weights)
        upper.extend([1] * len(weights))
        add_row(((first + j, 1) for j in range(len(weights))), 1, 1)
        add_row(
            [(i, 1), (count + i, -1)] + [(first + j, -k) for j, k in enumerate(domain.offsets) if k],
            0, 0,
        )

    indices = {stage.id: i for i, stage in enumerate(case.stages)}
    for source, target in case.edges:
        add_row(((count + indices[source], 1), (indices[target], -1)), -inf, 0)

    matrix = coo_array((values, (rows, columns)), shape=(len(row_lower), len(objective))).tocsc()
    return milp(
        objective,
        integrality=1,
        bounds=Bounds(0, upper),
        constraints=LinearConstraint(matrix, row_lower, row_upper),
        options={"time_limit": limits.time_limit_seconds, "mip_rel_gap": 0.0},
    )


def _check_solution(case: Case, result: OptimizeResult) -> _Solution:
    status = int(result.status)
    message = str(result.message)
    lower_bound = result.get("mip_dual_bound")
    if lower_bound is not None and isfinite(lower_bound):
        lower_bound = max(0.0, float(lower_bound))  # Стоимость в этой модели неотрицательна.
    else:
        lower_bound = None

    if status == 2:
        return _Solution("INFEASIBLE", message, status)
    if status not in (0, 1):
        return _Solution("FAILED", message, status)
    if result.x is None:
        outcome = "NO_SOLUTION" if status == 1 else "FAILED"
        return _Solution(outcome, message, status, lower_bound=lower_bound)

    count = len(case.stages)
    times = result.x[: 2 * count]
    if len(times) != 2 * count or any(
        not isfinite(value) or abs(value - round(value)) > _SI_S_TOLERANCE for value in times
    ):
        return _Solution("FAILED", f"{message} Не подтверждена целочисленность SI/S.", status)
    candidate = Candidate(case.id, {
        stage.id: ServiceTimes(round(times[i]), round(times[count + i]))
        for i, stage in enumerate(case.stages)
    })
    evaluation = evaluate(case, candidate)
    if not evaluation.feasible or evaluation.cost is None:
        return _Solution("FAILED", f"{message} Кандидат не прошёл независимый оценщик.", status)
    cost = evaluation.cost
    if result.fun is None or not isclose(
        result.fun, cost, rel_tol=_REL_COST_TOLERANCE, abs_tol=_ABS_COST_TOLERANCE,
    ):
        return _Solution("FAILED", f"{message} Стоимость MILP не совпала с оценщиком.", status)

    relative_gap = None
    closed_gap = lower_bound is not None and isclose(
        lower_bound, cost, rel_tol=_REL_COST_TOLERANCE, abs_tol=_ABS_COST_TOLERANCE,
    )
    if lower_bound is not None:
        if lower_bound > cost and not closed_gap:
            return _Solution("FAILED", f"{message} Нижняя граница больше стоимости кандидата.", status)
        lower_bound = min(lower_bound, cost)
        relative_gap = (cost - lower_bound) / cost if cost else 0.0
    outcome = "OPTIMAL" if status == 0 and closed_gap else "BKS"
    return _Solution(outcome, message, status, candidate, cost, lower_bound, relative_gap)


def solve_reference(case: Case, limits: ReferenceLimits) -> ReferenceResult:
    """Возвращает только перепроверенный план; граница относится к той же MILP."""
    started = perf_counter()
    timestamp = datetime.now(timezone.utc).isoformat()
    ranges = _stage_ranges(case)
    choices = sum(len(domain.offsets) for domain in ranges)
    if any(not domain.offsets for domain in ranges):
        solution = _Solution("INFEASIBLE", "На одной из стадий нет допустимых значений SI − S.")
    elif choices > limits.max_choices:
        solution = _Solution("NOT_SOLVED", "Полная постановка превышает лимит числа вариантов.")
    else:
        solution = _check_solution(case, _optimize(case, ranges, limits))
    return ReferenceResult(
        case.id, solution.status, solution.candidate, solution.cost, solution.lower_bound,
        solution.relative_gap, solution.solver_status, solution.message, limits, choices,
        perf_counter() - started, timestamp,
    )
