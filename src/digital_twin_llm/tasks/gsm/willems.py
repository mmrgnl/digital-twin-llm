"""Калибровка на заранее объявленных открытых цепях Willems."""

import csv
import re
from dataclasses import asdict, dataclass
from decimal import Decimal
from fractions import Fraction
from math import isfinite, sqrt
from pathlib import Path
from statistics import NormalDist
from typing import Any

from .canon import candidate_from_document, case_from_document, parse_duration
from .gsm import Case, Duration, Edge, build_graph, evaluate

_WORKBOOK = "MSOM-06-038-R2 Data Set in Excel.xls"
OPEN_INSTANCES = ("01", "02", "03", "04")
_HOLDING_RATE = 0.2


@dataclass(frozen=True)
class SourceStage:
    processing_time: Duration
    stage_cost: float
    mean_demand: float
    demand_stddev: float
    max_service_time: Duration | None
    service_level: float | None


def _number(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field}: ожидается конечное неотрицательное число.")
    if not isfinite(value) or value < 0:
        raise ValueError(f"{field}: ожидается конечное неотрицательное число.")
    return float(value)


def _time(value: object, field: str) -> Duration:
    return parse_duration(_number(value, field), field)


def _time_value(value: Duration) -> int | float:
    if value.denominator == 1:
        return int(value)
    number = float(value)
    if Fraction(str(number)) != value:
        raise ValueError("Исходный срок нельзя перенести в JSON без изменения десятичного значения.")
    return number


def _source_stage(row: dict[str, Any]) -> SourceStage:
    return SourceStage(
        _time(row["stageTime"], "stageTime"),
        _number(row["stageCost"], "stageCost"),
        _number(0 if row["avgDemand"] == "" else row["avgDemand"], "avgDemand"),
        _number(0 if row["stdDevDemand"] == "" else row["stdDevDemand"], "stdDevDemand"),
        None if row["maxServiceTime"] == "" else _time(row["maxServiceTime"], "maxServiceTime"),
        None if row["serviceLevel"] == "" else _number(row["serviceLevel"], "serviceLevel"),
    )


def moncayo_case_document(
    stages: dict[str, SourceStage], edges: tuple[Edge, ...], *, instance: str = "02",
) -> dict[str, Any]:
    """Воспроизводит правила накопления и границы из архивного main.py."""
    graph = build_graph({key: stage.processing_time for key, stage in stages.items()}, edges)
    parents = {source for source, _ in edges}
    sinks = tuple(key for key in stages if key not in parents)
    if not sinks:
        raise ValueError("Для расчёта стоимости нужна хотя бы одна клиентская стадия.")
    service_levels = []
    for key in sinks:
        stage = stages[key]
        if stage.service_level is None or not 0 < stage.service_level < 1:
            raise ValueError(f"{key}: требуется уровень обслуживания строго между 0 и 1.")
        if stage.max_service_time is None:
            raise ValueError(f"{key}: не задан предельный срок обслуживания.")
        service_levels.append(stage.service_level)
    level = max(service_levels)
    factor = _HOLDING_RATE * NormalDist().inv_cdf(level)

    cost = {key: stage.stage_cost for key, stage in stages.items()}
    variance = {key: stage.demand_stddev ** 2 for key, stage in stages.items()}
    for key in graph.order:
        cost[key] += sum(cost[parent] for parent in graph.predecessors[key])
    # Архив суммирует вклад по каждой дуге: на ромбе один спрос идёт по двум путям.
    for key in reversed(graph.order):
        for parent in graph.predecessors[key]:
            variance[parent] += variance[key]

    records: list[dict[str, Any]] = []
    for key, stage in stages.items():
        raw = {
            "stage_cost": stage.stage_cost,
            "mean_demand": stage.mean_demand,
            "demand_stddev": stage.demand_stddev,
        }
        record = {
            "id": key,
            "processing_time": _time_value(stage.processing_time),
            "inventory_cost_coefficient": factor * cost[key] * sqrt(variance[key]),
            "source_parameters": raw,
        }
        if stage.service_level is not None:
            raw["service_level"] = stage.service_level
        if key in sinks and stage.max_service_time is not None:
            record["max_outbound_service_time"] = _time_value(stage.max_service_time)
        if graph.predecessors[key]:
            record["max_net_lead_time"] = _time_value(graph.max_path_time[key] - stage.processing_time)
        records.append(record)

    return {
        "schema_version": 1,
        "case_id": f"willems_{instance}_moncayo",
        "source": f"Willems-38, №{instance}; Zenodo 8209331, листы {instance}_SD и {instance}_LL",
        "time_unit": "willems_time_unit",
        "stages": records,
        "edges": [{"source": source, "target": target} for source, target in edges],
    }


def read_willems(archive: Path, instance: str = "02") -> dict[str, Any]:
    if instance not in OPEN_INSTANCES:
        raise ValueError("Для открытой калибровки разрешены только Willems №01–04.")
    try:
        from xlrd import XLRDError, open_workbook
    except ImportError as error:
        raise ValueError("Для сверки Willems запустите uv с --extra willems.") from error

    path = archive / "supply_chains_data" / _WORKBOOK
    try:
        with open_workbook(path, on_demand=True) as book:
            stage_sheet = book.sheet_by_name(f"{instance}_SD")
            headers = stage_sheet.row_values(0)
            stages = {}
            for index in range(1, stage_sheet.nrows):
                row = dict(zip(headers, stage_sheet.row_values(index), strict=True))
                stage_id = row["Stage Name"]
                if not isinstance(stage_id, str) or not stage_id.strip() or stage_id in stages:
                    raise ValueError(f"{stage_sheet.name}, строка {index + 1}: пустой или повторный ID стадии.")
                stages[stage_id] = _source_stage(row)
            edge_sheet = book.sheet_by_name(f"{instance}_LL")
            if edge_sheet.row_values(0) != ["sourceStage", "destinationStage"]:
                raise ValueError(f"Лист {edge_sheet.name}: ожидались столбцы sourceStage и destinationStage.")
            edges = tuple(
                (edge_sheet.cell_value(i, 0), edge_sheet.cell_value(i, 1))
                for i in range(1, edge_sheet.nrows)
            )
    except (XLRDError, KeyError) as error:
        raise ValueError(f"{path.name}: не удалось прочитать листы цепи №{instance}: {error}") from error
    if instance == "02" and (len(stages) != 13 or len(edges) != 13):
        raise ValueError("Цепь №02 должна содержать 13 стадий и 13 рёбер.")
    return moncayo_case_document(stages, edges, instance=instance)


def _log_time(value: str) -> int:
    number = Decimal(value)
    if not number.is_finite() or number < 0 or number != number.to_integral_value():
        raise ValueError(f"В решении Willems некорректный SI или S: {value}.")
    return int(number)


def _read_published_plan(case: Case, text: str) -> tuple[dict[str, Any], float]:
    header = re.search(
        r"^The value of the objective using Gurobi is,[ \t]*([0-9.eE+-]+)[ \t]*$",
        text,
        flags=re.MULTILINE,
    )
    if header is None:
        raise ValueError("В журнале Willems не найдена опубликованная стоимость.")

    processing = {stage.id: stage.processing_time for stage in case.stages}
    stages = {}
    for row in csv.reader(text[header.end():].splitlines(), skipinitialspace=True):
        if not row or not any(field.strip() for field in row):
            continue
        if len(row) != 4:
            raise ValueError("В решении Willems ожидались четыре столбца: стадия, SI, T, S.")
        stage, si, duration, s = (field.strip() for field in row)
        if stage not in processing or stage in stages or Fraction(duration) != processing[stage]:
            raise ValueError(f"Строка для стадии {stage} не соответствует канону {case.id}.")
        stages[stage] = {"si": _log_time(si), "s": _log_time(s)}

    return {"schema_version": 1, "case_id": case.id, "stages": stages}, float(header.group(1))


def compare_willems(archive: Path, instance: str = "02") -> dict[str, Any]:
    case = case_from_document(read_willems(archive, instance))
    log = (archive / "sol_gurobi" / f"gurobi_instance_{instance}.csv").read_text(encoding="utf-8-sig")
    published_plan, reported_cost = _read_published_plan(case, log)
    candidate = candidate_from_document(published_plan)
    result = evaluate(case, candidate)
    bounds = re.search(
        r"^Best objective ([0-9.eE+-]+), best bound ([0-9.eE+-]+), gap ([0-9.]+)%\s*$",
        log,
        flags=re.MULTILINE,
    )
    return {
        "case_id": case.id,
        "stage_count": len(case.stages),
        "edge_count": len(case.edges),
        "archive_reported_cost": reported_cost,
        "archive_best_bound": float(bounds[2]) if bounds else None,
        "archive_reported_gap_percent": float(bounds[3]) if bounds else None,
        "archive_version_line": log.splitlines()[0],
        "archive_status_line": next(
            (line.strip() for line in log.splitlines() if line.startswith("Optimal solution found")),
            None,
        ),
        "archive_warnings": [line.strip() for line in log.splitlines() if line.startswith("Warning:")],
        "evaluation": asdict(result),
        "cost_difference": None if result.cost is None else result.cost - reported_cost,
    }


read_willems02 = read_willems
compare_willems02 = compare_willems
